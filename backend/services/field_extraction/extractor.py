"""
services/field_extraction/extractor.py

Deterministic OCR-block → structured invoice field extractor.

Strategy:
  1. For each target field, search for a label pattern in each OCR block.
  2. If label and value are in the same block, parse inline.
  3. Otherwise, find the nearest block to the right on the same row
     (same-row proximity search).
  4. Normalise amounts and dates.
  5. Extract currency from symbols / keywords.
  6. Derive vendor / customer from layout heuristics.
  7. Attempt conservative table-row extraction for line items.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from agents.extraction_agent.schemas import LineItem, OCRBlock

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable tolerances
# ---------------------------------------------------------------------------

#: Maximum vertical distance (in px) for two blocks to be "on the same row".
ROW_Y_TOLERANCE = 20

#: Maximum horizontal gap (in px) from label right-edge to value left-edge.
ROW_X_MAX_GAP = 400

#: Minimum OCR confidence to trust a value block.
MIN_VALUE_CONFIDENCE = 0.30


# ---------------------------------------------------------------------------
# Label patterns
# ---------------------------------------------------------------------------

_INV_NUM_LABELS = re.compile(
    r"(?i)\b(invoice\s*n[o.]?|invoice\s*number|inv\s*n[o.]?|bill\s*n[o.]?|receipt\s*n[o.]?)\b"
)
_INV_DATE_LABELS = re.compile(
    r"(?i)\b(invoice\s*date|bill\s*date|date)\b"
)
_SUBTOTAL_LABELS = re.compile(
    r"(?i)\b(sub\s*[-\s]?total|basic\s*amount|taxable\s*amount|net\s*amount)\b"
)
_TAX_LABELS = re.compile(
    r"(?i)\b(cgst|sgst|igst|gst|vat|tax)\b"
)
_TOTAL_LABELS = re.compile(
    r"(?i)\b(grand\s*total|amount\s*due|invoice\s*total|net\s*payable|total)\b"
)
_VENDOR_CLUE_LABELS = re.compile(
    r"(?i)\b(gstin|gst\s*no|pan\s*no|pan|cin|authorized\s*signatory)\b"
)
_CUSTOMER_LABELS = re.compile(
    r"(?i)\b(bill\s*to|billed\s*to|buyer|m/s|ship\s*to|to\s*:|customer)\b"
)
_TABLE_HEADER_LABELS = re.compile(
    r"(?i)\b(description|particulars|item|qty|quantity|rate|price|amount|charges|hours|s\.?\s*no|sr\.?\s*no)\b"
)

# ---------------------------------------------------------------------------
# Amount patterns
# ---------------------------------------------------------------------------

# Matches: ₹1,46,910.00 | Rs. 3500/- | 1,24,500.00 | 146910 | 11,205.00
_AMOUNT_RE = re.compile(
    r"(?:(?:₹|Rs\.?|INR|USD|\$|EUR|€|GBP|£)\s*)?([0-9]{1,3}(?:[,\s][0-9]{2,3})*(?:\.[0-9]{1,4})?)\s*(?:/-)?$"
)
# Quick negative-look: skip things that look like dates or long IDs
_DATE_LIKE = re.compile(r"\d{1,2}[./\-]\d{1,2}[./\-]\d{2,4}")
_LONG_ID   = re.compile(r"[A-Z0-9]{10,}")   # PAN / GSTIN / account numbers

# Currency detection
_CURRENCY_SYMBOLS = [
    (re.compile(r"(?:₹|Rs\.?|INR)"), "INR"),
    (re.compile(r"(?:\$|USD)"),       "USD"),
    (re.compile(r"(?:€|EUR)"),        "EUR"),
    (re.compile(r"(?:£|GBP)"),        "GBP"),
]

# Date normalisation
_DATE_PATTERNS = [
    # DD.MM.YYYY  DD/MM/YYYY  DD-MM-YYYY
    (re.compile(r"^(\d{1,2})[./\-](\d{1,2})[./\-](\d{4})$"), "{2}-{1:02d}-{0:02d}"),
    # YYYY-MM-DD
    (re.compile(r"^(\d{4})[./\-](\d{1,2})[./\-](\d{1,2})$"), "{0}-{1:02d}-{2:02d}"),
]


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _bbox_top(block: OCRBlock) -> float:
    """Top y-coordinate of bounding box."""
    return min(pt[1] for pt in block.bounding_box)


def _bbox_bottom(block: OCRBlock) -> float:
    return max(pt[1] for pt in block.bounding_box)


def _bbox_left(block: OCRBlock) -> float:
    return min(pt[0] for pt in block.bounding_box)


def _bbox_right(block: OCRBlock) -> float:
    return max(pt[0] for pt in block.bounding_box)


def _bbox_center_y(block: OCRBlock) -> float:
    return (_bbox_top(block) + _bbox_bottom(block)) / 2.0


def _on_same_row(a: OCRBlock, b: OCRBlock, tolerance: float = ROW_Y_TOLERANCE) -> bool:
    return abs(_bbox_center_y(a) - _bbox_center_y(b)) <= tolerance


def _to_right_of(label_block: OCRBlock, value_block: OCRBlock, max_gap: float = ROW_X_MAX_GAP) -> bool:
    gap = _bbox_left(value_block) - _bbox_right(label_block)
    return 0 <= gap <= max_gap


# ---------------------------------------------------------------------------
# Normalisation utilities
# ---------------------------------------------------------------------------

def parse_amount(text: str) -> Optional[float]:
    """
    Safely parse a monetary string to float.
    Returns None if the string looks like a date, long ID, or cannot be parsed.
    Never hallucinates – returns None on any doubt.
    """
    t = text.strip()
    # Reject obvious non-amounts
    if _DATE_LIKE.search(t):
        return None
    if _LONG_ID.search(t):
        return None

    # Strip currency prefix / suffix first (order matters: symbol then word)
    cleaned = re.sub(r"[₹$€£]", "", t)
    cleaned = re.sub(r"(?i)\bRs\.?\s*", "", cleaned)   # Rs. or Rs
    cleaned = re.sub(r"(?i)\b(INR|USD|EUR|GBP)\b", "", cleaned)
    cleaned = cleaned.replace("/-", "").strip()

    m = _AMOUNT_RE.match(cleaned)
    if not m:
        # Try plain float after removing commas
        plain = cleaned.replace(",", "").strip()
        try:
            return float(plain)
        except ValueError:
            return None

    num_str = m.group(1).replace(",", "").replace(" ", "")
    try:
        return float(num_str)
    except ValueError:
        return None


def parse_date(text: str) -> Tuple[Optional[str], bool]:
    """
    Normalise a date string to ISO format (YYYY-MM-DD).
    Returns (normalised_str_or_original, ambiguous_flag).
    """
    t = text.strip()
    for pattern, fmt in _DATE_PATTERNS:
        m = pattern.match(t)
        if m:
            parts = [int(x) for x in m.groups()]
            try:
                if fmt.startswith("{2}"):        # DD/MM/YYYY
                    normalised = f"{parts[2]:04d}-{parts[1]:02d}-{parts[0]:02d}"
                else:                             # YYYY-MM-DD
                    normalised = f"{parts[0]:04d}-{parts[1]:02d}-{parts[2]:02d}"
                return normalised, False
            except (ValueError, IndexError):
                pass
    return t, True  # ambiguous – preserve original


def detect_currency(blocks: List[OCRBlock]) -> Optional[str]:
    """
    Scan all blocks for currency symbols / keywords.
    Returns the first reliable signal found; None if no signal.
    """
    for block in blocks:
        for pattern, code in _CURRENCY_SYMBOLS:
            if pattern.search(block.text):
                return code
    return None


# ---------------------------------------------------------------------------
# Label-value extraction helpers
# ---------------------------------------------------------------------------

def _find_inline_value(text: str, label_re: re.Pattern) -> Optional[str]:
    """
    If the block text contains both a label and a value separated by ':' or whitespace.
    E.g. "Invoice No: 029" → "029"
    """
    # Remove the label portion and everything before the separator
    stripped = label_re.sub("", text).strip()
    stripped = re.sub(r"^[\s:]+", "", stripped).strip()
    return stripped if stripped else None


def _find_right_neighbor(
    label_block: OCRBlock,
    all_blocks: List[OCRBlock],
) -> Optional[OCRBlock]:
    """
    Return the block that is on the same row, to the right, with minimum x-gap.
    """
    candidates = [
        b for b in all_blocks
        if b is not label_block
        and _on_same_row(label_block, b)
        and _to_right_of(label_block, b)
        and b.confidence >= MIN_VALUE_CONFIDENCE
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda b: _bbox_left(b) - _bbox_right(label_block))


@dataclass
class _FieldResult:
    value: Optional[str] = None
    confidence: float = 0.0


def _extract_text_field(
    label_re: re.Pattern,
    all_blocks: List[OCRBlock],
) -> _FieldResult:
    """
    Search all blocks for a label match; return the associated value text
    and an estimated confidence.
    """
    for block in all_blocks:
        if label_re.search(block.text):
            inline = _find_inline_value(block.text, label_re)
            if inline:
                return _FieldResult(value=inline, confidence=block.confidence)
            neighbor = _find_right_neighbor(block, all_blocks)
            if neighbor:
                conf = min(block.confidence, neighbor.confidence)
                return _FieldResult(value=neighbor.text.strip(), confidence=conf)
    return _FieldResult()


def _extract_amount_field(
    label_re: re.Pattern,
    all_blocks: List[OCRBlock],
) -> Tuple[Optional[float], float]:
    """
    Like _extract_text_field but parses the result as a float.
    Returns (amount, confidence).
    """
    result = _extract_text_field(label_re, all_blocks)
    if result.value is None:
        return None, 0.0
    amount = parse_amount(result.value)
    return amount, result.confidence if amount is not None else 0.0


# ---------------------------------------------------------------------------
# Tax extraction (sums CGST + SGST or uses IGST; avoids double-counting)
# ---------------------------------------------------------------------------

_CGST_RE = re.compile(r"(?i)\bcgst\b")
_SGST_RE = re.compile(r"(?i)\bsgst\b")
_IGST_RE = re.compile(r"(?i)\bigst\b")
_GST_GENERIC_RE = re.compile(r"(?i)\b(gst|vat|tax)\b")


def _extract_tax(all_blocks: List[OCRBlock]) -> Tuple[Optional[float], float, List[str]]:
    """
    Returns (tax_total, confidence, warnings).
    Supports CGST+SGST, IGST, or generic GST/VAT/Tax.
    Avoids double-counting duplicate labels.
    """
    seen_labels: set[str] = set()
    components: list[tuple[float, float]] = []   # (amount, confidence)

    for block in all_blocks:
        text_upper = block.text.upper().strip()

        def _try_label(label_re: re.Pattern, canonical: str) -> bool:
            if canonical in seen_labels:
                return False
            if label_re.search(block.text):
                inline = _find_inline_value(block.text, label_re)
                raw = inline
                conf = block.confidence
                if not raw:
                    neighbor = _find_right_neighbor(block, all_blocks)
                    if neighbor:
                        raw = neighbor.text.strip()
                        conf = min(block.confidence, neighbor.confidence)
                if raw:
                    amt = parse_amount(raw)
                    if amt is not None:
                        components.append((amt, conf))
                        seen_labels.add(canonical)
                        return True
            return False

        # Priority: IGST > CGST + SGST > generic
        if _IGST_RE.search(block.text):
            _try_label(_IGST_RE, "IGST")
        elif _CGST_RE.search(block.text):
            _try_label(_CGST_RE, "CGST")
        elif _SGST_RE.search(block.text):
            _try_label(_SGST_RE, "SGST")
        elif _GST_GENERIC_RE.search(block.text):
            # Only fall back to generic if we haven't seen specific components
            canonical_key = re.sub(r"\s+", "_", block.text.upper()[:30])
            _try_label(_GST_GENERIC_RE, canonical_key)

    if "IGST" in seen_labels:
        # Use IGST only; discard CGST/SGST if present (they may coexist in OCR)
        igst_amount = sum(a for a, _ in components if _)  # all collected
        # filter to first IGST amount only
        igst_pairs = [c for i, c in enumerate(components) if list(seen_labels)[i] == "IGST"]
        if igst_pairs:
            amt, conf = igst_pairs[0]
            return amt, conf, []

    if not components:
        return None, 0.0, []

    total = sum(a for a, _ in components)
    avg_conf = sum(c for _, c in components) / len(components)
    warnings: list[str] = []
    return total, avg_conf, warnings


# ---------------------------------------------------------------------------
# Vendor / Customer heuristics
# ---------------------------------------------------------------------------

def _extract_vendor(all_blocks: List[OCRBlock]) -> _FieldResult:
    """
    Vendor is typically:
    - prominent org text near the top of the document
    - above invoice metadata (invoice_number, date)
    - near GSTIN/PAN/address/phone blocks
    Strategy: find the highest-y block that looks like an org name
    (not a numeric value, not a known label, length > 3).
    """
    # Sort by top-y ascending → blocks near document top first
    sorted_blocks = sorted(all_blocks, key=_bbox_top)

    # Heuristic: first block that
    #   - is in the top 30% of the page vertically
    #   - is not purely numeric / currency
    #   - does not match known label patterns
    #   - has reasonable confidence
    #   - does not match bank/authorized signatory clues

    if not sorted_blocks:
        return _FieldResult()

    all_tops = [_bbox_top(b) for b in sorted_blocks]
    page_height_proxy = max(all_tops) if all_tops else 1000
    top_threshold = page_height_proxy * 0.35

    _SKIP_RE = re.compile(
        r"(?i)\b(invoice|bill|receipt|tax|gstin|gst|pan|cin|"
        r"authorized|signatory|bank|account|ifsc|date|total|"
        r"subtotal|amount|qty|rate|price|no\.|number|page)\b"
    )
    _ORG_MIN_WORDS = 1
    _ORG_MIN_LEN   = 3

    for block in sorted_blocks:
        if _bbox_top(block) > top_threshold:
            break
        t = block.text.strip()
        if len(t) < _ORG_MIN_LEN:
            continue
        if block.confidence < 0.40:
            continue
        if re.match(r"^[\d\s,.₹Rs$€£/\-]+$", t):
            continue
        if _SKIP_RE.search(t):
            continue
        if _VENDOR_CLUE_LABELS.search(t):
            continue
        # Looks like a name / org
        return _FieldResult(value=t, confidence=block.confidence)

    return _FieldResult()


def _extract_customer(all_blocks: List[OCRBlock]) -> _FieldResult:
    """
    Customer is typically the text block just after a 'Bill To' / 'To' label.
    """
    for i, block in enumerate(all_blocks):
        if _CUSTOMER_LABELS.search(block.text):
            inline = _find_inline_value(block.text, _CUSTOMER_LABELS)
            if inline and len(inline) > 2:
                return _FieldResult(value=inline, confidence=block.confidence)
            # Look below or to the right
            neighbor = _find_right_neighbor(block, all_blocks)
            if neighbor:
                return _FieldResult(value=neighbor.text.strip(), confidence=min(block.confidence, neighbor.confidence))
            # Look at next block in reading order (below)
            below = _find_below_neighbor(block, all_blocks)
            if below:
                return _FieldResult(value=below.text.strip(), confidence=min(block.confidence, below.confidence))
    return _FieldResult()


def _find_below_neighbor(
    label_block: OCRBlock,
    all_blocks: List[OCRBlock],
    max_y_gap: float = 60,
    x_overlap_ratio: float = 0.3,
) -> Optional[OCRBlock]:
    """Return the block directly below the label block with x-overlap."""
    lb_left  = _bbox_left(label_block)
    lb_right = _bbox_right(label_block)
    lb_bottom = _bbox_bottom(label_block)

    candidates = []
    for b in all_blocks:
        if b is label_block:
            continue
        b_top = _bbox_top(b)
        b_left  = _bbox_left(b)
        b_right = _bbox_right(b)
        # Must be below
        if b_top < lb_bottom:
            continue
        y_gap = b_top - lb_bottom
        if y_gap > max_y_gap:
            continue
        # x overlap
        overlap = min(lb_right, b_right) - max(lb_left, b_left)
        lb_width = lb_right - lb_left
        if lb_width <= 0 or overlap / lb_width < x_overlap_ratio:
            continue
        candidates.append((y_gap, b))

    if not candidates:
        return None
    return min(candidates, key=lambda x: x[0])[1]


# ---------------------------------------------------------------------------
# Line-item table extraction
# ---------------------------------------------------------------------------

def _extract_line_items(all_blocks: List[OCRBlock]) -> Tuple[List[LineItem], List[str]]:
    """
    Conservative table extraction.
    Identifies column headers by matching _TABLE_HEADER_LABELS, then groups
    blocks below the header row into data rows using y-coordinate clustering.
    Returns (line_items, warnings).
    """
    warnings: list[str] = []

    # 1. Find header blocks
    header_blocks = [b for b in all_blocks if _TABLE_HEADER_LABELS.search(b.text)]
    if not header_blocks:
        return [], []

    header_top = min(_bbox_top(b) for b in header_blocks)
    header_bottom = max(_bbox_bottom(b) for b in header_blocks)

    # 2. Collect blocks below header
    body_blocks = [
        b for b in all_blocks if _bbox_top(b) > header_bottom
        and not _TOTAL_LABELS.search(b.text)
        and not _SUBTOTAL_LABELS.search(b.text)
        and not _TAX_LABELS.search(b.text)
    ]
    if not body_blocks:
        return [], []

    # 3. Cluster into rows by y-center
    body_blocks_sorted = sorted(body_blocks, key=_bbox_center_y)
    rows: list[list[OCRBlock]] = []
    current_row: list[OCRBlock] = [body_blocks_sorted[0]]
    for block in body_blocks_sorted[1:]:
        if abs(_bbox_center_y(block) - _bbox_center_y(current_row[0])) <= ROW_Y_TOLERANCE:
            current_row.append(block)
        else:
            rows.append(sorted(current_row, key=_bbox_left))
            current_row = [block]
    if current_row:
        rows.append(sorted(current_row, key=_bbox_left))

    # 4. Identify column mapping from header blocks
    header_sorted = sorted(header_blocks, key=_bbox_left)

    def _classify_header(text: str) -> Optional[str]:
        t = text.lower()
        if re.search(r"desc|particular|item|charge|service", t):
            return "description"
        if re.search(r"qty|quantity|hours", t):
            return "quantity"
        if re.search(r"rate|price|unit", t):
            return "unit_price"
        if re.search(r"amount|total", t):
            return "amount"
        return None

    # Build column center positions for nearest-neighbor assignment
    # col_map_centers: list of (field_name, center_x, col_width_half)
    col_map_centers: list[tuple[str, float, float]] = []
    for hb in header_sorted:
        field_name = _classify_header(hb.text)
        if field_name:
            cx = (_bbox_left(hb) + _bbox_right(hb)) / 2.0
            half_w = max((_bbox_right(hb) - _bbox_left(hb)) / 2.0, 50.0)
            col_map_centers.append((field_name, cx, half_w))

    if not col_map_centers:
        warnings.append("Line items could not be extracted reliably")
        return [], warnings

    # 5. Build line items – assign each body block to nearest column center
    items: list[LineItem] = []
    for row in rows:
        if not row:
            continue
        cells: dict[str, list[str]] = {}
        confidences: list[float] = []

        for block in row:
            bx = _bbox_center_x(block)
            # Find nearest column center within 3× the column half-width
            best_col: Optional[str] = None
            best_dist = float("inf")
            for (col_name, cx, half_w) in col_map_centers:
                dist = abs(bx - cx)
                max_allowed = half_w * 3 + 30   # generous but bounded
                if dist < best_dist and dist <= max_allowed:
                    best_dist = dist
                    best_col = col_name
            if best_col is not None:
                cells.setdefault(best_col, []).append(block.text.strip())
                confidences.append(block.confidence)

        if not cells:
            continue

        desc_raw  = " ".join(cells.get("description", []))
        qty_raw   = " ".join(cells.get("quantity",    []))
        price_raw = " ".join(cells.get("unit_price",  []))
        amt_raw   = " ".join(cells.get("amount",      []))

        qty   = parse_amount(qty_raw)   if qty_raw   else None
        price = parse_amount(price_raw) if price_raw else None
        amt   = parse_amount(amt_raw)   if amt_raw   else None

        # Only include rows that have at least a description or an amount
        if not desc_raw and amt is None:
            continue

        avg_conf = sum(confidences) / len(confidences) if confidences else None
        items.append(LineItem(
            description=desc_raw or None,
            quantity=qty,
            unit_price=price,
            amount=amt,
            confidence=round(avg_conf, 3) if avg_conf else None,
        ))

    if not items:
        warnings.append("Line items could not be extracted reliably")

    return items, warnings


def _bbox_center_x(block: OCRBlock) -> float:
    return (_bbox_left(block) + _bbox_right(block)) / 2.0


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

@dataclass
class ExtractionResult:
    vendor: Optional[str] = None
    vendor_confidence: float = 0.0
    customer: Optional[str] = None
    customer_confidence: float = 0.0
    invoice_number: Optional[str] = None
    invoice_number_confidence: float = 0.0
    invoice_date: Optional[str] = None
    invoice_date_confidence: float = 0.0
    currency: Optional[str] = None
    subtotal: Optional[float] = None
    subtotal_confidence: float = 0.0
    tax: Optional[float] = None
    tax_confidence: float = 0.0
    total: Optional[float] = None
    total_confidence: float = 0.0
    line_items: List[LineItem] = field(default_factory=list)
    line_item_warnings: List[str] = field(default_factory=list)
    raw_text: str = ""


def extract_invoice_fields(blocks: List[OCRBlock]) -> ExtractionResult:
    """
    Main entry point.  Takes a flat list of OCRBlock objects (all pages)
    and returns an ExtractionResult.
    """
    result = ExtractionResult()

    # Raw text for debugging
    result.raw_text = "\n".join(b.text for b in blocks)

    # Currency (scan entire document first)
    result.currency = detect_currency(blocks)

    # Invoice number
    inv_num = _extract_text_field(_INV_NUM_LABELS, blocks)
    if inv_num.value:
        # strip leading colon/space
        result.invoice_number = re.sub(r"^[:\s]+", "", inv_num.value).strip()
        result.invoice_number_confidence = inv_num.confidence

    # Invoice date
    inv_date = _extract_text_field(_INV_DATE_LABELS, blocks)
    if inv_date.value:
        raw_date = re.sub(r"^[:\s]+", "", inv_date.value).strip()
        # Remove leading label-like prefixes
        raw_date = re.sub(r"(?i)^(invoice\s*date|bill\s*date|date)\s*:?\s*", "", raw_date).strip()
        normalised, ambiguous = parse_date(raw_date)
        result.invoice_date = normalised
        result.invoice_date_confidence = inv_date.confidence if not ambiguous else inv_date.confidence * 0.6

    # Subtotal
    subtotal_amt, subtotal_conf = _extract_amount_field(_SUBTOTAL_LABELS, blocks)
    result.subtotal = subtotal_amt
    result.subtotal_confidence = subtotal_conf

    # Tax (multi-component)
    tax_amt, tax_conf, tax_warnings = _extract_tax(blocks)
    result.tax = tax_amt
    result.tax_confidence = tax_conf

    # Total
    total_amt, total_conf = _extract_amount_field(_TOTAL_LABELS, blocks)
    result.total = total_amt
    result.total_confidence = total_conf

    # Vendor
    vendor = _extract_vendor(blocks)
    result.vendor = vendor.value
    result.vendor_confidence = vendor.confidence

    # Customer
    customer = _extract_customer(blocks)
    result.customer = customer.value
    result.customer_confidence = customer.confidence

    # Line items
    result.line_items, result.line_item_warnings = _extract_line_items(blocks)

    return result
