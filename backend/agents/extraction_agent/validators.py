from __future__ import annotations

import math
from typing import List, Optional, Tuple

from utils.exceptions import (
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from services.document_loader.loader import ALL_SUPPORTED

import os


def validate_upload(filename: str, size_bytes: int, max_bytes: int) -> None:
    """Validate file extension and size before any processing."""
    ext = os.path.splitext(filename.lower())[1]
    if ext not in ALL_SUPPORTED:
        raise UnsupportedFileTypeError(filename)
    if size_bytes > max_bytes:
        raise FileTooLargeError(size_bytes, max_bytes)


# ---------------------------------------------------------------------------
# Milestone 2 – invoice-level business validation
# ---------------------------------------------------------------------------

#: Relative tolerance for floating-point amount comparisons.
_AMOUNT_REL_TOLERANCE = 0.02   # 2 %
#: Absolute tolerance (rupees / dollars) for rounding differences.
_AMOUNT_ABS_TOLERANCE = 1.0


def _approx_equal(a: float, b: float) -> bool:
    """True when |a-b| is within absolute OR relative tolerance."""
    diff = abs(a - b)
    return diff <= _AMOUNT_ABS_TOLERANCE or diff <= _AMOUNT_REL_TOLERANCE * max(abs(a), abs(b), 1.0)


def validate_invoice_amounts(
    subtotal: Optional[float],
    tax: Optional[float],
    total: Optional[float],
    line_items_amounts: List[Optional[float]],
) -> List[str]:
    """
    Return a list of human-readable validation warnings.
    Does NOT raise exceptions – missing fields are treated as warnings.
    """
    warnings: List[str] = []

    # A. subtotal + tax ≈ total
    if subtotal is not None and tax is not None and total is not None:
        computed = subtotal + tax
        if not _approx_equal(computed, total):
            warnings.append(
                f"subtotal ({subtotal}) + tax ({tax}) = {computed:.2f} "
                f"does not match total ({total})"
            )
    elif subtotal is not None and tax is None and total is not None:
        # No tax found – check subtotal ≈ total (zero-tax invoice)
        if not _approx_equal(subtotal, total):
            warnings.append(
                f"subtotal ({subtotal}) does not match total ({total}) "
                f"and no tax was found"
            )

    # B. sum(line_item.amount) ≈ subtotal when line items exist
    li_amounts = [a for a in line_items_amounts if a is not None]
    if li_amounts and subtotal is not None:
        li_sum = sum(li_amounts)
        if not _approx_equal(li_sum, subtotal):
            warnings.append(
                f"Sum of line item amounts ({li_sum:.2f}) does not match "
                f"subtotal ({subtotal})"
            )

    # C. total >= subtotal when tax is positive
    if total is not None and subtotal is not None and tax is not None and tax > 0:
        if total < subtotal - _AMOUNT_ABS_TOLERANCE:
            warnings.append(
                f"total ({total}) is less than subtotal ({subtotal}) "
                f"even though tax ({tax}) is positive"
            )

    return warnings


_IMPORTANT_FIELDS = ("vendor", "invoice_number", "invoice_date", "total")


def collect_missing_fields(
    vendor: Optional[str],
    invoice_number: Optional[str],
    invoice_date: Optional[str],
    total: Optional[float],
) -> List[str]:
    """Return list of important field names that could not be extracted."""
    missing: List[str] = []
    mapping = {
        "vendor": vendor,
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "total": total,
    }
    for name, val in mapping.items():
        if val is None:
            missing.append(name)
    return missing


def compute_overall_confidence(
    field_confidences: List[Tuple[str, Optional[float]]],
) -> Optional[float]:
    """
    Weighted average of per-field confidences for important fields.
    Returns None if no field was extracted at all.
    """
    valid = [(name, c) for name, c in field_confidences if c is not None and c > 0]
    if not valid:
        return None
    avg = sum(c for _, c in valid) / len(valid)
    return round(avg, 3)


def determine_status(
    missing_fields: List[str],
    validation_warnings: List[str],
    ocr_failed: bool = False,
) -> str:
    """
    SUCCESS        – important fields extracted, no critical validation warnings
    PARTIAL_SUCCESS – OCR OK but fields missing or validation warns
    FAILED         – document / OCR processing itself failed
    """
    if ocr_failed:
        return "FAILED"
    if not missing_fields and not validation_warnings:
        return "SUCCESS"
    return "PARTIAL_SUCCESS"
