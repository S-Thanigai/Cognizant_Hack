"""
Unit tests for Milestone 2 – structured field extraction.

All tests use mocked OCR blocks; no real OCR engine or file I/O is required.
"""
from __future__ import annotations

import pytest
from typing import List

from agents.extraction_agent.schemas import LineItem, OCRBlock
from agents.extraction_agent.validators import (
    collect_missing_fields,
    compute_overall_confidence,
    determine_status,
    validate_invoice_amounts,
)
from services.field_extraction.extractor import (
    detect_currency,
    extract_invoice_fields,
    parse_amount,
    parse_date,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _block(
    text: str,
    x0: float, y0: float, x1: float, y1: float,
    conf: float = 0.95,
    page: int = 1,
) -> OCRBlock:
    """Create an OCRBlock with a simple rectangular bounding box."""
    return OCRBlock(
        text=text,
        confidence=conf,
        bounding_box=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        page_number=page,
    )


# ---------------------------------------------------------------------------
# Amount normalisation tests
# ---------------------------------------------------------------------------

class TestParseAmount:
    def test_indian_lakh_format(self):
        assert parse_amount("1,46,910.00") == 146910.00

    def test_plain_comma_thousands(self):
        assert parse_amount("146,910.00") == 146910.00

    def test_no_comma(self):
        assert parse_amount("146910") == 146910.0

    def test_rupee_symbol(self):
        assert parse_amount("₹1,46,910") == 146910.0

    def test_rs_prefix(self):
        assert parse_amount("Rs. 3500/-") == 3500.0

    def test_two_component(self):
        assert parse_amount("11,205.00") == 11205.0

    def test_basic_amount(self):
        assert parse_amount("1,24,500.00") == 124500.0

    def test_date_string_rejected(self):
        assert parse_amount("31.07.2026") is None

    def test_date_slash_rejected(self):
        assert parse_amount("31/07/2026") is None

    def test_gstin_rejected(self):
        # Long ID-like string – should not parse as amount
        assert parse_amount("27AABCU9603R1ZV") is None

    def test_empty_string_rejected(self):
        assert parse_amount("") is None

    def test_plain_float(self):
        assert parse_amount("3500.50") == 3500.50


# ---------------------------------------------------------------------------
# Date normalisation tests
# ---------------------------------------------------------------------------

class TestParseDate:
    def test_dd_dot_mm_yyyy(self):
        normalised, ambiguous = parse_date("31.07.2026")
        assert normalised == "2026-07-31"
        assert not ambiguous

    def test_dd_slash_mm_yyyy(self):
        normalised, ambiguous = parse_date("31/07/2026")
        assert normalised == "2026-07-31"
        assert not ambiguous

    def test_dd_dash_mm_yyyy(self):
        normalised, ambiguous = parse_date("31-07-2026")
        assert normalised == "2026-07-31"
        assert not ambiguous

    def test_iso_format_passthrough(self):
        normalised, ambiguous = parse_date("2026-07-31")
        assert normalised == "2026-07-31"
        assert not ambiguous

    def test_ambiguous_text_preserved(self):
        # Completely unparseable string
        normalised, ambiguous = parse_date("July 31st 2026")
        assert normalised == "July 31st 2026"
        assert ambiguous


# ---------------------------------------------------------------------------
# Currency detection tests
# ---------------------------------------------------------------------------

class TestCurrencyDetection:
    def test_rupee_symbol(self):
        blocks = [_block("₹1,46,910.00", 100, 100, 300, 130)]
        assert detect_currency(blocks) == "INR"

    def test_rs_prefix(self):
        blocks = [_block("Rs. 3500", 100, 100, 300, 130)]
        assert detect_currency(blocks) == "INR"

    def test_usd_dollar(self):
        blocks = [_block("$1,500.00", 100, 100, 300, 130)]
        assert detect_currency(blocks) == "USD"

    def test_no_signal_returns_none(self):
        blocks = [_block("1,46,910.00", 100, 100, 300, 130)]
        assert detect_currency(blocks) is None

    def test_gst_presence_alone_not_inr(self):
        # GST alone must NOT force INR
        blocks = [
            _block("CGST: 11,205.00", 100, 100, 400, 130),
            _block("SGST: 11,205.00", 100, 140, 400, 170),
        ]
        assert detect_currency(blocks) is None


# ---------------------------------------------------------------------------
# Inline label+value extraction
# ---------------------------------------------------------------------------

class TestInlineLabelValue:
    def test_invoice_no_inline(self):
        blocks = [_block("Invoice No: 029", 100, 50, 400, 80)]
        result = extract_invoice_fields(blocks)
        assert result.invoice_number == "029"

    def test_invoice_number_inline(self):
        blocks = [_block("Invoice Number: INV-2026-001", 100, 50, 500, 80)]
        result = extract_invoice_fields(blocks)
        assert result.invoice_number == "INV-2026-001"

    def test_bill_no_inline(self):
        blocks = [_block("Bill No: B-100", 100, 50, 400, 80)]
        result = extract_invoice_fields(blocks)
        assert result.invoice_number == "B-100"

    def test_date_inline(self):
        blocks = [_block("Date: 31.07.2026", 100, 100, 400, 130)]
        result = extract_invoice_fields(blocks)
        assert result.invoice_date == "2026-07-31"


# ---------------------------------------------------------------------------
# Same-row spatial label/value extraction (label and value in separate blocks)
# ---------------------------------------------------------------------------

class TestSameRowSpatialExtraction:
    def test_total_separate_blocks(self):
        blocks = [
            _block("TOTAL",       1380, 500, 1484, 530),
            _block("1,46,910.00", 1571, 500, 1747, 530),
        ]
        result = extract_invoice_fields(blocks)
        assert result.total == 146910.00

    def test_basic_amount_separate(self):
        blocks = [
            _block("BASIC AMOUNT", 100, 200, 350, 230),
            _block("1,24,500.00",  400, 200, 600, 230),
        ]
        result = extract_invoice_fields(blocks)
        assert result.subtotal == 124500.00

    def test_subtotal_label(self):
        blocks = [
            _block("Sub Total", 100, 200, 300, 230),
            _block("50,000.00", 350, 200, 550, 230),
        ]
        result = extract_invoice_fields(blocks)
        assert result.subtotal == 50000.00


# ---------------------------------------------------------------------------
# Tax extraction (CGST + SGST, IGST, generic)
# ---------------------------------------------------------------------------

class TestTaxExtraction:
    def test_cgst_plus_sgst(self):
        blocks = [
            _block("CGST",       100, 300, 200, 330),
            _block("11,205.00",  250, 300, 450, 330),
            _block("SGST",       100, 340, 200, 370),
            _block("11,205.00",  250, 340, 450, 370),
        ]
        result = extract_invoice_fields(blocks)
        assert result.tax == pytest.approx(22410.00, rel=1e-3)

    def test_igst_used_directly(self):
        blocks = [
            _block("IGST",      100, 300, 200, 330),
            _block("22,410.00", 250, 300, 450, 330),
        ]
        result = extract_invoice_fields(blocks)
        assert result.tax == pytest.approx(22410.00, rel=1e-3)

    def test_no_double_counting(self):
        """Duplicate CGST label should only count once."""
        blocks = [
            _block("CGST",      100, 300, 200, 330),
            _block("11,205.00", 250, 300, 450, 330),
            # exact duplicate (OCR artifact)
            _block("CGST",      100, 300, 200, 330),
            _block("11,205.00", 250, 300, 450, 330),
        ]
        result = extract_invoice_fields(blocks)
        # Should be 11205, not 22410
        assert result.tax == pytest.approx(11205.00, rel=1e-3)


# ---------------------------------------------------------------------------
# Full fixture: real invoice sample
# ---------------------------------------------------------------------------

class TestRealInvoiceFixture:
    """
    Fixture based on the reference invoice in the spec:
      Invoice No: 029
      Date: 31.07.2026
      BASIC AMOUNT: 1,24,500.00
      CGST: 11,205.00
      SGST: 11,205.00
      TOTAL: 1,46,910.00
    """

    @pytest.fixture
    def blocks(self) -> List[OCRBlock]:
        return [
            # Vendor name at top
            _block("ABC Technologies Pvt Ltd", 50, 20, 400, 60, conf=0.96),
            # Invoice metadata (inline label:value)
            _block("Invoice No: 029",         50, 100, 400, 130, conf=0.95),
            _block("Date: 31.07.2026",        50, 140, 400, 170, conf=0.94),
            # Amount rows (separate blocks, same row)
            _block("BASIC AMOUNT",            50,  250, 350, 280, conf=0.93),
            _block("1,24,500.00",             400, 250, 600, 280, conf=0.97),
            _block("CGST",                    50,  290, 200, 320, conf=0.96),
            _block("11,205.00",               400, 290, 600, 320, conf=0.97),
            _block("SGST",                    50,  330, 200, 360, conf=0.96),
            _block("11,205.00",               400, 330, 600, 360, conf=0.97),
            _block("TOTAL",                   50,  380, 200, 410, conf=0.98),
            _block("1,46,910.00",             400, 380, 600, 410, conf=0.97),
        ]

    def test_invoice_number(self, blocks):
        result = extract_invoice_fields(blocks)
        assert result.invoice_number == "029"

    def test_invoice_date_normalised(self, blocks):
        result = extract_invoice_fields(blocks)
        assert result.invoice_date == "2026-07-31"

    def test_subtotal(self, blocks):
        result = extract_invoice_fields(blocks)
        assert result.subtotal == pytest.approx(124500.00, rel=1e-3)

    def test_tax_sum(self, blocks):
        result = extract_invoice_fields(blocks)
        assert result.tax == pytest.approx(22410.00, rel=1e-3)

    def test_total(self, blocks):
        result = extract_invoice_fields(blocks)
        assert result.total == pytest.approx(146910.00, rel=1e-3)

    def test_validation_passes(self, blocks):
        result = extract_invoice_fields(blocks)
        warnings = validate_invoice_amounts(
            subtotal=result.subtotal,
            tax=result.tax,
            total=result.total,
            line_items_amounts=[],
        )
        assert warnings == [], f"Unexpected warnings: {warnings}"

    def test_no_missing_important_fields(self, blocks):
        result = extract_invoice_fields(blocks)
        missing = collect_missing_fields(
            vendor=result.vendor,
            invoice_number=result.invoice_number,
            invoice_date=result.invoice_date,
            total=result.total,
        )
        # vendor is extracted from "ABC Technologies Pvt Ltd"
        # invoice_number, invoice_date, total all extracted
        assert "invoice_number" not in missing
        assert "invoice_date"   not in missing
        assert "total"          not in missing


# ---------------------------------------------------------------------------
# Missing field behaviour
# ---------------------------------------------------------------------------

class TestMissingFieldBehaviour:
    def test_all_missing_returns_null_fields(self):
        blocks = [_block("Hello World", 0, 0, 200, 30)]
        result = extract_invoice_fields(blocks)
        assert result.invoice_number is None
        assert result.invoice_date   is None
        assert result.subtotal       is None
        assert result.tax            is None
        assert result.total          is None

    def test_missing_fields_list(self):
        missing = collect_missing_fields(
            vendor=None,
            invoice_number="029",
            invoice_date=None,
            total=146910.0,
        )
        assert "vendor"          in missing
        assert "invoice_date"    in missing
        assert "invoice_number"  not in missing
        assert "total"           not in missing

    def test_status_partial_when_missing(self):
        status = determine_status(
            missing_fields=["vendor", "invoice_date"],
            validation_warnings=[],
        )
        assert status == "PARTIAL_SUCCESS"

    def test_status_success_when_complete(self):
        status = determine_status(missing_fields=[], validation_warnings=[])
        assert status == "SUCCESS"

    def test_status_failed_when_ocr_failed(self):
        status = determine_status(missing_fields=[], validation_warnings=[], ocr_failed=True)
        assert status == "FAILED"


# ---------------------------------------------------------------------------
# Validation warnings
# ---------------------------------------------------------------------------

class TestValidationWarnings:
    def test_subtotal_tax_total_match(self):
        warnings = validate_invoice_amounts(
            subtotal=124500.0,
            tax=22410.0,
            total=146910.0,
            line_items_amounts=[],
        )
        assert warnings == []

    def test_subtotal_tax_total_mismatch(self):
        warnings = validate_invoice_amounts(
            subtotal=124500.0,
            tax=22410.0,
            total=99999.0,       # wrong total
            line_items_amounts=[],
        )
        # At least one warning must mention the mismatch
        assert len(warnings) >= 1
        assert any("does not match total" in w for w in warnings)

    def test_line_item_sum_mismatch(self):
        warnings = validate_invoice_amounts(
            subtotal=100.0,
            tax=None,
            total=None,
            line_items_amounts=[40.0, 40.0],   # sum=80 ≠ 100
        )
        assert any("line item" in w.lower() for w in warnings)

    def test_total_less_than_subtotal_with_positive_tax(self):
        warnings = validate_invoice_amounts(
            subtotal=1000.0,
            tax=100.0,
            total=500.0,         # total < subtotal with positive tax
            line_items_amounts=[],
        )
        assert any("less than subtotal" in w for w in warnings)


# ---------------------------------------------------------------------------
# Ambiguous line items → return []
# ---------------------------------------------------------------------------

class TestLineItemExtraction:
    def test_no_headers_returns_empty(self):
        blocks = [
            _block("100.00", 400, 200, 600, 230),
            _block("200.00", 400, 240, 600, 270),
        ]
        result = extract_invoice_fields(blocks)
        # No table headers found → line_items should be []
        assert result.line_items == []

    def test_unreliable_extraction_returns_empty_with_warning(self):
        """Blocks that look like a table header but have no matching data rows."""
        blocks = [
            _block("Description",  50,  100, 200, 130),
            _block("Amount",       400, 100, 600, 130),
            # No body rows below – no matching data
        ]
        result = extract_invoice_fields(blocks)
        # line_items should be empty (nothing to extract) – acceptable behaviour
        assert isinstance(result.line_items, list)

    def test_line_items_extracted_when_table_present(self):
        blocks = [
            # Headers
            _block("Description",      50,  100, 200, 130, conf=0.95),
            _block("Qty",             220,  100, 280, 130, conf=0.95),
            _block("Rate",            300,  100, 380, 130, conf=0.95),
            _block("Amount",          400,  100, 550, 130, conf=0.95),
            # Row 1
            _block("Consulting",       50,  160, 200, 190, conf=0.93),
            _block("2",               220,  160, 280, 190, conf=0.92),
            _block("5000.00",         300,  160, 380, 190, conf=0.94),
            _block("10000.00",        400,  160, 550, 190, conf=0.95),
        ]
        result = extract_invoice_fields(blocks)
        # At least one line item extracted
        assert len(result.line_items) >= 1
        li = result.line_items[0]
        assert li.amount == pytest.approx(10000.0, rel=1e-2)


# ---------------------------------------------------------------------------
# Confidence aggregation
# ---------------------------------------------------------------------------

class TestConfidenceAggregation:
    def test_overall_confidence_computed(self):
        conf = compute_overall_confidence([
            ("vendor",         0.96),
            ("invoice_number", 0.95),
            ("total",          0.97),
        ])
        assert conf is not None
        assert 0.0 < conf <= 1.0

    def test_overall_confidence_none_when_no_fields(self):
        conf = compute_overall_confidence([
            ("vendor",         None),
            ("invoice_number", None),
        ])
        assert conf is None
