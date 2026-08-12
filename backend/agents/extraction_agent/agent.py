from __future__ import annotations

from typing import List, Optional

from agents.extraction_agent.schemas import (
    DocumentMeta,
    ExtractionResponse,
    InvoiceData,
    LineItem,
    PageResult,
    StructuredExtractionResponse,
)
from agents.extraction_agent.validators import (
    collect_missing_fields,
    compute_overall_confidence,
    determine_status,
    validate_invoice_amounts,
    validate_upload,
)
from services.document_loader.loader import load_document
from services.field_extraction.extractor import extract_invoice_fields
from services.ocr.base import BaseOCREngine
from services.preprocessing.image_processor import preprocess
from utils.logger import get_logger

logger = get_logger(__name__)


class ExtractionAgent:
    """
    Orchestrates: validation → document loading → preprocessing → OCR → response.

    The OCR engine is injected so it can be swapped in tests or future milestones.
    """

    def __init__(self, ocr_engine: BaseOCREngine) -> None:
        self._ocr = ocr_engine

    def run(
        self,
        data: bytes,
        filename: str,
        content_type: str,
        max_upload_bytes: int,
        pdf_dpi: int,
    ) -> ExtractionResponse:
        # 1. Validate
        validate_upload(filename, len(data), max_upload_bytes)

        # 2. Load document → list of PageImage
        pages = load_document(data, filename, pdf_dpi=pdf_dpi)
        page_count = len(pages)
        logger.info("Document '%s' loaded  pages=%d", filename, page_count)

        # 3. Preprocess + OCR each page
        page_results: List[PageResult] = []
        for page in pages:
            processed = preprocess(page.image)
            blocks = self._ocr.run(processed, page.page_number)
            page_results.append(PageResult(page_number=page.page_number, blocks=blocks))

        return ExtractionResponse(
            status="success",
            document=DocumentMeta(
                filename=filename,
                content_type=content_type,
                page_count=page_count,
            ),
            pages=page_results,
        )

    def run_structured(
        self,
        data: bytes,
        filename: str,
        content_type: str,
        max_upload_bytes: int,
        pdf_dpi: int,
        debug: bool = False,
    ) -> StructuredExtractionResponse:
        """
        Full pipeline: OCR → field extraction → validation → StructuredExtractionResponse.
        """
        # 1. Validate upload
        validate_upload(filename, len(data), max_upload_bytes)

        # 2. Load + OCR
        pages = load_document(data, filename, pdf_dpi=pdf_dpi)
        page_count = len(pages)
        logger.info("Document '%s' loaded  pages=%d (structured)", filename, page_count)

        page_results: List[PageResult] = []
        all_blocks = []
        for page in pages:
            processed = preprocess(page.image)
            blocks = self._ocr.run(processed, page.page_number)
            page_results.append(PageResult(page_number=page.page_number, blocks=blocks))
            all_blocks.extend(blocks)

        # 3. Field extraction
        extraction = extract_invoice_fields(all_blocks)

        # 4. Validation
        li_amounts = [item.amount for item in extraction.line_items]
        amount_warnings = validate_invoice_amounts(
            subtotal=extraction.subtotal,
            tax=extraction.tax,
            total=extraction.total,
            line_items_amounts=li_amounts,
        )
        all_warnings = amount_warnings + extraction.line_item_warnings

        missing = collect_missing_fields(
            vendor=extraction.vendor,
            invoice_number=extraction.invoice_number,
            invoice_date=extraction.invoice_date,
            total=extraction.total,
        )

        # 5. Confidence
        field_confidences = [
            ("vendor",          extraction.vendor_confidence or None),
            ("invoice_number",  extraction.invoice_number_confidence or None),
            ("invoice_date",    extraction.invoice_date_confidence or None),
            ("subtotal",        extraction.subtotal_confidence or None),
            ("tax",             extraction.tax_confidence or None),
            ("total",           extraction.total_confidence or None),
        ]
        overall_confidence = compute_overall_confidence(field_confidences)

        # 6. Status
        status = determine_status(
            missing_fields=missing,
            validation_warnings=all_warnings,
        )

        # 7. Assemble response
        invoice = InvoiceData(
            vendor=extraction.vendor,
            customer=extraction.customer,
            invoice_number=extraction.invoice_number,
            invoice_date=extraction.invoice_date,
            currency=extraction.currency,
            subtotal=extraction.subtotal,
            tax=extraction.tax,
            total=extraction.total,
            line_items=extraction.line_items,
        )

        return StructuredExtractionResponse(
            status=status,
            invoice=invoice,
            overall_confidence=overall_confidence,
            missing_fields=missing,
            validation_warnings=all_warnings,
            raw_text=extraction.raw_text,
            pages=page_results if debug else None,
        )
