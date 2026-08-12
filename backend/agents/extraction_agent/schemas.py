from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel


# Quadrilateral bounding box: 4 points, each [x, y]
BoundingBox = List[List[float]]


class OCRBlock(BaseModel):
    text: str
    confidence: float
    bounding_box: BoundingBox
    page_number: int


class PageResult(BaseModel):
    page_number: int
    blocks: List[OCRBlock]


class DocumentMeta(BaseModel):
    filename: str
    content_type: str
    page_count: int


class ExtractionResponse(BaseModel):
    status: str
    document: DocumentMeta
    pages: List[PageResult]


# ---------------------------------------------------------------------------
# Milestone 2 – structured invoice schemas
# ---------------------------------------------------------------------------


class LineItem(BaseModel):
    description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None
    confidence: Optional[float] = None


class InvoiceData(BaseModel):
    vendor: Optional[str] = None
    customer: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    currency: Optional[str] = None
    subtotal: Optional[float] = None
    tax: Optional[float] = None
    total: Optional[float] = None
    line_items: List[LineItem] = []


class StructuredExtractionResponse(BaseModel):
    status: str                          # SUCCESS | PARTIAL_SUCCESS | FAILED
    invoice: InvoiceData
    overall_confidence: Optional[float] = None
    missing_fields: List[str] = []
    validation_warnings: List[str] = []
    raw_text: Optional[str] = None
    # populated only when debug=True is passed
    pages: Optional[List[PageResult]] = None
