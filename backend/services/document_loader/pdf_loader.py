from __future__ import annotations

import io
from typing import List

import pymupdf as fitz  # PyMuPDF
import numpy as np
import cv2

from utils.exceptions import DocumentLoadError
from utils.logger import get_logger

logger = get_logger(__name__)


def load_pdf(data: bytes, filename: str, dpi: int = 250) -> List["np.ndarray"]:
    """
    Render each PDF page → BGR NumPy array.

    Returns pages in order (0-indexed internally; callers assign 1-based numbers).
    """
    try:
        doc = fitz.open(stream=io.BytesIO(data), filetype="pdf")
    except Exception as exc:
        raise DocumentLoadError(f"Cannot open PDF '{filename}': {exc}") from exc

    if doc.page_count == 0:
        raise DocumentLoadError(f"PDF '{filename}' has no pages.")

    scale = dpi / 72.0  # PyMuPDF default is 72 DPI
    matrix = fitz.Matrix(scale, scale)

    pages: List[np.ndarray] = []
    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        # pix.samples → raw RGB bytes
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, 3
        )
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        pages.append(bgr)

    doc.close()
    logger.info("Loaded PDF '%s' pages=%d dpi=%d", filename, len(pages), dpi)
    return pages
