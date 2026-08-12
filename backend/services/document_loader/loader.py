from __future__ import annotations

from typing import List

import numpy as np

from services.document_loader import PageImage
from services.document_loader.image_loader import load_image
from services.document_loader.pdf_loader import load_pdf
from utils.exceptions import UnsupportedFileTypeError

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
ALL_SUPPORTED = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_PDF_EXTENSIONS


def load_document(data: bytes, filename: str, pdf_dpi: int = 250) -> List[PageImage]:
    """
    Load a document (image or PDF) and return an ordered list of PageImage objects.
    """
    ext = _get_extension(filename)

    if ext in SUPPORTED_IMAGE_EXTENSIONS:
        img = load_image(data, filename)
        return [PageImage(page_number=1, image=img)]

    if ext in SUPPORTED_PDF_EXTENSIONS:
        pages_raw = load_pdf(data, filename, dpi=pdf_dpi)
        return [
            PageImage(page_number=i + 1, image=img)
            for i, img in enumerate(pages_raw)
        ]

    raise UnsupportedFileTypeError(filename)


def _get_extension(filename: str) -> str:
    import os
    return os.path.splitext(filename.lower())[1]
