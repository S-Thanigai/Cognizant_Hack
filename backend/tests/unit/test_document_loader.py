from __future__ import annotations

import io
import struct
import zlib

import numpy as np
import pytest

from services.document_loader.loader import load_document
from utils.exceptions import DocumentLoadError, UnsupportedFileTypeError


# ---------------------------------------------------------------------------
# Helpers to build minimal valid image bytes
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 10, height: int = 10) -> bytes:
    """Return a minimal valid PNG byte string."""
    def _chunk(name: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + name + data
        return c + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)

    header = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = _chunk(b"IHDR", ihdr_data)

    raw_rows = []
    for _ in range(height):
        row = b"\x00" + b"\xff\x00\x00" * width  # filter + RGB red
        raw_rows.append(row)
    raw = b"".join(raw_rows)
    compressed = zlib.compress(raw)
    idat = _chunk(b"IDAT", compressed)
    iend = _chunk(b"IEND", b"")
    return header + ihdr + idat + iend


def _make_jpg_bytes() -> bytes:
    """Return minimal JPEG bytes via Pillow."""
    from PIL import Image
    buf = io.BytesIO()
    img = Image.new("RGB", (10, 10), color=(128, 64, 32))
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_pdf_bytes(pages: int = 2) -> bytes:
    """Return a minimal valid multi-page PDF (text only, readable by PyMuPDF)."""
    import fitz
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1} content")
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestImageLoader:
    def test_load_jpg(self):
        data = _make_jpg_bytes()
        pages = load_document(data, "invoice.jpg")
        assert len(pages) == 1
        assert pages[0].page_number == 1
        assert isinstance(pages[0].image, np.ndarray)

    def test_load_jpeg_extension(self):
        data = _make_jpg_bytes()
        pages = load_document(data, "receipt.jpeg")
        assert len(pages) == 1

    def test_load_png(self):
        data = _make_png_bytes()
        pages = load_document(data, "scan.png")
        assert len(pages) == 1
        assert pages[0].image.shape[2] == 3  # BGR

    def test_unsupported_extension_raises(self):
        with pytest.raises(UnsupportedFileTypeError):
            load_document(b"data", "file.gif")

    def test_unsupported_txt_raises(self):
        with pytest.raises(UnsupportedFileTypeError):
            load_document(b"hello", "file.txt")

    def test_corrupt_image_raises(self):
        with pytest.raises(DocumentLoadError):
            load_document(b"not-an-image", "corrupt.jpg")


class TestPDFLoader:
    def test_load_single_page_pdf(self):
        data = _make_pdf_bytes(pages=1)
        pages = load_document(data, "invoice.pdf")
        assert len(pages) == 1
        assert pages[0].page_number == 1

    def test_load_multi_page_pdf(self):
        data = _make_pdf_bytes(pages=3)
        pages = load_document(data, "multi.pdf")
        assert len(pages) == 3
        assert [p.page_number for p in pages] == [1, 2, 3]

    def test_page_images_are_arrays(self):
        data = _make_pdf_bytes(pages=2)
        pages = load_document(data, "invoice.pdf")
        for page in pages:
            assert isinstance(page.image, np.ndarray)
            assert page.image.ndim == 3

    def test_corrupt_pdf_raises(self):
        with pytest.raises(DocumentLoadError):
            load_document(b"%PDF-corrupt garbage", "bad.pdf")
