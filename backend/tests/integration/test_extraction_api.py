from __future__ import annotations

import io
import struct
import zlib
from typing import List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from agents.extraction_agent.schemas import OCRBlock
from services.ocr.base import BaseOCREngine


# ---------------------------------------------------------------------------
# Fake OCR engine (same pattern as unit tests)
# ---------------------------------------------------------------------------

class FakeOCREngine(BaseOCREngine):
    FIXED_BLOCKS = [
        OCRBlock(
            text="ABC Technologies",
            confidence=0.97,
            bounding_box=[[20.0, 30.0], [260.0, 30.0], [260.0, 60.0], [20.0, 60.0]],
            page_number=1,
        )
    ]

    def run(self, image: np.ndarray, page_number: int) -> List[OCRBlock]:
        return [
            OCRBlock(
                text=b.text,
                confidence=b.confidence,
                bounding_box=b.bounding_box,
                page_number=page_number,
            )
            for b in self.FIXED_BLOCKS
        ]


# ---------------------------------------------------------------------------
# App fixture with DI override
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from apps.api.main import create_app
    from apps.api import dependencies

    app = create_app()

    # Override the OCR engine dependency
    fake_engine = FakeOCREngine()

    from agents.extraction_agent.agent import ExtractionAgent

    def fake_get_extraction_agent():
        return ExtractionAgent(ocr_engine=fake_engine)

    app.dependency_overrides[dependencies.get_extraction_agent] = fake_get_extraction_agent

    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def _make_png_bytes(width: int = 10, height: int = 10) -> bytes:
    def _chunk(name: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + name + data
        return c + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)

    header = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    ihdr = _chunk(b"IHDR", ihdr_data)
    raw_rows = [b"\x00" + b"\xff\x00\x00" * width for _ in range(height)]
    compressed = zlib.compress(b"".join(raw_rows))
    idat = _chunk(b"IDAT", compressed)
    iend = _chunk(b"IEND", b"")
    return header + ihdr + idat + iend


def _make_jpg_bytes() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (10, 10), color=(100, 150, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def _make_pdf_bytes(pages: int = 2) -> bytes:
    import fitz
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}")
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "healthy"}


class TestExtractEndpoint:
    def test_jpg_upload(self, client):
        data = _make_jpg_bytes()
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("invoice.jpg", data, "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "success"
        assert body["document"]["filename"] == "invoice.jpg"
        assert body["document"]["page_count"] == 1
        assert len(body["pages"]) == 1
        assert body["pages"][0]["page_number"] == 1

    def test_png_upload(self, client):
        data = _make_png_bytes()
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("scan.png", data, "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["document"]["page_count"] == 1

    def test_pdf_upload_multi_page(self, client):
        data = _make_pdf_bytes(pages=2)
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("invoice.pdf", data, "application/pdf")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["document"]["page_count"] == 2
        assert len(body["pages"]) == 2
        assert body["pages"][0]["page_number"] == 1
        assert body["pages"][1]["page_number"] == 2

    def test_ocr_blocks_in_response(self, client):
        data = _make_jpg_bytes()
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("invoice.jpg", data, "image/jpeg")},
        )
        assert resp.status_code == 200
        blocks = resp.json()["pages"][0]["blocks"]
        assert len(blocks) == 1
        block = blocks[0]
        assert "text" in block
        assert "confidence" in block
        assert "bounding_box" in block
        assert len(block["bounding_box"]) == 4

    def test_unsupported_extension_returns_415(self, client):
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("invoice.gif", b"data", "image/gif")},
        )
        assert resp.status_code == 415

    def test_oversized_upload_returns_413(self, client):
        # Generate ~11 MB of data to exceed 10 MB default
        big_data = b"x" * (11 * 1024 * 1024)
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("big.jpg", big_data, "image/jpeg")},
        )
        assert resp.status_code == 413

    def test_corrupt_image_returns_422(self, client):
        resp = client.post(
            "/api/v1/extract",
            files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
        )
        assert resp.status_code == 422
