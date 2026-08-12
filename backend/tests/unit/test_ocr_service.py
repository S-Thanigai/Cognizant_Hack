from __future__ import annotations

from typing import List
from unittest.mock import MagicMock

import numpy as np
import pytest

from agents.extraction_agent.schemas import BoundingBox, OCRBlock
from services.ocr.base import BaseOCREngine
from services.ocr.easyocr_engine import _map_result


# ---------------------------------------------------------------------------
# Fake OCR engine for testing
# ---------------------------------------------------------------------------

class FakeOCREngine(BaseOCREngine):
    """Deterministic OCR engine that never touches EasyOCR or disk."""

    def __init__(self, blocks: List[OCRBlock] | None = None) -> None:
        self._blocks = blocks or []

    def run(self, image: np.ndarray, page_number: int) -> List[OCRBlock]:
        # Return pre-set blocks with the correct page_number
        return [
            OCRBlock(
                text=b.text,
                confidence=b.confidence,
                bounding_box=b.bounding_box,
                page_number=page_number,
            )
            for b in self._blocks
        ]


# ---------------------------------------------------------------------------
# Tests for _map_result (normalisation helper)
# ---------------------------------------------------------------------------

class TestMapResult:
    def _sample_item(self, text: str = "Hello", confidence: float = 0.95):
        bbox = [[10.0, 20.0], [100.0, 20.0], [100.0, 40.0], [10.0, 40.0]]
        return (bbox, text, confidence)

    def test_text_preserved(self):
        item = self._sample_item(text="Invoice")
        block = _map_result(item, page_number=1)
        assert block.text == "Invoice"

    def test_confidence_preserved(self):
        item = self._sample_item(confidence=0.88)
        block = _map_result(item, page_number=1)
        assert abs(block.confidence - 0.88) < 1e-6

    def test_page_number_set(self):
        item = self._sample_item()
        block = _map_result(item, page_number=3)
        assert block.page_number == 3

    def test_bounding_box_shape(self):
        item = self._sample_item()
        block = _map_result(item, page_number=1)
        assert len(block.bounding_box) == 4
        for pt in block.bounding_box:
            assert len(pt) == 2

    def test_bounding_box_values(self):
        bbox = [[5, 10], [50, 10], [50, 30], [5, 30]]
        item = (bbox, "text", 0.9)
        block = _map_result(item, page_number=1)
        assert block.bounding_box[0] == [5.0, 10.0]
        assert block.bounding_box[2] == [50.0, 30.0]


# ---------------------------------------------------------------------------
# Tests for FakeOCREngine (used in integration tests)
# ---------------------------------------------------------------------------

class TestFakeOCREngine:
    def _make_blocks(self) -> List[OCRBlock]:
        return [
            OCRBlock(
                text="Test",
                confidence=0.99,
                bounding_box=[[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]],
                page_number=1,
            )
        ]

    def test_returns_blocks(self):
        engine = FakeOCREngine(self._make_blocks())
        image = np.zeros((100, 100), dtype=np.uint8)
        blocks = engine.run(image, page_number=1)
        assert len(blocks) == 1
        assert blocks[0].text == "Test"

    def test_page_number_overridden(self):
        engine = FakeOCREngine(self._make_blocks())
        image = np.zeros((100, 100), dtype=np.uint8)
        blocks = engine.run(image, page_number=5)
        assert blocks[0].page_number == 5

    def test_empty_blocks(self):
        engine = FakeOCREngine([])
        image = np.zeros((100, 100), dtype=np.uint8)
        blocks = engine.run(image, page_number=1)
        assert blocks == []
