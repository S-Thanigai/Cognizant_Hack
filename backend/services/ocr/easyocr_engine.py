from __future__ import annotations

from typing import List

import numpy as np

from agents.extraction_agent.schemas import OCRBlock, BoundingBox
from services.ocr.base import BaseOCREngine
from utils.exceptions import OCRError
from utils.logger import get_logger

logger = get_logger(__name__)


class EasyOCREngine(BaseOCREngine):
    """
    EasyOCR implementation of BaseOCREngine.

    The easyocr.Reader is initialised ONCE at construction time and reused
    for every subsequent call to run().
    """

    def __init__(self, languages: List[str], gpu: bool = False) -> None:
        try:
            import easyocr  # lazy import so tests can mock without the model

            logger.info(
                "Initialising EasyOCR reader  languages=%s  gpu=%s", languages, gpu
            )
            self._reader = easyocr.Reader(languages, gpu=gpu)
            logger.info("EasyOCR reader ready.")
        except Exception as exc:
            raise OCRError(f"EasyOCR initialisation failed: {exc}") from exc

    def run(self, image: np.ndarray, page_number: int) -> List[OCRBlock]:
        """Run EasyOCR on a single image and return normalised OCRBlock list."""
        try:
            logger.info("OCR start  page=%d", page_number)
            raw = self._reader.readtext(image, detail=1)
            blocks = [_map_result(item, page_number) for item in raw]
            logger.info("OCR end  page=%d  blocks=%d", page_number, len(blocks))
            return blocks
        except Exception as exc:
            raise OCRError(f"EasyOCR readtext failed on page {page_number}: {exc}") from exc


def _map_result(item: tuple, page_number: int) -> OCRBlock:
    """
    Map a single EasyOCR result tuple to an OCRBlock.

    EasyOCR result format: (bbox, text, confidence)
    bbox: [[x0,y0],[x1,y1],[x2,y2],[x3,y3]]
    """
    bbox_raw, text, confidence = item
    bounding_box: BoundingBox = [
        [float(pt[0]), float(pt[1])] for pt in bbox_raw
    ]
    return OCRBlock(
        text=text,
        confidence=float(confidence),
        bounding_box=bounding_box,
        page_number=page_number,
    )
