"""
Dependency injection providers for FastAPI.

The OCR engine is constructed once at application startup and cached.
"""
from __future__ import annotations

from functools import lru_cache

from agents.extraction_agent.agent import ExtractionAgent
from services.ocr.base import BaseOCREngine
from services.ocr.easyocr_engine import EasyOCREngine
from config.settings import settings


@lru_cache(maxsize=1)
def get_ocr_engine() -> BaseOCREngine:
    """Singleton OCR engine - constructed exactly once per process."""
    return EasyOCREngine(
        languages=settings.ocr_language_list,
        gpu=settings.ocr_gpu,
    )


def get_extraction_agent() -> ExtractionAgent:
    """Return agent wired with the singleton OCR engine."""
    return ExtractionAgent(ocr_engine=get_ocr_engine())
