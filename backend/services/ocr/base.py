from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

import numpy as np

from agents.extraction_agent.schemas import OCRBlock


class BaseOCREngine(ABC):
    """Abstract OCR engine interface."""

    @abstractmethod
    def run(self, image: np.ndarray, page_number: int) -> List[OCRBlock]:
        """
        Run OCR on a single preprocessed image.

        Args:
            image: Grayscale or BGR NumPy array.
            page_number: 1-based page number for block metadata.

        Returns:
            List of OCRBlock instances.
        """
        ...
