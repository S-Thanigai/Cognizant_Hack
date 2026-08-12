from __future__ import annotations

import cv2
import numpy as np

from utils.exceptions import PreprocessingError
from utils.logger import get_logger

logger = get_logger(__name__)

# Resize if any dimension exceeds this (pixels)
MAX_DIMENSION = 4000
# Resize if any dimension is below this (pixels)
MIN_DIMENSION = 100


def preprocess(image: np.ndarray) -> np.ndarray:
    """
    Conservative preprocessing for OCR.

    Steps:
      1. Convert to grayscale.
      2. Apply CLAHE for light contrast normalisation.
      3. Resize if dimensions are extreme.
      4. Return single-channel uint8 image ready for EasyOCR.
    """
    try:
        if image is None or image.size == 0:
            raise PreprocessingError("Empty image received.")

        # --- Grayscale ---
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # --- Light contrast normalisation (CLAHE) ---
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)

        # --- Conservative resize ---
        h, w = enhanced.shape[:2]
        enhanced = _maybe_resize(enhanced, h, w)

        return enhanced

    except PreprocessingError:
        raise
    except Exception as exc:
        raise PreprocessingError(str(exc)) from exc


def _maybe_resize(image: np.ndarray, h: int, w: int) -> np.ndarray:
    """Resize only if image is extremely large or small."""
    max_side = max(h, w)
    min_side = min(h, w)

    if max_side > MAX_DIMENSION:
        scale = MAX_DIMENSION / max_side
        new_w, new_h = int(w * scale), int(h * scale)
        logger.debug("Downscaling image from (%d,%d) to (%d,%d)", w, h, new_w, new_h)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if min_side < MIN_DIMENSION and min_side > 0:
        scale = MIN_DIMENSION / min_side
        new_w, new_h = int(w * scale), int(h * scale)
        logger.debug("Upscaling image from (%d,%d) to (%d,%d)", w, h, new_w, new_h)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    return image
