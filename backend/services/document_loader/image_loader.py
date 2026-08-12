from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from utils.exceptions import DocumentLoadError
from utils.logger import get_logger

logger = get_logger(__name__)


def load_image(data: bytes, filename: str) -> "np.ndarray":
    """Decode image bytes → BGR NumPy array."""
    try:
        pil_img = Image.open(io.BytesIO(data))
        pil_img.verify()  # raises on corrupt data
    except (UnidentifiedImageError, Exception) as exc:
        raise DocumentLoadError(f"Cannot decode image '{filename}': {exc}") from exc

    # Re-open after verify() (verify exhausts the file object)
    try:
        pil_img = Image.open(io.BytesIO(data)).convert("RGB")
        arr = np.array(pil_img, dtype=np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        logger.info("Loaded image '%s' shape=%s", filename, bgr.shape)
        return bgr
    except Exception as exc:
        raise DocumentLoadError(f"Failed to convert image '{filename}': {exc}") from exc
