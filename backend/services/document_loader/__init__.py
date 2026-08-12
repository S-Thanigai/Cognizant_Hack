from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PageImage:
    """A single page rendered as a NumPy image (BGR, uint8)."""

    page_number: int  # 1-based
    image: np.ndarray = field(repr=False)
