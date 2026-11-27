"""Read and write the experiment's grayscale PNGs."""

from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAY_FULL_SCALE = {
    "L": 255.0,
    "I;16": 65535.0,
    "I;16L": 65535.0,
    "I;16B": 65535.0,
}


def load_gray_float(path):
    """Load an 8-bit or 16-bit grayscale PNG as float64 in [0, 1]."""
    with Image.open(path) as source:
        full_scale = GRAY_FULL_SCALE.get(source.mode)
        if full_scale is None:
            raise ValueError(f"{path}: expected 8-bit or 16-bit grayscale, got {source.mode}")
        return np.asarray(source, dtype=np.float64) / full_scale


def save_16bit_png(path, image):
    """Encode a normalized float image as a 16-bit grayscale PNG."""
    pixels = np.rint(np.clip(image, 0.0, 1.0) * 65535).astype(np.uint16)
    Image.fromarray(pixels).save(path)
