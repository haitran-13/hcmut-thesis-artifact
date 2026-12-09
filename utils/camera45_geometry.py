"""Camera45 crop helpers for the rewritten evaluation pipeline."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

CropBox = Tuple[int, int, int, int]


def clamp_crop_box(center_x: int, center_y: int, size: int, width: int, height: int) -> CropBox:
    """Return an in-bounds square crop box as (x0, y0, x1, y1)."""
    if size <= 0:
        raise ValueError("size must be positive")
    if size > width or size > height:
        raise ValueError("size must fit inside image")

    half = size // 2
    x0 = center_x - half
    y0 = center_y - half
    x0 = max(0, min(width - size, x0))
    y0 = max(0, min(height - size, y0))
    return x0, y0, x0 + size, y0 + size


def crop_resize_rgb(image_rgb: np.ndarray, box: CropBox, output_size: int) -> np.ndarray:
    """Crop an RGB image and resize it to output_size x output_size."""
    x0, y0, x1, y1 = box
    crop = image_rgb[y0:y1, x0:x1]
    if crop.size == 0:
        raise ValueError("empty crop")
    return cv2.resize(crop, (output_size, output_size), interpolation=cv2.INTER_LINEAR)


def normalize_chw(image_rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB HWC image to float32 NCHW in [0, 1]."""
    norm = image_rgb.astype(np.float32) / 255.0
    chw = np.transpose(norm, (2, 0, 1))
    return np.expand_dims(chw, axis=0)
