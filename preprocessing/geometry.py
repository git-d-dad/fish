"""Fish bounding boxes, circular eye regions and aspect-preserving resize."""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from .image_io import NEUTRAL_RGB, read_rgb, _image_size, _rgb_triplet
from .detector_results import DetectionError


def resize_with_padding(
    image_rgb: np.ndarray,
    output_size: Sequence[int],
    padding_rgb: Sequence[int] = NEUTRAL_RGB,
) -> np.ndarray:
    """Aspect-preserving resize and centered padding; size is (height, width)."""
    image_rgb = read_rgb(image_rgb)
    out_h, out_w = _image_size(output_size, "output_size")
    padding_rgb = _rgb_triplet(padding_rgb, "padding_rgb")
    height, width = image_rgb.shape[:2]
    ratio = min(out_w / width, out_h / height)
    new_w = min(out_w, max(1, round(width * ratio)))
    new_h = min(out_h, max(1, round(height * ratio)))
    resized = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((out_h, out_w, 3), padding_rgb, dtype=np.uint8)
    left, top = (out_w - new_w) // 2, (out_h - new_h) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Return inclusive original-image pixel bounds (x1, y1, x2, y2)."""
    ys, xs = np.where(np.asarray(mask) > 0)
    if not len(xs):
        raise DetectionError("The selected fish segmentation mask is empty.")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def expand_bbox(
    box: Sequence[float], margin_ratio: float, width: int, height: int,
) -> tuple[int, int, int, int]:
    """Expand an inclusive box and clip it to the original image."""
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite([x1, y1, x2, y2, margin_ratio]).all() or margin_ratio < 0:
        raise ValueError("Box coordinates must be finite and margin_ratio nonnegative.")
    mx, my = (x2 - x1 + 1) * margin_ratio, (y2 - y1 + 1) * margin_ratio
    return (
        max(0, int(math.floor(x1 - mx))), max(0, int(math.floor(y1 - my))),
        min(width - 1, int(math.ceil(x2 + mx))), min(height - 1, int(math.ceil(y2 + my))),
    )


def circular_eye_roi(
    image_rgb: np.ndarray,
    box: Sequence[float],
    box_expand_ratio: float = 1.5,
    circle_expand_ratio: float = 1.2,
    background_rgb: Sequence[int] = NEUTRAL_RGB,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Crop a circular eye ROI; returned center/radius remain in original coordinates.

    Regions beyond the original image and outside the circle use background_rgb.
    Expansion follows the bounding-box extent convention of the image pipeline.
    """
    image_rgb = read_rgb(image_rgb)
    background_rgb = _rgb_triplet(background_rgb, "background_rgb")
    x1, y1, x2, y2 = map(float, box)
    if not np.isfinite([x1, y1, x2, y2, box_expand_ratio, circle_expand_ratio]).all():
        raise ValueError("Eye geometry must be finite.")
    if x2 <= x1 or y2 <= y1 or box_expand_ratio <= 0 or circle_expand_ratio <= 0:
        raise ValueError("Eye box and expansion ratios must have positive extent.")
    height, width = image_rgb.shape[:2]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    radius = max(x2 - x1 + 1, y2 - y1 + 1) * box_expand_ratio * circle_expand_ratio / 2
    side = max(1, int(math.ceil(2 * radius)))
    left, top = int(math.floor(cx - radius)), int(math.floor(cy - radius))
    patch = np.full((side, side, 3), background_rgb, dtype=np.uint8)
    sx1, sy1 = max(0, left), max(0, top)
    sx2, sy2 = min(width, left + side), min(height, top + side)
    if sx2 <= sx1 or sy2 <= sy1:
        raise DetectionError("The selected eye box does not overlap the original image.")
    dx1, dy1 = sx1 - left, sy1 - top
    patch[dy1:dy1 + sy2 - sy1, dx1:dx1 + sx2 - sx1] = image_rgb[sy1:sy2, sx1:sx2]
    yy, xx = np.ogrid[:side, :side]
    circle = ((xx - (cx - left)) ** 2 + (yy - (cy - top)) ** 2 <= radius ** 2)
    patch[~circle] = background_rgb
    return patch, circle.astype(np.uint8) * 255, (float(cx), float(cy), float(radius))
