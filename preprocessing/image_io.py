"""RGB loading, image validation and channel normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NEUTRAL_RGB = (124, 116, 104)


def read_rgb(image: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    """Read an image as uint8 RGB; ndarray inputs must already be RGB."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            result = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
    elif isinstance(image, Image.Image):
        result = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    elif isinstance(image, np.ndarray):
        result = image
    else:
        raise TypeError("image must be a path, PIL image, or uint8 RGB ndarray.")
    if result.ndim != 3 or result.shape[2] != 3 or min(result.shape[:2]) < 1:
        raise ValueError("image must have nonempty shape (height, width, 3).")
    if result.dtype != np.uint8:
        raise ValueError("RGB ndarray inputs must use uint8 values; do not supply normalized tensors.")
    return np.ascontiguousarray(result).copy()


def _rgb_triplet(value: Sequence[int], name: str) -> tuple[int, int, int]:
    if len(value) != 3 or any(int(v) != v or not 0 <= int(v) <= 255 for v in value):
        raise ValueError(f"{name} must contain three integer RGB values in [0, 255].")
    return tuple(int(v) for v in value)


def _image_size(value: Sequence[int], name: str) -> tuple[int, int]:
    if len(value) != 2 or any(int(v) != v or int(v) < 1 for v in value):
        raise ValueError(f"{name} must contain positive integer (height, width).")
    return int(value[0]), int(value[1])


def normalize_image_to_tensor(
    image_rgb: np.ndarray,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
):
    """Convert uint8 RGB to a normalized float32 CHW torch tensor."""
    import torch

    image_rgb = read_rgb(image_rgb)
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    if mean_array.shape != (3,) or std_array.shape != (3,):
        raise ValueError("mean and std must each contain three channel values.")
    if not np.isfinite(mean_array).all() or not np.isfinite(std_array).all() or (std_array <= 0).any():
        raise ValueError("Normalization statistics must be finite and std must be positive.")
    normalized = (image_rgb.astype(np.float32) / 255.0 - mean_array) / std_array
    return torch.from_numpy(np.ascontiguousarray(normalized.transpose(2, 0, 1)))
