"""Detector output validation and restoration to original-image coordinates."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class DetectionError(RuntimeError):
    """The requested fish mask or eye box could not be obtained."""


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _prediction_result(model, bgr: np.ndarray, kwargs: dict):
    results = model.predict(source=bgr, verbose=False, **kwargs)
    if not isinstance(results, (list, tuple)):
        results = list(results)
    if len(results) != 1:
        raise DetectionError("A single input image must produce one detector result object.")
    result = results[0]
    shape = getattr(result, "orig_shape", None)
    if shape is not None and tuple(shape) != tuple(bgr.shape[:2]):
        raise DetectionError("Detector result coordinates do not match the original image shape.")
    return result


def _box_arrays(result):
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "xyxy", None) is None:
        return np.empty((0, 4)), np.empty(0), None
    xyxy = _numpy(boxes.xyxy).astype(float)
    if xyxy.ndim != 2 or xyxy.shape[1] != 4:
        raise DetectionError("Detector boxes must have shape (detections, 4).")
    confidence = getattr(boxes, "conf", None)
    confidence = np.ones(len(xyxy)) if confidence is None else _numpy(confidence).reshape(-1).astype(float)
    classes = getattr(boxes, "cls", None)
    classes = None if classes is None else _numpy(classes).reshape(-1)
    if len(confidence) != len(xyxy) or (classes is not None and len(classes) != len(xyxy)):
        raise DetectionError("Detector box metadata have inconsistent lengths.")
    return xyxy, confidence, classes


def _restore_raw_mask(raw: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Undo centered letterbox padding before resizing a raw mask to the image."""
    height, width = shape
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise DetectionError("A segmentation mask must be a finite 2-D array.")
    if raw.shape != shape:
        mask_h, mask_w = raw.shape
        gain = min(mask_w / width, mask_h / height)
        new_w, new_h = max(1, round(width * gain)), max(1, round(height * gain))
        left = max(0, round((mask_w - new_w) / 2 - .1))
        top = max(0, round((mask_h - new_h) / 2 - .1))
        raw = raw[top:min(mask_h, top + new_h), left:min(mask_w, left + new_w)]
        if not raw.size:
            raise DetectionError("The restored segmentation mask is empty.")
        raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR)
    return (raw > .5).astype(np.uint8) * 255


def _mask_at(result, index: int, shape: tuple[int, int]) -> np.ndarray:
    masks = getattr(result, "masks", None)
    if masks is None:
        raise DetectionError("The fish model did not return instance-segmentation masks.")
    polygons = getattr(masks, "xy", None)
    if polygons is not None and index < len(polygons):
        polygon = np.asarray(polygons[index], dtype=float)
        if polygon.ndim == 2 and polygon.shape[0] >= 3 and polygon.shape[1] == 2 and np.isfinite(polygon).all():
            mask = np.zeros(shape, dtype=np.uint8)
            points = np.rint(polygon).astype(np.int32)
            cv2.fillPoly(mask, [points], 255)
            return mask
    raw = getattr(masks, "data", None)
    if raw is None:
        raise DetectionError("The fish model returned neither usable polygons nor mask arrays.")
    raw = _numpy(raw)
    if raw.ndim != 3 or index >= raw.shape[0]:
        raise DetectionError("The segmentation masks do not correspond to detector boxes.")
    return _restore_raw_mask(raw[index], shape)
