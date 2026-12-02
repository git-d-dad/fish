"""Build paired visual inputs with caller-supplied fish and eye detectors.

Both detectors operate in the original-image coordinate system. Optional
Ultralytics loading stays inside the model-loading method; no weights download.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from .image_io import (
    NEUTRAL_RGB, read_rgb, normalize_image_to_tensor, _image_size, _rgb_triplet,
)
from .geometry import bbox_from_mask, expand_bbox, circular_eye_roi, resize_with_padding
from .detector_results import DetectionError, _prediction_result, _box_arrays, _mask_at


class YOLOImagePreprocessor:
    """Build normalized whole-fish and circular-eye inputs from one RGB image.

    Fish selection maximizes ``mask_area * (0.5 + confidence)``. Eye selection
    uses the highest-confidence eligible box. By default, its center must lie in
    the selected fish's original-image bounding box. A missing target raises
    DetectionError rather than silently supplying an unprocessed image.

    Weights must be existing local files; there is no automatic weight download.
    Instead of weights, compatible objects exposing ``predict`` can be injected.
    """

    def __init__(
        self, fish_weights: str | Path | None = None, eye_weights: str | Path | None = None, *,
        fish_model=None, eye_model=None, fish_conf: float = .25, eye_conf: float = .25,
        imgsz: int = 640, background_rgb: Sequence[int] = NEUTRAL_RGB,
        fish_margin_ratio: float = .08, eye_box_expand_ratio: float = 1.5,
        eye_circle_expand_ratio: float = 1.2, whole_size: Sequence[int] = (224, 384),
        eye_size: Sequence[int] = (224, 224), device: str | int | None = None,
        fish_class_id: int | None = None, eye_class_id: int | None = None,
        require_eye_in_fish_bbox: bool = True,
    ):
        for name, supplied_model, weights in (("fish", fish_model, fish_weights), ("eye", eye_model, eye_weights)):
            if (supplied_model is None) == (weights is None):
                raise ValueError(f"Supply either {name}_weights or {name}_model, but not both.")
            if supplied_model is not None and not callable(getattr(supplied_model, "predict", None)):
                raise TypeError(f"{name}_model must expose a callable predict method.")
            if weights is not None and not Path(weights).is_file():
                raise FileNotFoundError(f"The supplied {name} weights file does not exist: {weights}")
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (fish_conf, eye_conf)):
            raise ValueError("Detection confidence thresholds must be in [0, 1].")
        if int(imgsz) != imgsz or imgsz <= 0:
            raise ValueError("imgsz must be a positive integer.")
        if not all(math.isfinite(v) and v > 0 for v in (eye_box_expand_ratio, eye_circle_expand_ratio)):
            raise ValueError("Eye expansion ratios must be finite and positive.")
        if not math.isfinite(fish_margin_ratio) or fish_margin_ratio < 0:
            raise ValueError("fish_margin_ratio must be finite and nonnegative.")
        for class_id in (fish_class_id, eye_class_id):
            if class_id is not None and (int(class_id) != class_id or class_id < 0):
                raise ValueError("Optional detector class identifiers must be nonnegative integers.")
        self.fish_model, self.eye_model = fish_model, eye_model
        self.fish_weights, self.eye_weights = fish_weights, eye_weights
        self.fish_conf, self.eye_conf, self.imgsz = float(fish_conf), float(eye_conf), int(imgsz)
        self.background_rgb = _rgb_triplet(background_rgb, "background_rgb")
        self.fish_margin_ratio = float(fish_margin_ratio)
        self.eye_box_expand_ratio, self.eye_circle_expand_ratio = float(eye_box_expand_ratio), float(eye_circle_expand_ratio)
        self.whole_size, self.eye_size = _image_size(whole_size, "whole_size"), _image_size(eye_size, "eye_size")
        self.device = device
        self.fish_class_id, self.eye_class_id = fish_class_id, eye_class_id
        self.require_eye_in_fish_bbox = bool(require_eye_in_fish_bbox)

    def _load_models(self):
        if self.fish_model is None or self.eye_model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError("Install ultralytics to load YOLO weights, or inject compatible model objects.") from exc
            if self.fish_model is None:
                self.fish_model = YOLO(str(self.fish_weights))
            if self.eye_model is None:
                self.eye_model = YOLO(str(self.eye_weights))

    @staticmethod
    def _eligible(index, confidence, classes, threshold, class_id):
        if not math.isfinite(float(confidence[index])) or not threshold <= confidence[index] <= 1:
            return False
        if class_id is not None:
            if classes is None:
                raise DetectionError("Class filtering requires detector class metadata.")
            return bool(classes[index] == class_id)
        return True

    def process(self, image: str | Path | Image.Image | np.ndarray) -> dict[str, Any]:
        rgb = read_rgb(image)
        self._load_models()
        # Ultralytics expects BGR for ndarray sources. Both models see exactly
        # the same image and therefore return the same coordinate system.
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        options = {"imgsz": self.imgsz}
        if self.device is not None:
            options["device"] = self.device
        fish_result = _prediction_result(self.fish_model, bgr, dict(options, conf=self.fish_conf))
        fish_boxes, fish_confs, fish_classes = _box_arrays(fish_result)
        best_mask, best_conf, best_score = None, None, -math.inf
        for index in range(len(fish_boxes)):
            if not self._eligible(index, fish_confs, fish_classes, self.fish_conf, self.fish_class_id):
                continue
            mask = _mask_at(fish_result, index, rgb.shape[:2])
            area = int(np.count_nonzero(mask))
            if area and area * (.5 + fish_confs[index]) > best_score:
                best_mask, best_conf = mask, float(fish_confs[index])
                best_score = area * (.5 + fish_confs[index])
        if best_mask is None:
            raise DetectionError("No eligible fish instance-segmentation mask was detected.")
        fish_bbox = bbox_from_mask(best_mask)

        eye_result = _prediction_result(self.eye_model, bgr, dict(options, conf=self.eye_conf))
        eye_boxes, eye_confs, eye_classes = _box_arrays(eye_result)
        best_eye, eye_confidence = None, -math.inf
        height, width = rgb.shape[:2]
        for index, box in enumerate(eye_boxes):
            if not self._eligible(index, eye_confs, eye_classes, self.eye_conf, self.eye_class_id):
                continue
            if not np.isfinite(box).all():
                continue
            x1, y1, x2, y2 = box
            if x2 <= x1 or y2 <= y1:
                continue
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if not (0 <= cx < width and 0 <= cy < height):
                continue
            if self.require_eye_in_fish_bbox and not (fish_bbox[0] <= cx <= fish_bbox[2] and fish_bbox[1] <= cy <= fish_bbox[3]):
                continue
            clipped = np.array([max(0, x1), max(0, y1), min(width - 1, x2), min(height - 1, y2)])
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                continue
            if eye_confs[index] > eye_confidence:
                best_eye, eye_confidence = tuple(float(v) for v in clipped), float(eye_confs[index])
        if best_eye is None:
            raise DetectionError("No eligible eye box was detected for the selected fish.")

        crop_bbox = expand_bbox(fish_bbox, self.fish_margin_ratio, width, height)
        cutout = np.full_like(rgb, self.background_rgb)
        cutout[best_mask > 0] = rgb[best_mask > 0]
        x1, y1, x2, y2 = crop_bbox
        whole_crop = cutout[y1:y2 + 1, x1:x2 + 1].copy()
        eye_crop, eye_circle_mask, circle = circular_eye_roi(
            rgb, best_eye, self.eye_box_expand_ratio, self.eye_circle_expand_ratio, self.background_rgb,
        )
        whole_image = resize_with_padding(whole_crop, self.whole_size, self.background_rgb)
        eye_image = resize_with_padding(eye_crop, self.eye_size, self.background_rgb)
        return {
            "whole_image": whole_image,
            "eye_image": eye_image,
            "whole_tensor": normalize_image_to_tensor(whole_image),
            "eye_tensor": normalize_image_to_tensor(eye_image),
            "fish_mask": best_mask,
            "fish_bbox": fish_bbox,
            "fish_crop_bbox": crop_bbox,
            "eye_box": best_eye,
            "eye_circle": circle,
            "eye_circle_mask": eye_circle_mask,
            "fish_confidence": best_conf,
            "eye_confidence": eye_confidence,
        }

    __call__ = process
