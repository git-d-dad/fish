"""Final classification loss and optional active-branch auxiliary supervision."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F


def compute_loss(outputs: dict, labels: torch.Tensor, config: dict, experiment: dict | None = None):
    """Return ``(weighted_total, included_unweighted_loss_terms)``.

    A7 disables auxiliary supervision rather than deleting internal probability
    heads used by the reliability gate. Inactive modality losses are omitted.
    """
    experiment = experiment or {}
    model_config = config.get("model", {})
    enabled = bool(experiment.get("use_auxiliary_heads", model_config.get("auxiliary_heads", True)))
    if outputs.get("auxiliary_supervision") is False:
        enabled = False
    modalities = tuple(experiment.get("modalities", outputs.get("active_modalities", ("whole", "eye", "eis"))))
    weights = {
        "final_loss": 1.0, "whole_loss": 0.2, "eye_loss": 0.2,
        "impedance_loss": 0.2, "visual_loss": 0.2,
    }
    weights.update(config.get("loss_weights", {}))
    if any(not math.isfinite(float(value)) or float(value) < 0 for value in weights.values()):
        raise ValueError("Loss weights must be finite and nonnegative.")
    if float(weights["final_loss"]) <= 0:
        raise ValueError("final_loss weight must be positive.")
    smoothing = float(config.get("training", {}).get("label_smoothing", 0.0))
    if not 0 <= smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1).")
    parts = {"final_loss": F.cross_entropy(outputs["logits_final"], labels, label_smoothing=smoothing)}
    if enabled:
        active = {
            "whole_loss": "whole" in modalities,
            "eye_loss": "eye" in modalities,
            "impedance_loss": "eis" in modalities,
            "visual_loss": bool({"whole", "eye"}.intersection(modalities)),
        }
        logit_keys = {
            "whole_loss": "logits_whole", "eye_loss": "logits_eye",
            "impedance_loss": "logits_impedance", "visual_loss": "logits_visual",
        }
        for key, include in active.items():
            if include and float(weights[key]) > 0:
                parts[key] = F.cross_entropy(outputs[logit_keys[key]], labels, label_smoothing=smoothing)
    total = sum(float(weights[key]) * loss for key, loss in parts.items())
    return total, parts


loss_from_outputs = compute_loss
