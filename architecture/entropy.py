"""Normalized posterior entropy used by reliability gates."""
from __future__ import annotations

import math

import torch


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Return normalized categorical entropy with shape ``(batch, 1)``."""
    if logits.shape[-1] < 2:
        raise ValueError("At least two classes are required for normalized entropy.")
    probability = torch.softmax(logits, dim=1).clamp_min(1e-8)
    return -(probability * probability.log()).sum(1, keepdim=True) / math.log(logits.shape[1])
