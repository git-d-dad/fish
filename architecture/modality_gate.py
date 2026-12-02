"""Reliability-weighted fusion of visual and EIS features."""
from __future__ import annotations

import torch
from torch import nn

from .entropy import entropy_from_logits


class ModalityReliabilityGate(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim * 2 + num_classes * 2 + 2, feature_dim),
            nn.ReLU(inplace=True), nn.Linear(feature_dim, 2),
        )

    def forward(self, visual, eis, logits_visual, logits_eis):
        visual_entropy = entropy_from_logits(logits_visual)
        eis_entropy = entropy_from_logits(logits_eis)
        descriptor = torch.cat([
            visual, eis, torch.softmax(logits_visual, 1), torch.softmax(logits_eis, 1),
            visual_entropy, eis_entropy,
        ], dim=1)
        weights = torch.softmax(self.net(descriptor), dim=1)
        first, second = weights[:, :1], weights[:, 1:]
        return first * visual + second * eis, first, second, visual_entropy, eis_entropy
