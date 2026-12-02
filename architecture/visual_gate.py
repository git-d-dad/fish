"""Reliability-weighted fusion of whole-fish and eye features."""
from __future__ import annotations

import torch
from torch import nn


class VisualReliabilityGate(nn.Module):
    def __init__(self, feature_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feature_dim * 4, feature_dim), nn.ReLU(inplace=True), nn.Linear(feature_dim, 2))

    def forward(self, whole: torch.Tensor, eye: torch.Tensor):
        descriptor = torch.cat([whole, eye, (whole - eye).abs(), whole * eye], dim=1)
        weights = torch.softmax(self.net(descriptor), dim=1)
        first, second = weights[:, :1], weights[:, 1:]
        return first * whole + second * eye, first, second
