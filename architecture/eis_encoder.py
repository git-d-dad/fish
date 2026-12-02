"""R/X convolutional encoder with frequency attention and projection."""
from __future__ import annotations

import torch
from torch import nn


class EISEncoder(nn.Module):
    def __init__(self, in_channels: int = 2, feature_dim: int = 256, use_attention: bool = True):
        super().__init__()
        self.use_attention = bool(use_attention)
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
        )
        self.attn = nn.Conv1d(128, 1, 1)
        self.proj = nn.Sequential(
            nn.Linear(128, feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 2 or x.shape[2] < 1:
            raise ValueError("EIS input must have shape (batch, 2, frequency_points).")
        h = self.conv(x)
        if self.use_attention:
            attention = torch.softmax(self.attn(h).squeeze(1), dim=-1)
            pooled = (h * attention.unsqueeze(1)).sum(-1)
        else:
            attention = torch.full(
                (x.shape[0], h.shape[-1]), 1.0 / h.shape[-1], device=x.device, dtype=x.dtype,
            )
            pooled = h.mean(-1)
        return self.proj(pooled), attention
