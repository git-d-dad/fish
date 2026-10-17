"""Eq. (4): frequency-wise attention pooling and 128-to-256 projection."""
from torch import nn


class FrequencyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Conv1d(128, 1, kernel_size=1)
        self.projection = nn.Sequential(
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU())

    def forward(self, features):
        # features: [B,128,L]; softmax acts only along frequency.
        weights = self.score(features).softmax(dim=-1)
        pooled = (features * weights).sum(dim=-1)
        return self.projection(pooled), weights.squeeze(1)
