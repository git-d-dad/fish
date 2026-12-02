"""Image encoder interface with the fixed Simple CNN backbone."""
from __future__ import annotations

import torch
from torch import nn

from .image_backbone import SimpleImageBackbone


class ImageEncoder(nn.Module):
    """The explicitly specified ``simple_cnn`` image encoder."""

    def __init__(self, feature_dim: int = 256, backbone: str = "simple_cnn", pretrained: bool = False):
        super().__init__()
        self.feature_dim = feature_dim
        self.backbone_name = backbone
        if backbone != "simple_cnn":
            raise ValueError("This method implementation specifies image_backbone='simple_cnn'.")
        if pretrained:
            raise ValueError("simple_cnn has no supplied pretrained weights; set pretrained=False.")
        self.net = SimpleImageBackbone(feature_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.net(x)
