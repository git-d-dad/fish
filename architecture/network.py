"""Complete GLI-RGFNet composition, classification heads, and forward path."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .entropy import entropy_from_logits
from .image_encoder import ImageEncoder
from .eis_encoder import EISEncoder
from .visual_gate import VisualReliabilityGate
from .modality_gate import ModalityReliabilityGate


class GLIRGFNet(nn.Module):
    """Multimodal encoder with explicitly selected comparison operations.

    ``use_auxiliary_heads`` is retained as a configuration compatibility name;
    it controls auxiliary *supervision*. Probability heads needed by the
    reliability gate remain present, including in A7.
    """

    def __init__(
        self, num_classes: int = 3, feature_dim: int = 256,
        image_backbone: str = "simple_cnn", pretrained: bool = False,
        use_visual_gate: bool = True, use_modality_gate: bool = True,
        use_auxiliary_heads: bool = True, use_modality_dropout: bool = True,
        modality_dropout_prob: dict | None = None, use_eis_attention: bool = True,
        active_modalities: tuple[str, ...] = ("whole", "eye", "eis"), fusion_method: str = "gated",
    ):
        super().__init__()
        if num_classes < 2 or feature_dim < 1:
            raise ValueError("num_classes must be at least two and feature_dim must be positive.")
        active_modalities = tuple(active_modalities)
        if not active_modalities or len(set(active_modalities)) != len(active_modalities):
            raise ValueError("active_modalities must be nonempty and contain no duplicates.")
        if not set(active_modalities).issubset({"whole", "eye", "eis"}):
            raise ValueError("Only whole, eye, and eis modalities are supported.")
        if fusion_method not in {"single", "visual_concat", "visual_gated", "tri_concat", "gated"}:
            raise ValueError(f"Unsupported fusion_method: {fusion_method!r}")
        if fusion_method == "single" and len(active_modalities) != 1:
            raise ValueError("single fusion requires exactly one active modality.")
        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.image_backbone = image_backbone
        self.active_modalities = active_modalities
        self.fusion_method = fusion_method
        self.use_visual_gate = bool(use_visual_gate)
        self.use_modality_gate = bool(use_modality_gate)
        self.use_auxiliary_heads = bool(use_auxiliary_heads)
        self.use_modality_dropout = bool(use_modality_dropout)
        self.modality_dropout_prob = {"whole_fish": 0.10, "eye": 0.10, "impedance": 0.10}
        if modality_dropout_prob is not None:
            self.modality_dropout_prob.update(modality_dropout_prob)
        for probability in self.modality_dropout_prob.values():
            if not 0 <= float(probability) <= 1:
                raise ValueError("Modality dropout probabilities must be between zero and one.")

        self.whole_encoder = ImageEncoder(feature_dim, image_backbone, pretrained)
        self.eye_encoder = ImageEncoder(feature_dim, image_backbone, pretrained)
        self.eis_encoder = EISEncoder(2, feature_dim, use_eis_attention)
        self.visual_gate = VisualReliabilityGate(feature_dim)
        self.modality_gate = ModalityReliabilityGate(feature_dim, num_classes)
        self.visual_concat_proj = nn.Sequential(nn.Linear(feature_dim * 2, feature_dim), nn.ReLU(inplace=True))
        self.tri_concat_proj = nn.Sequential(nn.Linear(feature_dim * 3, feature_dim), nn.ReLU(inplace=True))
        self.whole_head = nn.Linear(feature_dim, num_classes)
        self.eye_head = nn.Linear(feature_dim, num_classes)
        self.impedance_head = nn.Linear(feature_dim, num_classes)
        self.visual_head = nn.Linear(feature_dim, num_classes)
        self.final_head = nn.Linear(feature_dim, num_classes)

    def _drop_modality(self, feature, probability):
        if self.training and self.use_modality_dropout and probability > 0:
            keep = (torch.rand(feature.shape[0], 1, device=feature.device) > probability).to(feature.dtype)
            return feature * keep
        return feature

    def forward(self, whole: torch.Tensor, eye: torch.Tensor, eis: torch.Tensor) -> dict[str, Any]:
        if whole.shape[0] != eye.shape[0] or whole.shape[0] != eis.shape[0]:
            raise ValueError("All modalities must have the same batch size.")
        f_whole, whole_map = self.whole_encoder(whole)
        f_eye, eye_map = self.eye_encoder(eye)
        f_eis, eis_attention = self.eis_encoder(eis)
        features = {"whole": f_whole, "eye": f_eye, "eis": f_eis}
        for modality in features:
            if modality not in self.active_modalities:
                features[modality] = torch.zeros_like(features[modality])
        f_whole = self._drop_modality(features["whole"], self.modality_dropout_prob.get("whole_fish", 0.0))
        f_eye = self._drop_modality(features["eye"], self.modality_dropout_prob.get("eye", 0.0))
        f_eis = self._drop_modality(features["eis"], self.modality_dropout_prob.get("impedance", 0.0))
        features = {"whole": f_whole, "eye": f_eye, "eis": f_eis}
        logits_whole = self.whole_head(f_whole)
        logits_eye = self.eye_head(f_eye)
        logits_eis = self.impedance_head(f_eis)
        if self.fusion_method == "visual_concat" or not self.use_visual_gate:
            f_visual = self.visual_concat_proj(torch.cat([f_whole, f_eye], dim=1))
            # Fixed neutral values are returned for output consistency only;
            # they are not learned fusion weights.
            whole_weight = torch.full_like(f_whole[:, :1], 0.5)
            eye_weight = torch.full_like(f_eye[:, :1], 0.5)
        else:
            f_visual, whole_weight, eye_weight = self.visual_gate(f_whole, f_eye)
        logits_visual = self.visual_head(f_visual)
        h_visual = entropy_from_logits(logits_visual)
        h_eis = entropy_from_logits(logits_eis)

        if self.fusion_method == "single":
            # A true single-modality baseline; no unused fusion projection.
            f_final = features[self.active_modalities[0]]
            is_visual = self.active_modalities[0] != "eis"
            visual_weight = torch.full_like(f_visual[:, :1], float(is_visual))
            eis_weight = torch.full_like(f_eis[:, :1], float(not is_visual))
        elif self.fusion_method in {"visual_concat", "visual_gated"}:
            f_final = f_visual
            visual_weight = torch.ones_like(f_visual[:, :1])
            eis_weight = torch.zeros_like(f_eis[:, :1])
        elif self.fusion_method == "tri_concat" or not self.use_modality_gate:
            f_final = self.tri_concat_proj(torch.cat([f_whole, f_eye, f_eis], dim=1))
            visual_weight = torch.full_like(f_visual[:, :1], 0.5)
            eis_weight = torch.full_like(f_eis[:, :1], 0.5)
        else:
            f_final, visual_weight, eis_weight, h_visual, h_eis = self.modality_gate(
                f_visual, f_eis, logits_visual, logits_eis,
            )
        logits_final = self.final_head(f_final)
        return {
            "logits_final": logits_final, "logits_whole": logits_whole,
            "logits_eye": logits_eye, "logits_impedance": logits_eis, "logits_visual": logits_visual,
            "prob_final": torch.softmax(logits_final, dim=1),
            "whole_weight": whole_weight.squeeze(1), "eye_weight": eye_weight.squeeze(1),
            "visual_weight": visual_weight.squeeze(1), "eis_weight": eis_weight.squeeze(1),
            "visual_entropy": h_visual.squeeze(1), "eis_entropy": h_eis.squeeze(1),
            "eis_attention": eis_attention,
            "feature_whole": f_whole, "feature_eye": f_eye, "feature_eis": f_eis,
            "feature_visual": f_visual, "feature_final": f_final,
            "whole_feature_map": whole_map, "eye_feature_map": eye_map,
            "auxiliary_supervision": self.use_auxiliary_heads,
            "active_modalities": self.active_modalities,
        }
