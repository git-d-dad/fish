"""Construct the configured model and explicitly selected variant."""
from __future__ import annotations

from .network import GLIRGFNet


def build_model_from_config(config: dict, experiment: dict | None = None) -> GLIRGFNet:
    experiment = experiment or {}
    model_config = config.get("model", {})
    backbone = model_config.get("image_backbone", "simple_cnn")
    if experiment.get("image_backbone", backbone) != backbone:
        raise ValueError("Select a common image_backbone in the global model config, not per experiment.")
    dropout = dict(model_config.get("modality_dropout_prob", {}))
    override = experiment.get("modality_dropout_prob")
    if isinstance(override, (int, float)):
        dropout = {key: float(override) for key in ("whole_fish", "eye", "impedance")}
    elif isinstance(override, dict):
        dropout.update(override)
    return GLIRGFNet(
        num_classes=int(config.get("num_classes", len(config.get("class_names", [])) or 3)),
        feature_dim=int(experiment.get("feature_dim", model_config.get("feature_dim", 256))),
        image_backbone=backbone,
        pretrained=bool(model_config.get("use_pretrained_image_backbone", False)),
        use_visual_gate=bool(experiment.get("use_visual_gate", model_config.get("visual_gate", True))),
        use_modality_gate=bool(experiment.get("use_modality_gate", model_config.get("modality_gate", True))),
        use_auxiliary_heads=bool(experiment.get("use_auxiliary_heads", model_config.get("auxiliary_heads", True))),
        use_modality_dropout=bool(experiment.get("use_modality_dropout", model_config.get("modality_dropout", True))),
        modality_dropout_prob=dropout,
        use_eis_attention=bool(experiment.get("use_eis_attention", True)),
        active_modalities=tuple(experiment.get("modalities", ("whole", "eye", "eis"))),
        fusion_method=experiment.get("fusion_method", "gated"),
    )
