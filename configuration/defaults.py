"""Shared encoder, gate, dropout and loss-weight defaults."""

ARTICLE_MODEL_CONFIG = {
    "num_classes": 3,
    "model": {
        "feature_dim": 256,
        "image_backbone": "simple_cnn",
        "use_pretrained_image_backbone": False,
        "visual_gate": True,
        "modality_gate": True,
        "auxiliary_heads": True,
        "modality_dropout": True,
        "modality_dropout_prob": {
            "whole_fish": 0.10,
            "eye": 0.10,
            "impedance": 0.10,
        },
    },
    "loss_weights": {
        "final_loss": 1.0,
        "whole_loss": 0.2,
        "eye_loss": 0.2,
        "impedance_loss": 0.2,
        "visual_loss": 0.2,
    },
}
