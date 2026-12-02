"""Public model imports; implementations are organized in architecture modules.

Existing imports from gli_rgfnet.models remain available. The registered
encoder, gate, projection, and classification-head names remain unchanged.
"""
from __future__ import annotations

from .architecture import (
    entropy_from_logits,
    SimpleImageBackbone,
    ImageEncoder,
    EISEncoder,
    VisualReliabilityGate,
    ModalityReliabilityGate,
    GLIRGFNet,
    build_model_from_config,
)

__all__ = [
    "entropy_from_logits", "SimpleImageBackbone", "ImageEncoder", "EISEncoder",
    "VisualReliabilityGate", "ModalityReliabilityGate", "GLIRGFNet", "build_model_from_config",
]
