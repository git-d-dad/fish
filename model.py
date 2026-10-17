"""Main-model flow; encoder bodies, data loading and training loops are external."""
import torch
from torch import nn
from .encoders import image_feature
from .attention import FrequencyAttention
from .gates import VisualGate, ModalityGate


class GLIRGFNetCore(nn.Module):
    def __init__(self, whole_encoder, eye_encoder, eis_conv):
        super().__init__()
        self.whole_encoder, self.eye_encoder = whole_encoder, eye_encoder
        self.eis_conv = eis_conv
        self.frequency_attention = FrequencyAttention()
        self.visual_gate, self.modality_gate = VisualGate(), ModalityGate()
        self.aux_heads = nn.ModuleList([nn.Linear(256, 3) for _ in range(4)])
        self.classifier = nn.Linear(256, 3)
        self.drop_prob = (0.1, 0.1, 0.1)  # Three branches, as specified in Table S3.

    def _drop(self, feature, probability):
        if self.training and probability > 0:
            # Independent sample/modality masks; no inverse-probability scaling.
            keep = torch.rand(feature.size(0), 1, device=feature.device) > probability
            feature = feature * keep.float()
        return feature

    def forward(self, whole, eye, eis):
        fw = image_feature(self.whole_encoder, whole)
        fe = image_feature(self.eye_encoder, eye)
        fz, attention = self.frequency_attention(self.eis_conv(eis))
        fw, fe, fz = [self._drop(f, p) for f, p in zip((fw, fe, fz), self.drop_prob)]
        lw, le, lz = [head(f) for head, f in zip(self.aux_heads[:3], (fw, fe, fz))]
        fv, a = self.visual_gate(fw, fe)
        lv = self.aux_heads[3](fv)
        fused, b = self.modality_gate(fv, fz, lv, lz)
        logits = self.classifier(fused)
        return {"logits_final": logits, "logits_aux": (lw, le, lz, lv),
                "prob_final": logits.softmax(dim=1), "visual_weights": a,
                "modality_weights": b, "frequency_attention": attention}
