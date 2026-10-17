"""Eqs. (5)-(8): global/local visual gate and visual/EIS gate."""
import math
import torch
from torch import nn


def normalized_entropy(logits):
    q = logits.softmax(dim=1).clamp_min(1e-8)
    return -(q * q.log()).sum(dim=1, keepdim=True) / math.log(q.size(1))


def gate_mlp(in_dim, dim=256):
    return nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, 2))


class VisualGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = gate_mlp(1024)

    def forward(self, whole, eye):
        inputs = torch.cat((whole, eye, (whole - eye).abs(), whole * eye), dim=1)
        weights = self.net(inputs).softmax(dim=1)
        fused = weights[:, :1] * whole + weights[:, 1:] * eye
        return fused, weights


class ModalityGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = gate_mlp(520)

    def forward(self, visual, eis, visual_logits, eis_logits):
        pv, pz = visual_logits.softmax(dim=1), eis_logits.softmax(dim=1)
        hv, hz = normalized_entropy(visual_logits), normalized_entropy(eis_logits)
        inputs = torch.cat((visual, eis, pv, pz, hv, hz), dim=1)
        weights = self.net(inputs).softmax(dim=1)  # Retain probability/entropy gradients.
        fused = weights[:, :1] * visual + weights[:, 1:] * eis
        return fused, weights
