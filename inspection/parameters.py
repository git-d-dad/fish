"""Registered parameter and buffer statistics, including feature-masked blocks.

Counts are not FLOP estimates and do not imply deletion of masked encoders.
"""
from __future__ import annotations

from collections import OrderedDict
from torch import nn

def parameter_statistics(model: nn.Module) -> dict:
    """Return deduplicated total/trainable/frozen counts and module subtotals."""
    seen = set()
    groups = OrderedDict()
    total = trainable = 0
    for name, parameter in model.named_parameters():
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        number = parameter.numel()
        group = name.split(".", 1)[0]
        entry = groups.setdefault(group, {"total": 0, "trainable": 0})
        entry["total"] += number
        total += number
        if parameter.requires_grad:
            entry["trainable"] += number
            trainable += number
    buffer_seen = set()
    buffers = 0
    for buffer in model.buffers():
        if id(buffer) not in buffer_seen:
            buffers += buffer.numel()
            buffer_seen.add(id(buffer))
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": total - trainable,
        "buffer_elements": buffers,
        "parameters_millions": total / 1_000_000,
        "by_module": dict(groups),
        "counting_basis": "registered parameters; masked blocks remain registered",
    }


def count_parameters(model: nn.Module, *, trainable_only: bool = False) -> int:
    stats = parameter_statistics(model)
    return stats["trainable_parameters" if trainable_only else "total_parameters"]
