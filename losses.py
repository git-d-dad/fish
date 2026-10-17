"""Eq. (9): final CE plus four auxiliary CEs, each weighted by 0.2."""
from torch.nn import functional as F


def classification_loss(output, target):
    final = F.cross_entropy(output["logits_final"], target)
    auxiliary = sum(F.cross_entropy(x, target) for x in output["logits_aux"])
    return final + 0.2 * auxiliary
