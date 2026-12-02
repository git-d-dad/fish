"""Set initialization and sampling seeds independently of dataset membership."""
from __future__ import annotations

import os
import random
from numbers import Integral

DEFAULT_TRAINING_SEED = 42

def set_training_seed(seed: int = DEFAULT_TRAINING_SEED, *, deterministic: bool = True) -> None:
    """Control initialization and sampling randomness; never modify partitions.

    Reproducibility still depends on software, hardware and deterministic
    implementations. NumPy Generator instances created elsewhere need their own
    explicit seed; this function controls NumPy's legacy global generator.
    """
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= int(seed) < 2**32:
        raise ValueError("seed must be an integer in the supported unsigned range.")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be bool.")
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
