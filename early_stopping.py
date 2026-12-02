"""Compatible public imports for validation-based early stopping."""
from .training.stopping import EarlyStopping, _integer, _finite_scalar, _cpu_copy, _save_weights

__all__ = ["EarlyStopping"]
