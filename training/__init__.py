"""Classification supervision and validation-metric training controls."""
from .objective import compute_loss, loss_from_outputs
from .stopping import EarlyStopping

__all__ = ["compute_loss", "loss_from_outputs", "EarlyStopping"]
