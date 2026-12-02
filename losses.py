"""Compatible public imports for the classification objective."""
from .training.objective import compute_loss, loss_from_outputs

__all__ = ["compute_loss", "loss_from_outputs"]
