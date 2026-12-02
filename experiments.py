"""Compatible public imports for the experiment registry."""
from .experiment_specs.registry import (
    _SPECS, get_experiment, select_experiments, get_experiments, base_experiments, ablation_experiments,
)

__all__ = ["get_experiment", "select_experiments", "get_experiments", "base_experiments", "ablation_experiments"]
