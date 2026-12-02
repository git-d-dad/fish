"""Public compatibility imports for fixed partitions and training randomness.

Implementation is separated into data membership, seed control, and run plans.
"""
from .data.identifiers import _canonical_id, _canonical_split
from .data.partitions import FixedPartitions, load_fixed_partitions
from .training.seeds import DEFAULT_TRAINING_SEED, set_training_seed
from .training.run_plans import (
    MAIN_COMPARISON_SEEDS,
    DEFAULT_EXPERIMENT_SEEDS,
    MAIN_COMPARISON_MODELS,
    main_comparison_plan,
    experiment_initialization_plan,
)

__all__ = [
    "DEFAULT_TRAINING_SEED", "MAIN_COMPARISON_SEEDS", "DEFAULT_EXPERIMENT_SEEDS",
    "MAIN_COMPARISON_MODELS", "main_comparison_plan", "experiment_initialization_plan",
    "FixedPartitions", "load_fixed_partitions", "set_training_seed",
]
