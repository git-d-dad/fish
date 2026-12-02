"""Common paired training-seed plans for comparison and ablation variants."""
from __future__ import annotations

from numbers import Integral

MAIN_COMPARISON_SEEDS = (42, 2024, 3407, 8719, 19037)
DEFAULT_EXPERIMENT_SEEDS = MAIN_COMPARISON_SEEDS

# Variant identifiers follow the manuscript's comparison/ablation order.
MAIN_COMPARISON_MODELS = (
    ("complete_model", "M8"),
    ("direct_visual_eis_concatenation", "M6"),
    ("reduced_eye_eis_model", "A8"),
)

def main_comparison_plan() -> tuple[dict, ...]:
    """Return paired model/seed settings matching the comparison figure.

    Each entry specifies the model name, variant identifier, and training seed.
    Explicit spreadsheet memberships remain independent of these seeds.
    """
    return tuple(
        {"model_name": name, "variant": variant, "training_seed": seed}
        for seed in MAIN_COMPARISON_SEEDS
        for name, variant in MAIN_COMPARISON_MODELS
    )


def experiment_initialization_plan(variants="all", *, seeds=DEFAULT_EXPERIMENT_SEEDS) -> tuple[dict, ...]:
    """Pair each selected model/ablation with the same ordered seed list.

    Seeds and variant selections are validated before constructing the plan.
    All variants continue to use the externally supplied fixed partitions.
    """
    from ..experiments import get_experiments

    seeds = tuple(seeds)
    if not seeds:
        raise ValueError("At least one training seed must be supplied.")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= int(seed) < 2**32:
            raise ValueError("Training seeds must be integers in the supported unsigned range.")
    seeds = tuple(int(seed) for seed in seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Training seeds must not be duplicated.")
    selected = get_experiments(variants)
    return tuple(
        {"model_name": spec["model_name"], "variant": spec["experiment_id"], "training_seed": seed}
        for seed in seeds
        for spec in selected
    )
