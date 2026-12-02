"""Main-method source for the supplied GLI-RGFNet manuscript architecture.

The public entry point contains encoder/head specifications and the manuscript's
comparison and ablation definitions.

Input tensors:
    whole: RGB whole-fish image, [batch, 3, 224, 384]
    eye: RGB eye-region image, [batch, 3, 224, 224]
    eis: preprocessed R/X spectrum, [batch, 2, frequency_points]

The image encoders have independent parameters. Classifier heads are individual
Linear(256, 3) projections. A7 disables auxiliary supervision; internal posterior
projections used by the reliability gate remain available. Replacement operations
for A1-A8 are defined in gli_rgfnet.experiments in manuscript Table 2 order.
"""
from __future__ import annotations

from copy import deepcopy

from gli_rgfnet import (
    GLIRGFNet,
    build_model_from_config,
    compute_loss,
    get_experiment,
    get_experiments,
)
from gli_rgfnet.models import (
    EISEncoder,
    ImageEncoder,
    ModalityReliabilityGate,
    SimpleImageBackbone,
    VisualReliabilityGate,
)
from gli_rgfnet.parameter_count import count_parameters, parameter_statistics
from gli_rgfnet.early_stopping import EarlyStopping
from gli_rgfnet.preprocess_zscore import ZScoreNormalizer, fit_transform_splits
from gli_rgfnet.reproducibility import (
    DEFAULT_TRAINING_SEED,
    DEFAULT_EXPERIMENT_SEEDS,
    MAIN_COMPARISON_SEEDS,
    MAIN_COMPARISON_MODELS,
    main_comparison_plan,
    experiment_initialization_plan,
    load_fixed_partitions,
    set_training_seed,
)

# YOLO preprocessing is imported explicitly from gli_rgfnet.preprocess_yolo
# so optional image-detection dependencies are not required for model-only use.


from gli_rgfnet.configuration import ARTICLE_MODEL_CONFIG


def make_model(variant: str = "M8") -> GLIRGFNet:
    """Build the complete model or an explicitly defined manuscript variant."""
    return build_model_from_config(deepcopy(ARTICLE_MODEL_CONFIG), get_experiment(variant))


def classification_objective(outputs, targets, variant: str = "M8"):
    """Compute enabled classification losses for the selected architecture."""
    return compute_loss(outputs, targets, ARTICLE_MODEL_CONFIG, get_experiment(variant))


def make_model_for_fixed_partitions(
    partition_file, variant: str = "M8", *, training_seed: int = DEFAULT_TRAINING_SEED,
    deterministic: bool = True,
):
    """Read supplied memberships unchanged and independently initialize a model.

    The training seed does not recover a partitioning seed or randomly change
    the supplied assignments. The returned partition object carries the labels
    and memberships read from the external workbook.
    """
    partitions = load_fixed_partitions(partition_file)
    set_training_seed(training_seed, deterministic=deterministic)
    return make_model(variant), partitions


def iter_main_comparison_models(partition_file, *, deterministic: bool = True):
    """Yield paired initializations for external training, with frozen splits.

    Each model is initialized immediately before it is yielded. Consume each
    item in sequence when training so the corresponding global RNG state is
    used for that run. All returned entries share the same partition object.
    """
    partitions = load_fixed_partitions(partition_file)
    for entry in main_comparison_plan():
        set_training_seed(entry["training_seed"], deterministic=deterministic)
        yield {**entry, "model": make_model(entry["variant"]), "partitions": partitions}


def iter_experiment_models(
    partition_file, variants="all", *, seeds=DEFAULT_EXPERIMENT_SEEDS,
    deterministic: bool = True,
):
    """Yield independently initialized selected models with paired run seeds.

    Every model receives the same ordered seed list and immutable partition
    membership. No training or result filtering is performed here. Consume
    entries sequentially when training to use each initialization's RNG state.
    """
    plan = experiment_initialization_plan(variants, seeds=seeds)
    partitions = load_fixed_partitions(partition_file)
    for entry in plan:
        set_training_seed(entry["training_seed"], deterministic=deterministic)
        yield {**entry, "model": make_model(entry["variant"]), "partitions": partitions}


__all__ = [
    "ARTICLE_MODEL_CONFIG", "GLIRGFNet", "SimpleImageBackbone", "ImageEncoder",
    "EISEncoder", "VisualReliabilityGate", "ModalityReliabilityGate",
    "build_model_from_config", "get_experiment", "get_experiments",
    "make_model", "compute_loss", "classification_objective",
    "count_parameters", "parameter_statistics", "EarlyStopping",
    "ZScoreNormalizer", "fit_transform_splits", "load_fixed_partitions",
    "set_training_seed",
    "make_model_for_fixed_partitions",
    "DEFAULT_TRAINING_SEED", "MAIN_COMPARISON_SEEDS", "MAIN_COMPARISON_MODELS",
    "main_comparison_plan", "iter_main_comparison_models",
    "DEFAULT_EXPERIMENT_SEEDS", "experiment_initialization_plan", "iter_experiment_models",
]
