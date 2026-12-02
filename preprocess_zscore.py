"""Compatibility exports for training-only channel-wise R/X normalization."""
from .preprocessing.zscore import ZScoreNormalizer, fit_transform_splits

__all__ = ["ZScoreNormalizer", "fit_transform_splits"]
