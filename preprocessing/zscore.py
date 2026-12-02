"""Training-only, channel-wise Z-score normalization of R/X spectra.

For an input shaped ``[record, channel, frequency]``, one mean and one population
standard deviation are estimated per channel by pooling the training-record and
frequency axes. Validation/test spectra reuse those fixed statistics. The caller
must fit on original training-fish spectra rather than counting visual
augmentations as additional independent impedance observations.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


class ZScoreNormalizer:
    """Channel-wise R/X normalization using only the supplied training spectra.

    ``fit`` requires ``[record, 2, frequency]``. ``transform`` and
    ``inverse_transform`` also accept an individual ``[2, frequency]`` spectrum.
    Statistics use float64 and population SD (``ddof=0``); transformed arrays use
    ``output_dtype``. A channel whose SD is at most ``eps`` uses a unit scale,
    avoiding division by zero while centering a constant training channel.

    Fitted statistics have shape ``[1, 2, 1]``. The fitted frequency length is
    checked on later inputs; no evaluation data are used to update statistics.
    """

    def __init__(self, *, eps: float = 1e-8, output_dtype: Any = np.float32):
        self.eps = float(eps)
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and strictly positive.")
        self.output_dtype = np.dtype(output_dtype)
        if self.output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("output_dtype must be float32 or float64.")
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.frequency_points_: int | None = None

    @property
    def is_fitted(self) -> bool:
        return all(value is not None for value in (
            self.mean_, self.std_, self.scale_, self.frequency_points_,
        ))

    @staticmethod
    def _array(data: Any, *, allow_single: bool) -> tuple[np.ndarray, bool]:
        try:
            raw = np.asarray(data)
            if np.iscomplexobj(raw):
                raise ValueError("Provide real R/X channels rather than a complex array.")
            array = np.asarray(data, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Spectra must be a rectangular real numeric array.") from exc
        single = array.ndim == 2
        if single and allow_single:
            array = array[None, ...]
        if array.ndim != 3 or array.shape[1] != 2:
            raise ValueError("Expected spectra shaped [record, 2, frequency].")
        if array.shape[0] == 0 or array.shape[2] == 0:
            raise ValueError("Spectra must contain records and frequency positions.")
        if not np.isfinite(array).all():
            raise ValueError("Spectra must contain only finite values.")
        return array, single

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("Call fit with training spectra before transforming data.")

    def _evaluation_array(self, data: Any) -> tuple[np.ndarray, bool]:
        self._check_fitted()
        array, single = self._array(data, allow_single=True)
        if array.shape[2] != self.frequency_points_:
            raise ValueError("Frequency length differs from the fitted training spectra.")
        return array, single

    def _output(self, array: np.ndarray, *, single: bool) -> np.ndarray:
        try:
            with np.errstate(over="raise", invalid="raise"):
                result = array.astype(self.output_dtype, copy=False)
        except FloatingPointError as exc:
            raise ValueError("Values exceed output_dtype range; use float64 or rescale units.") from exc
        if not np.isfinite(result).all():
            raise ValueError("Normalization produced nonfinite values.")
        return result[0] if single else result

    def fit(self, training_spectra: Any) -> "ZScoreNormalizer":
        """Estimate fixed channel statistics from training data only."""
        array, _ = self._array(training_spectra, allow_single=False)
        try:
            with np.errstate(over="raise", invalid="raise"):
                mean = array.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
                std = array.std(axis=(0, 2), keepdims=True, dtype=np.float64, ddof=0)
        except FloatingPointError as exc:
            raise ValueError("Training-statistic calculation overflowed; rescale input units.") from exc
        if not np.isfinite(mean).all() or not np.isfinite(std).all():
            raise ValueError("Training statistics must be finite.")
        self.mean_ = mean
        self.std_ = std
        self.scale_ = np.where(std <= self.eps, 1.0, std)
        self.frequency_points_ = int(array.shape[2])
        return self

    def transform(self, spectra: Any) -> np.ndarray:
        """Apply training channel statistics without refitting them."""
        array, single = self._evaluation_array(spectra)
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                normalized = (array - self.mean_) / self.scale_
        except FloatingPointError as exc:
            raise ValueError("Normalization overflowed; rescale input units.") from exc
        return self._output(normalized, single=single)

    def inverse_transform(self, normalized_spectra: Any) -> np.ndarray:
        """Return values in the original R/X units using the fitted statistics."""
        array, single = self._evaluation_array(normalized_spectra)
        try:
            with np.errstate(over="raise", invalid="raise"):
                restored = array * self.scale_ + self.mean_
        except FloatingPointError as exc:
            raise ValueError("Inverse normalization overflowed; use appropriately scaled inputs.") from exc
        return self._output(restored, single=single)

    def fit_transform(self, training_spectra: Any) -> np.ndarray:
        """Fit on training spectra and return their normalized representation."""
        return self.fit(training_spectra).transform(training_spectra)

    def fit_transform_splits(
        self, training_spectra: Any, validation_spectra: Any = None, test_spectra: Any = None,
    ) -> dict[str, np.ndarray]:
        """Fit once on training data, then apply the same transform to each split."""
        transformed = {"train": self.fit_transform(training_spectra)}
        if validation_spectra is not None:
            transformed["val"] = self.transform(validation_spectra)
        if test_spectra is not None:
            transformed["test"] = self.transform(test_spectra)
        return transformed

    def save(self, path: str | Path) -> Path:
        """Save numeric statistics and spectral structure, without data records."""
        self._check_fitted()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            np.savez_compressed(
                handle,
                format_version=np.asarray(1, dtype=np.int64),
                mean=self.mean_, std=self.std_, scale=self.scale_,
                frequency_points=np.asarray(self.frequency_points_, dtype=np.int64),
                eps=np.asarray(self.eps, dtype=np.float64),
                output_dtype=np.asarray(self.output_dtype.name),
            )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ZScoreNormalizer":
        """Load and validate a non-pickled statistics archive."""
        fields = {"format_version", "mean", "std", "scale", "frequency_points", "eps", "output_dtype"}
        with np.load(Path(path), allow_pickle=False) as archive:
            if set(archive.files) != fields:
                raise ValueError("Unrecognized normalization-statistics archive fields.")
            version = archive["format_version"]
            points = archive["frequency_points"]
            if version.shape != () or version.dtype.kind not in "iu" or int(version) != 1:
                raise ValueError("Unsupported normalization-statistics format version.")
            if points.shape != () or points.dtype.kind not in "iu" or int(points) < 1:
                raise ValueError("Saved frequency_points must be a positive integer.")
            eps = archive["eps"]
            dtype = archive["output_dtype"]
            if eps.shape != () or dtype.shape != ():
                raise ValueError("Saved epsilon and dtype must be scalars.")
            normalizer = cls(eps=float(eps), output_dtype=str(dtype.item()))
            stats = [np.array(archive[key], dtype=np.float64, copy=True) for key in ("mean", "std", "scale")]
        if any(value.shape != (1, 2, 1) or not np.isfinite(value).all() for value in stats):
            raise ValueError("Saved statistics must be finite channel arrays shaped [1, 2, 1].")
        mean, std, scale = stats
        if (std < 0).any() or (scale <= 0).any():
            raise ValueError("Saved standard deviations and scales are invalid.")
        if not np.array_equal(scale, np.where(std <= normalizer.eps, 1.0, std)):
            raise ValueError("Saved scales do not match the channel standard deviations.")
        normalizer.mean_, normalizer.std_, normalizer.scale_ = mean, std, scale
        normalizer.frequency_points_ = int(points)
        return normalizer


def fit_transform_splits(
    training_spectra: Any, validation_spectra: Any = None, test_spectra: Any = None,
    *, eps: float = 1e-8, output_dtype: Any = np.float32,
) -> tuple[ZScoreNormalizer, dict[str, np.ndarray]]:
    """Return a training-fitted normalizer and consistently transformed splits."""
    normalizer = ZScoreNormalizer(eps=eps, output_dtype=output_dtype)
    arrays = normalizer.fit_transform_splits(training_spectra, validation_spectra, test_spectra)
    return normalizer, arrays


__all__ = ["ZScoreNormalizer", "fit_transform_splits"]
