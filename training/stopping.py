"""Validation-metric early stopping with explicit best-weight restoration."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral
import os
from pathlib import Path
import tempfile
from typing import Any

import torch
from torch import nn


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    return int(value)


def _finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar.")
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} must contain exactly one scalar value.")
        value = value.detach().cpu().item()
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric scalar.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; invalid metrics do not update the controller.")
    return value


def _cpu_copy(value: Any) -> Any:
    """Clone tensors and nested state without retaining live model references."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, OrderedDict):
        result = OrderedDict((key, _cpu_copy(item)) for key, item in value.items())
        if hasattr(value, "_metadata"):
            result._metadata = deepcopy(value._metadata)
        return result
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return deepcopy(value)


def _save_weights(state: Mapping[str, Any], destination: Path) -> None:
    """Atomically write weights only when a checkpoint path was requested."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(state, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


class EarlyStopping:
    """Monitor one validation metric after each completed epoch.

    The default monitors validation macro-F1 in ``max`` mode, with patience 20.
    Only an improvement strictly larger than ``min_delta`` replaces the best
    score and weights. Equal scores therefore retain the earlier checkpoint.
    Stopping is requested after ``patience`` consecutive non-improving calls.

    ``step`` returns whether to stop. Pass the model on improving calls to keep
    an independent CPU copy of its state. ``restore_best_weights`` explicitly
    restores that copy; the controller never reads checkpoints automatically.
    A checkpoint file is written only if ``checkpoint_path`` was supplied.

    Epochs are one-based and strictly increasing when supplied explicitly.
    Non-finite metrics raise before updating state. Once stopped, further calls
    return True without changing state until ``reset`` or ``load_state_dict``.
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 0.0,
        mode: str = "max",
        checkpoint_path: str | Path | None = None,
    ) -> None:
        self.patience = _integer(patience, "patience", 1)
        self.min_delta = _finite_scalar(min_delta, "min_delta")
        if self.min_delta < 0:
            raise ValueError("min_delta must be nonnegative.")
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'.")
        self.mode = mode
        self.checkpoint_path = Path(checkpoint_path).expanduser() if checkpoint_path is not None else None
        self.reset()

    def reset(self) -> None:
        """Reset tracking while retaining the chosen monitoring configuration."""
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.last_epoch = 0
        self.num_bad_epochs = 0
        self.should_stop = False
        self._best_model_state: Mapping[str, Any] | None = None

    @property
    def has_best_weights(self) -> bool:
        return self._best_model_state is not None

    def step(self, metric: float, model: nn.Module | None = None, epoch: int | None = None) -> bool:
        """Update from a validation metric and return ``should_stop``.

        Model snapshots are taken only for the best metric, not for the final
        epoch. If an improved score is recorded without a model, any older
        snapshot is cleared so it cannot be mistaken for the new best state.
        """
        if self.should_stop:
            return True
        score = _finite_scalar(metric, "metric")
        current_epoch = self.last_epoch + 1 if epoch is None else _integer(epoch, "epoch", 1)
        if current_epoch <= self.last_epoch:
            raise ValueError("epoch must be strictly greater than the last recorded epoch.")
        if model is not None and not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module or None.")

        improved = self.best_score is None
        if self.best_score is not None:
            difference = score - self.best_score if self.mode == "max" else self.best_score - score
            improved = difference > self.min_delta

        if improved:
            if self.checkpoint_path is not None and model is None:
                raise ValueError("An improving step requires a model when checkpoint_path is configured.")
            snapshot = _cpu_copy(model.state_dict()) if model is not None else None
            if self.checkpoint_path is not None:
                _save_weights(snapshot, self.checkpoint_path)
            self.best_score = score
            self.best_epoch = current_epoch
            self.num_bad_epochs = 0
            self._best_model_state = snapshot
        else:
            self.num_bad_epochs += 1
            self.should_stop = self.num_bad_epochs >= self.patience
        self.last_epoch = current_epoch
        return self.should_stop

    def restore_best_weights(self, model: nn.Module, strict: bool = True):
        """Restore the in-memory best weights without loading a disk file."""
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module.")
        if self._best_model_state is None:
            raise RuntimeError("No best weights are available; supply a model on the improving step.")
        return model.load_state_dict(self._best_model_state, strict=strict)

    def state_dict(self) -> dict[str, Any]:
        """Return an independent, resumable state without filesystem paths."""
        return {
            "version": 1,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "mode": self.mode,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "last_epoch": self.last_epoch,
            "num_bad_epochs": self.num_bad_epochs,
            "should_stop": self.should_stop,
            "best_model_state": _cpu_copy(self._best_model_state),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Validate and restore state; retain this instance's checkpoint path.

        No checkpoint is read, written, or restored into a model by this method.
        Call ``restore_best_weights`` explicitly after loading when required.
        """
        if not isinstance(state, Mapping):
            raise TypeError("state must be a mapping returned by state_dict().")
        required = {
            "version", "patience", "min_delta", "mode", "best_score", "best_epoch",
            "last_epoch", "num_bad_epochs", "should_stop", "best_model_state",
        }
        missing = required.difference(state)
        if missing:
            raise ValueError(f"Missing early-stopping state fields: {sorted(missing)}")
        if _integer(state["version"], "version", 1) != 1:
            raise ValueError("Unsupported early-stopping state version.")
        patience = _integer(state["patience"], "patience", 1)
        min_delta = _finite_scalar(state["min_delta"], "min_delta")
        if min_delta < 0 or state["mode"] not in {"min", "max"}:
            raise ValueError("Invalid monitoring configuration in state.")
        last_epoch = _integer(state["last_epoch"], "last_epoch", 0)
        bad = _integer(state["num_bad_epochs"], "num_bad_epochs", 0)
        if not isinstance(state["should_stop"], bool):
            raise ValueError("should_stop must be Boolean.")
        stopped = state["should_stop"]
        best_score = state["best_score"]
        best_epoch = state["best_epoch"]
        model_state = state["best_model_state"]
        if best_score is None:
            if best_epoch is not None or last_epoch != 0 or bad != 0 or stopped or model_state is not None:
                raise ValueError("Uninitialized early-stopping state is inconsistent.")
        else:
            best_score = _finite_scalar(best_score, "best_score")
            best_epoch = _integer(best_epoch, "best_epoch", 1)
            if best_epoch > last_epoch or bad > last_epoch - best_epoch or stopped != (bad >= patience):
                raise ValueError("Early-stopping epoch/counter state is inconsistent.")
        if model_state is not None and not isinstance(model_state, Mapping):
            raise ValueError("best_model_state must be a state mapping or None.")
        copied_state = _cpu_copy(model_state)

        self.patience, self.min_delta, self.mode = patience, min_delta, state["mode"]
        self.best_score, self.best_epoch, self.last_epoch = best_score, best_epoch, last_epoch
        self.num_bad_epochs, self.should_stop = bad, stopped
        self._best_model_state = copied_state
