"""Validated experiment selection and defensive copies of definitions."""
from __future__ import annotations

from copy import deepcopy
from collections.abc import Iterable

from .comparisons import COMPARISON_SPECS
from .ablations import ABLATION_SPECS

_SPECS = COMPARISON_SPECS + ABLATION_SPECS


def get_experiment(experiment_id: str) -> dict:
    for spec in _SPECS:
        if spec["experiment_id"] == experiment_id:
            result = deepcopy(spec)
            result["input_modalities"] = "+".join(result["modalities"])
            return result
    raise ValueError(f"Unknown experiment {experiment_id!r}; choose a registered M or A identifier.")


def select_experiments(ids: str | Iterable[str] = "all") -> list[dict]:
    if isinstance(ids, str):
        if ids.lower() == "all":
            names = [spec["experiment_id"] for spec in _SPECS]
        elif ids.lower() == "core":
            names = ["M4", "M5", "M6", "M8"]
        else:
            names = [item.strip() for item in ids.split(",") if item.strip()]
    else:
        names = list(ids)
    if not names:
        raise ValueError("Select at least one experiment.")
    if len(set(names)) != len(names):
        raise ValueError("Experiment identifiers must not be duplicated.")
    return [get_experiment(name) for name in names]


def get_experiments(selection: str | Iterable[str] = "all") -> list[dict]:
    return select_experiments(selection)


def base_experiments() -> list[dict]:
    return select_experiments([spec["experiment_id"] for spec in _SPECS if spec["experiment_id"].startswith("M")])


def ablation_experiments() -> list[dict]:
    return select_experiments([spec["experiment_id"] for spec in _SPECS if spec["experiment_id"].startswith("A")])
