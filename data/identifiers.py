"""Canonical names and identifiers for explicitly supplied partitions."""
from __future__ import annotations

import math
from numbers import Integral, Real

def _canonical_split(value) -> str:
    key = str(value).strip().casefold()
    aliases = {
        "train": "train", "training": "train",
        "val": "val", "validation": "val", "valid": "val",
        "test": "test", "testing": "test",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported partition name: {value!r}")
    return aliases[key]


def _canonical_id(value) -> str:
    if value is None or isinstance(value, bool):
        raise ValueError("Fish ID must be a nonempty identifier.")
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Real):
        if not math.isfinite(float(value)) or not float(value).is_integer():
            raise ValueError("Numeric Fish ID must be a finite integer.")
        return str(int(value))
    result = str(value).strip()
    if not result:
        raise ValueError("Fish ID must be a nonempty identifier.")
    return result
