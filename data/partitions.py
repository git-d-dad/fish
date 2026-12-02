"""Read fixed membership and reference classes from a caller-supplied workbook."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .identifiers import _canonical_id, _canonical_split

@dataclass(frozen=True)
class FixedPartitions:
    by_split: Mapping[str, tuple[str, ...]]
    class_by_id: Mapping[str, str]
    file_sha256: str

    def ids_for(self, split: str) -> tuple[str, ...]:
        return self.by_split[_canonical_split(split)]


def load_fixed_partitions(path: str | Path, *, sheet_name: str | None = None) -> FixedPartitions:
    """Read Fish ID/Class/Dataset columns without generating a random split.

    The caller supplies the spreadsheet. No workbook contents, fish identifiers,
    or class-count constants are embedded in this module.
    """
    try:
        import openpyxl
    except ImportError as exc:
        raise ImportError("Reading fixed Excel partitions requires openpyxl.") from exc
    path = Path(path)
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    groups = {"train": [], "val": [], "test": []}
    references = {}
    try:
        sheet = workbook[sheet_name] if sheet_name else workbook[workbook.sheetnames[0]]
        iterator = sheet.iter_rows(values_only=True)
        header = next(iterator, None)
        if header is None:
            raise ValueError("The partition sheet has no header.")
        names = [str(v).strip() if v is not None else "" for v in header]
        required = ["Fish ID", "Class", "Dataset"]
        if any(names.count(key) != 1 for key in required):
            raise ValueError("The sheet must contain unique Fish ID, Class, and Dataset columns.")
        positions = {key: names.index(key) for key in required}
        for row in iterator:
            if all(v is None for v in row):
                continue
            fish_id = _canonical_id(row[positions["Fish ID"]])
            if fish_id in references:
                raise ValueError(f"Duplicate Fish ID in partition sheet: {fish_id!r}")
            label = row[positions["Class"]]
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"Missing reference class for Fish ID {fish_id!r}")
            split = _canonical_split(row[positions["Dataset"]])
            references[fish_id] = label.strip()
            groups[split].append(fish_id)
        if not all(groups.values()):
            raise ValueError("Training, validation, and test memberships must all be explicitly supplied.")
    finally:
        workbook.close()
    return FixedPartitions(
        MappingProxyType({key: tuple(values) for key, values in groups.items()}),
        MappingProxyType(references),
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )
