"""Group-aware train/val/test splits, persisted alongside a run.

A photo of one meter photographed twice is a near-duplicate; letting one
copy sit in train and the other in val inflates validation without
improving the model.  ``group_split`` keeps every photo of one
``meter_id`` inside a single split.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from .records import MeterSample


def group_split(
    samples: Sequence[MeterSample],
    ratios: tuple[float, float, float] = (0.9, 0.05, 0.05),
    seed: int = 42,
    by_group: bool = True,
) -> dict[str, list[MeterSample]]:
    """Split into train/val/test, keeping each meter_id intact when asked."""
    rng = random.Random(seed)
    if by_group:
        groups: dict[str, list[MeterSample]] = defaultdict(list)
        for s in samples:
            groups[s.meter_id].append(s)
        units = list(groups.values())
    else:
        units = [[s] for s in samples]
    rng.shuffle(units)

    n = len(samples)
    n_train, n_val = int(n * ratios[0]), int(n * ratios[1])
    splits: dict[str, list[MeterSample]] = {"train": [], "val": [], "test": []}
    c_train = c_val = 0
    for u in units:
        if c_train < n_train:
            splits["train"].extend(u)
            c_train += len(u)
        elif c_val < n_val:
            splits["val"].extend(u)
            c_val += len(u)
        else:
            splits["test"].extend(u)
    return splits


def save_splits(splits: dict[str, list[MeterSample]], split_dir: str | Path) -> None:
    """Write each split's filenames to ``<split_dir>/<name>.txt``."""
    dest = Path(split_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        (dest / f"{name}.txt").write_text(
            "\n".join(s.fname for s in items), encoding="utf-8"
        )


def load_splits(
    samples: Sequence[MeterSample], split_dir: str | Path
) -> dict[str, list[MeterSample]] | None:
    """Reload a persisted split; returns ``None`` if any file is missing."""
    by_name = {s.fname: s for s in samples}
    out: dict[str, list[MeterSample]] = {}
    for name in ("train", "val", "test"):
        path = Path(split_dir) / f"{name}.txt"
        if not path.exists():
            return None
        names = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        out[name] = [by_name[n] for n in names if n in by_name]
    return out
