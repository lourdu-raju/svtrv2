"""Sanity checks: dataset, canvas, checkpoint.

A quick runnable ``svtrv2 doctor DATA`` that catches the usual input-
contract failures *before* a long training run finds them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import DEFAULT_MSR_BINS, select_msr_bin
from ..data import measure_bins, meter_id_of, parse_manifest
from ..decoding.codec import CTCCodec


def inspect_dataset(data_dir: str | Path) -> dict[str, Any]:
    """Report sample count, label-length distribution, aspect-ratio percentiles,
    and how many samples per meter_id (tiny groups usually mean the id regex
    failed to recover grouping on this corpus)."""
    codec = CTCCodec()
    samples = parse_manifest(data_dir, codec_valid=codec.is_valid_label, verbose=False)
    if not samples:
        return {"n": 0, "error": "no usable samples"}

    groups: dict[str, int] = {}
    for s in samples:
        groups[s.meter_id] = groups.get(s.meter_id, 0) + 1
    group_counts = sorted(groups.values())
    singletons = sum(1 for n in group_counts if n == 1)
    stats = measure_bins(data_dir, codec_valid=codec.is_valid_label)

    traffic = {b["name"]: 0 for b in DEFAULT_MSR_BINS}
    for s, ar_samples in (("ar", stats.get("percentiles", {}).get(50, 0.0)),):
        pass  # kept only for the stats reference

    return {
        "n": int(stats["n"]),
        "percentiles": stats["percentiles"],
        "label_len": stats["label_len"],
        "groups": {
            "unique_meters": len(groups),
            "singletons": singletons,
            "largest": max(group_counts) if group_counts else 0,
        },
        "suggested_edges": stats["suggested_edges"],
    }


def inspect_checkpoint(path: str | Path) -> dict[str, Any]:
    """One-line summary of a checkpoint on disk."""
    from .checkpoints import summarize_checkpoint

    return summarize_checkpoint(path)
