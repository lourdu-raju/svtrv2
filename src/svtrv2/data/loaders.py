"""Build train/val/test loaders for one corpus."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from ..decoding.codec import CTCCodec
from .batching import MSRBatchSampler, collate_fn
from .dataset import MeterDataset
from .manifest import parse_manifest
from .records import MeterSample
from .splits import group_split, load_splits


def build_loaders(
    data_dir: str,
    cfg: dict[str, Any],
    codec: CTCCodec | None = None,
    split_dir: str | None = None,
) -> tuple[DataLoader, DataLoader | None, DataLoader | None, dict[str, Any]]:
    """Build train/val/test loaders, reusing persisted splits when present."""
    from ..imaging.transforms import build_msr_transforms

    codec = codec or CTCCodec()
    samples = parse_manifest(data_dir, codec_valid=codec.is_valid_label)
    if not samples:
        raise FileNotFoundError(
            f"No usable samples in {data_dir} (need images/ + labels.txt with existing images)."
        )

    splits = _load_or_make_splits(samples, cfg, split_dir)

    # Sweep support: a short run on a deterministic slice of the corpus.
    # The slice is drawn *after* splitting, by meter rather than by image,
    # so a subsampled trial remains comparable to a full one.
    for split, key in (("train", "max_train_samples"), ("val", "max_val_samples")):
        cap = cfg.get(key)
        if not cap or len(splits[split]) <= cap:
            continue
        by_meter: dict[str, list[MeterSample]] = defaultdict(list)
        for s in splits[split]:
            by_meter[s.meter_id].append(s)
        units = list(by_meter.values())
        random.Random(cfg.get("seed", 42)).shuffle(units)
        picked: list[MeterSample] = []
        for u in units:
            if len(picked) >= cap:
                break
            picked.extend(u)
        splits[split] = picked

    images_dir = Path(data_dir) / "images"
    bins = cfg["msr_bins"]
    pad_mode = cfg.get("pad_mode", "edge")

    # Crop jitter is training-only: it models detector variance, and
    # applying it at eval would score the model against framings
    # production never produces.
    train_tf = build_msr_transforms(
        bins,
        training=True,
        aug_level=cfg.get("aug_level", "digital"),
        pad_mode=pad_mode,
        crop_jitter=float(cfg.get("crop_jitter", 0.0)),
    )
    eval_tf = build_msr_transforms(bins, training=False, aug_level="none", pad_mode=pad_mode)

    workers = min(int(cfg.get("workers", 8)), os.cpu_count() or 1)
    kw: dict[str, Any] = dict(
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=bool(cfg.get("pin_memory", True)) and torch.cuda.is_available(),
    )
    if workers > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = int(cfg.get("prefetch_factor", 2))

    train_ds = MeterDataset(images_dir, splits["train"], train_tf, bins, codec)
    train_sampler = MSRBatchSampler(
        train_ds,
        int(cfg["batch"]),
        shuffle=True,
        drop_last=True,
        seed=int(cfg.get("seed", 42)),
    )
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **kw)

    def eval_loader(split: str) -> DataLoader | None:
        if not splits[split]:
            return None
        ds = MeterDataset(images_dir, splits[split], eval_tf, bins, codec)
        sampler = MSRBatchSampler(ds, int(cfg["batch"]), shuffle=False, drop_last=False)
        return DataLoader(ds, batch_sampler=sampler, **kw)

    meta = dict(counts={k: len(v) for k, v in splits.items()}, splits=splits)
    return train_loader, eval_loader("val"), eval_loader("test"), meta


def _load_or_make_splits(
    samples, cfg: dict[str, Any], split_dir: str | None
) -> dict[str, list[MeterSample]]:
    if split_dir and Path(split_dir).is_dir():
        loaded = load_splits(samples, split_dir)
        if loaded is not None:
            return loaded
    return group_split(
        samples,
        tuple(cfg.get("split", (0.9, 0.05, 0.05))),
        int(cfg.get("seed", 42)),
        bool(cfg.get("group_split", True)),
    )
