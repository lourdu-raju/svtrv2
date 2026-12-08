"""Manifest parsing, group splits, MSR bin assignment, batching."""

from __future__ import annotations

import torch

from svtrv2.config import DEFAULT_MSR_BINS, select_msr_bin
from svtrv2.data import (
    MeterSample,
    MSRBatchSampler,
    build_loaders,
    group_split,
    meter_id_of,
    parse_manifest,
)
from svtrv2.data.dataset import MeterDataset
from svtrv2.imaging.transforms import build_msr_transforms


def test_meter_id_recovers_consumer_from_timestamp_prefix():
    assert meter_id_of("20240101120000000000_12345678-003.jpg") == "C12345678"


def test_meter_id_recovers_leading_consumer_number():
    assert meter_id_of("12345678_frame03.jpg") == "C12345678"


def test_meter_id_falls_back_without_crashing():
    # An opaque name still produces a stable group id (just not a useful
    # one), so the split code never crashes on a weird filename.
    out = meter_id_of("random-weird-stem.png")
    assert isinstance(out, str) and out


def test_manifest_and_group_split_prevent_meter_leakage(tmp_dataset):
    samples = parse_manifest(tmp_dataset)
    assert len(samples) == 32
    splits = group_split(samples, (0.5, 0.3, 0.2), seed=0)
    train_ids = {s.meter_id for s in splits["train"]}
    val_ids = {s.meter_id for s in splits["val"]}
    test_ids = {s.meter_id for s in splits["test"]}
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)


def test_select_msr_bin_covers_every_aspect_ratio():
    bins = list(DEFAULT_MSR_BINS)
    for ar in (0.5, 2.0, 2.5, 2.9, 3.1, 3.5, 10.0):
        b = select_msr_bin(100, int(ar * 100), bins)
        assert b["name"] in {x["name"] for x in bins}


def test_msr_batch_sampler_never_mixes_bins(tmp_dataset):
    samples = parse_manifest(tmp_dataset)
    tf = build_msr_transforms(DEFAULT_MSR_BINS, training=False, aug_level="none")
    ds = MeterDataset(tmp_dataset / "images", samples, tf, DEFAULT_MSR_BINS)
    sampler = MSRBatchSampler(ds, batch_size=4, shuffle=False, drop_last=False)
    for batch in sampler:
        bins_in_batch = {ds.sample_bins[i]["name"] for i in batch}
        assert len(bins_in_batch) == 1


def test_build_loaders_persists_splits(tmp_dataset):
    cfg = {
        "msr_bins": list(DEFAULT_MSR_BINS),
        "pad_mode": "edge",
        "aug_level": "none",
        "crop_jitter": 0.0,
        "batch": 4,
        "workers": 0,
        "pin_memory": False,
        "seed": 0,
        "split": (0.5, 0.25, 0.25),
        "group_split": True,
        "max_train_samples": None,
        "max_val_samples": None,
    }
    train, val, _test, meta = build_loaders(tmp_dataset, cfg)
    assert train is not None and val is not None
    assert meta["counts"]["train"] > 0
