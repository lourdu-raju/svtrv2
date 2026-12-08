"""Manifest parsing, leakage-safe splits, MSR-aware dataset, batching."""

from .batching import MSRBatchSampler, collate_fn
from .dataset import MeterDataset, content_span, measure_bins
from .loaders import build_loaders
from .manifest import meter_id_of, parse_manifest
from .records import MeterSample
from .splits import group_split, load_splits, save_splits

__all__ = [
    "MSRBatchSampler",
    "MeterDataset",
    "MeterSample",
    "build_loaders",
    "collate_fn",
    "content_span",
    "group_split",
    "load_splits",
    "measure_bins",
    "meter_id_of",
    "parse_manifest",
    "save_splits",
]
