"""MSR-aware dataset and bin-measurement helper.

Bin assignment is cached to ``msr_size_cache.json`` beside ``images/``.
The cache holds raw ``(h, w)`` tuples rather than bin names: a size is a
property of the file and stays valid however the bins are cut, whereas a
cached bin name would tie the file to one geometry forever.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..decoding.codec import CTCCodec
from ..config import select_msr_bin
from .geometry import content_span, jpeg_size
from .records import MeterSample

log = logging.getLogger(__name__)
cv2.setNumThreads(0)


class MeterDataset(Dataset):
    """Samples with per-image MSR bin, preprocessed through an MSR transform.

    The ``transform`` arg is a mapping keyed by bin name (one Albumentations
    pipeline per canvas); the dataset looks the pipeline up at ``__getitem__``
    time.  A single flat transform is also accepted for the trivial single-bin
    case tests use.
    """

    def __init__(
        self,
        images_dir: str | Path,
        samples: Sequence[MeterSample],
        transform: Any,
        bins: Sequence[Mapping[str, Any]],
        codec: CTCCodec | None = None,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.samples = list(samples)
        self.transform = transform
        self.bins = tuple(dict(b) for b in bins)
        self.codec = codec or CTCCodec()

        cache_path = self.images_dir.parent / "msr_size_cache.json"
        cache: dict[str, list[int]] = {}
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    cache = {
                        k: v for k, v in loaded.items()
                        if isinstance(v, list) and len(v) == 2
                    }
            except (OSError, json.JSONDecodeError) as exc:
                log.warning("ignoring unreadable msr_size_cache: %s", exc)

        self.sample_bins: list[dict[str, Any]] = []
        dirty = False
        for s in self.samples:
            size = cache.get(s.fname)
            if size is None:
                path = self.images_dir / s.fname
                measured = jpeg_size(path)
                if measured is None:
                    img = cv2.imread(str(path))
                    measured = (
                        (img.shape[0], img.shape[1])
                        if img is not None
                        else (self.bins[0]["height"], self.bins[0]["width"])
                    )
                size = [int(measured[0]), int(measured[1])]
                cache[s.fname] = size
                dirty = True
            self.sample_bins.append(select_msr_bin(size[0], size[1], self.bins))

        if dirty:
            try:
                cache_path.write_text(json.dumps(cache), encoding="utf-8")
            except OSError as exc:
                log.debug("cannot persist msr_size_cache: %s", exc)

        self.bin_to_indices: dict[str, list[int]] = {str(b["name"]): [] for b in self.bins}
        for i, info in enumerate(self.sample_bins):
            self.bin_to_indices[str(info["name"])].append(i)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = cv2.imread(str(self.images_dir / s.fname), cv2.IMREAD_COLOR)
        if img is None:
            # A blank canvas under a real label teaches the model to read
            # digits from nothing.  Substitute another sample from the
            # *same* bin so the batch still stacks.
            bin_idx = self.bin_to_indices[str(self.sample_bins[idx]["name"])]
            pos = bin_idx.index(idx) if idx in bin_idx else 0
            for step in range(1, min(len(bin_idx), 64)):
                alt = bin_idx[(pos + step) % len(bin_idx)]
                alt_img = cv2.imread(
                    str(self.images_dir / self.samples[alt].fname),
                    cv2.IMREAD_COLOR,
                )
                if alt_img is not None:
                    idx, s, img = alt, self.samples[alt], alt_img
                    break
            else:
                raise RuntimeError(
                    f"unreadable image {s.fname} and no readable substitute in its MSR bin"
                )
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        info = self.sample_bins[idx]
        tf = self.transform[str(info["name"])] if isinstance(self.transform, Mapping) else self.transform
        tensor = tf(image=img)["image"]
        target = torch.tensor(self.codec.encode(s.label), dtype=torch.long)
        return (
            tensor,
            target,
            len(s.label),
            s.label,
            str(info["name"]),
            content_span(img.shape[0], img.shape[1], info),
        )


def measure_bins(data_dir: str | Path, *, codec_valid=None) -> dict[str, Any]:
    """Report the aspect-ratio distribution of a dataset and suggest edges.

    Reads every image header (not pixels) and prints percentiles the bin
    edges should be fitted to.  The default geometry is a *starting* set;
    measured percentiles are what you refit to.
    """
    from .manifest import parse_manifest

    samples = parse_manifest(data_dir, codec_valid=codec_valid, verbose=False)
    images_dir = Path(data_dir) / "images"
    ars: list[float] = []
    for s in samples:
        size = jpeg_size(images_dir / s.fname)
        if size is None:
            img = cv2.imread(str(images_dir / s.fname))
            if img is None:
                continue
            size = (img.shape[0], img.shape[1])
        ars.append(size[1] / max(size[0], 1))

    if not ars:
        return {"n": 0}
    a = np.asarray(ars)
    pct = {p: float(np.percentile(a, p)) for p in (1, 10, 33, 50, 67, 90, 99)}
    lengths = [len(s.label) for s in samples]
    return {
        "n": len(a),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "percentiles": pct,
        "label_len": {
            "min": min(lengths),
            "max": max(lengths),
            "mean": float(np.mean(lengths)),
        },
        "suggested_edges": (pct[33], pct[67]),
    }
