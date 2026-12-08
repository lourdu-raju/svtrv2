"""Inference entry points.

``predict_image`` reads one file; ``predict_dir`` streams a directory,
batching within an MSR bin because widths cannot be stacked.  Both route
through an AMP autocast picked by device (bf16 on Ampere+, fp16 on pre-
Ampere, off on CPU).

For ONNX-exported graphs use ``engine.onnx_reader.OnnxReader`` instead;
it caches ORT sessions per bin and picks the execution provider that is
actually available.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from torch.amp import autocast

from ..decoding.codec import CTCCodec
from ..imaging.sources import image_files, read_rgb
from ..imaging.transforms import MSRTransform
from ..utils.results import Prediction
from .runtime import amp_dtype


@dataclass(frozen=True)
class PredictOptions:
    device: str | None = None
    amp: bool = True
    batch: int = 32
    trusted_legacy: bool = False
    expected_sha256: str | None = None
    on_error: Literal["raise", "skip"] = "raise"


def _infer_autocast(device: torch.device, amp: bool):
    if device.type != "cuda" or not amp:
        return autocast(device.type, enabled=False)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return autocast("cuda", dtype=dtype, enabled=True)


def transform_for(ckpt: dict[str, Any]) -> MSRTransform:
    """Inference transform matching how this checkpoint was trained."""
    mc = ckpt.get("model_config") or {}
    bins = mc.get("msr_bins")
    if not bins:
        from ..config import DEFAULT_MSR_BINS

        bins = DEFAULT_MSR_BINS
    pad_mode = mc.get("pad_mode", "edge")
    return MSRTransform(bins=bins, training=False, aug_level="none", pad_mode=pad_mode)


@torch.no_grad()
def predict_image(
    net: nn.Module,
    path: str | Path,
    codec: CTCCodec,
    device: torch.device,
    transform: MSRTransform,
    *,
    amp: bool = True,
) -> Prediction:
    """Read one image and return its ``Prediction``."""
    img = read_rgb(path)
    binfo = transform.bin_for(img)
    tensor = transform(image=img)["image"].unsqueeze(0).to(device)
    with _infer_autocast(device, amp):
        log_probs = net(tensor).float()
    text, conf, per_char = codec.decode_with_conf(log_probs[0].cpu().numpy())
    from ..decoding.postprocess import to_reading

    return Prediction(
        filename=Path(path).name,
        literal=text,
        reading=to_reading(text),
        confidence=conf,
        per_char=tuple(per_char),
        bin=str(binfo["name"]),
    )


@torch.no_grad()
def predict_dir(
    net: nn.Module,
    source: str | Path,
    codec: CTCCodec,
    device: torch.device,
    transform: MSRTransform,
    *,
    batch: int = 32,
    amp: bool = True,
    on_error: Literal["raise", "skip"] = "raise",
) -> Iterator[Prediction]:
    """Stream predictions for every image under ``source``, batched per bin.

    Images of different aspect ratios land on different canvases and
    cannot share a batch, so this groups by bin, flushes a per-bin batch
    whenever it fills, and yields ``Prediction`` objects as the batch
    completes.  Memory is bounded to one batch worth of tensors per bin
    plus the open files.
    """
    from ..decoding.postprocess import to_reading

    pending: dict[str, list[tuple[Path, torch.Tensor, dict[str, Any]]]] = {}

    def _flush(bin_name: str) -> Iterator[Prediction]:
        items = pending.pop(bin_name, [])
        if not items:
            return
        stacked = torch.stack([t for _, t, _ in items]).to(device)
        with _infer_autocast(device, amp):
            log_probs = net(stacked).float().cpu().numpy()
        for (path, _, binfo), lp in zip(items, log_probs, strict=True):
            text, conf, per_char = codec.decode_with_conf(lp)
            yield Prediction(
                filename=path.name,
                literal=text,
                reading=to_reading(text),
                confidence=conf,
                per_char=tuple(per_char),
                bin=str(binfo["name"]),
            )

    for path in image_files(source):
        try:
            img = read_rgb(path)
        except FileNotFoundError:
            if on_error == "skip":
                yield Prediction(
                    filename=path.name,
                    literal="",
                    reading="",
                    confidence=0.0,
                    per_char=(),
                    bin="",
                )
                continue
            raise
        binfo = transform.bin_for(img)
        tensor = transform(image=img)["image"]
        bucket = pending.setdefault(str(binfo["name"]), [])
        bucket.append((path, tensor, binfo))
        if len(bucket) >= batch:
            yield from _flush(str(binfo["name"]))

    # Drain any remaining partial batches.
    for bin_name in list(pending):
        yield from _flush(bin_name)
