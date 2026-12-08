"""Validation and test-time evaluation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.amp import autocast

from ..decoding.codec import CTCCodec
from .runtime import amp_dtype


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_metrics(preds: list[str], gts: list[str]) -> dict[str, float]:
    """Exact-match, character accuracy and CER.

    Character accuracy is edit-distance based rather than positional, so
    one dropped digit costs a single edit instead of misaligning the
    whole tail.
    """
    n = max(len(gts), 1)
    exact = sum(p == g for p, g in zip(preds, gts, strict=True)) / n
    edits = sum(_levenshtein(p, g) for p, g in zip(preds, gts, strict=True))
    chars = max(sum(len(g) for g in gts), 1)
    return {
        "exact": exact,
        "char_acc": 1 - edits / chars,
        "cer": edits / chars,
        "n": float(len(gts)),
    }


@torch.no_grad()
def evaluate(
    net: nn.Module,
    loader,
    device: torch.device,
    cfg: dict[str, Any],
    codec: CTCCodec,
    ctc_loss: nn.Module,
) -> dict[str, float]:
    """Run ``net`` over ``loader`` and report exact / char / CER / val loss."""
    net.eval()
    use_amp = cfg.get("amp", True) and device.type == "cuda"
    dtype = amp_dtype(cfg, device)
    preds: list[str] = []
    gts: list[str] = []
    total = 0.0
    steps = 0

    memfmt = (
        torch.channels_last
        if cfg.get("channels_last", False) and device.type == "cuda"
        else torch.contiguous_format
    )
    for images, targets, lengths, labels, _padded, _bin, _content in loader:
        images = images.to(device, non_blocking=True).to(memory_format=memfmt)
        with autocast(device.type, dtype=dtype, enabled=use_amp):
            log_probs = net(images).float()
        b, t, _ = log_probs.shape
        in_len = torch.full((b,), t, dtype=torch.long, device=device)
        total += float(
            ctc_loss(
                log_probs.permute(1, 0, 2),
                targets.to(device),
                in_len,
                lengths.to(device),
            )
        )
        idx = log_probs.argmax(2).cpu().numpy()
        preds.extend(codec.decode(row) for row in idx)
        gts.extend(labels)
        steps += 1

    metrics = compute_metrics(preds, gts)
    metrics["loss"] = total / max(steps, 1)
    return metrics


class Evaluator:
    """Object wrapper over ``evaluate`` for the documented package API."""

    def __init__(
        self,
        ckpt_path: str,
        device: str | None = None,
        prefer_ema: bool = True,
        trusted_legacy: bool = False,
    ) -> None:
        from .checkpoints import load_checkpoint
        from .runtime import resolve_device

        self.device = resolve_device(device)
        self.net, self.ckpt = load_checkpoint(
            ckpt_path,
            self.device,
            prefer_ema=prefer_ema,
            trusted_legacy=trusted_legacy,
        )
        self.cfg = dict(self.ckpt.get("config") or {})
        self.codec = CTCCodec()

    def evaluate(self, loader) -> dict[str, float]:
        ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        return evaluate(self.net, loader, self.device, self.cfg, self.codec, ctc)
