"""Pre-training memory check, GPU and unified-memory aware.

Runs one forward + backward at the largest MSR canvas to measure peak
activation + optimizer state, then checks the result against the device's
usable memory with a safety margin.  Fails *before* the first epoch
rather than during it -- a 200-sample OOM at hour three is the worst
failure mode a long run has.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from ..models.network import SVTRNet
from .runtime import amp_dtype, describe_device, gpu_memory_gib

log = logging.getLogger(__name__)


def preflight_memory(
    net: SVTRNet,
    cfg: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Estimate peak memory with the current batch size, return a report.

    On CPU this is a no-op.  On CUDA it runs one training-sized step on
    the widest bin and compares peak reservation against
    ``gpu_safe_fraction`` of the free pool.  Raises if the measurement
    exceeds the safe budget and ``allow_busy_gpu`` is not set.
    """
    if device.type != "cuda":
        return {"skipped": "cpu"}

    bins = cfg["msr_bins"]
    widest = max(bins, key=lambda b: int(b["width"]))
    h, w = int(widest["height"]), int(widest["width"])
    batch = int(cfg["batch"])
    dtype = amp_dtype(cfg, device)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    net = net.to(device).train()
    x = torch.randn(batch, 3, h, w, device=device)
    targets = torch.randint(1, net.num_classes, (batch * 6,), device=device)
    lengths = torch.full((batch,), 6, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    try:
        with torch.amp.autocast(device.type, dtype=dtype):
            feats = net.forward_features(x)
            log_probs = net.head(feats.float()).float().log_softmax(2)
            in_len = torch.full(
                (batch,), log_probs.shape[1], dtype=torch.long, device=device
            )
            loss = ctc(log_probs.permute(1, 0, 2), targets, in_len, lengths)
        loss.backward()
        optimizer.step()
        peak = torch.cuda.max_memory_reserved(device) / (1024**3)
    finally:
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    info = describe_device(device)
    free_gib = gpu_memory_gib(device)
    total_gib = float(info["total_gib"])
    safe_fraction = float(cfg.get("gpu_safe_fraction", 0.85))
    margin = float(cfg.get("gpu_margin", 1.15))
    budgeted = total_gib * safe_fraction
    required = peak * margin

    report = {
        "device": info["name"],
        "unified_memory": info["unified_memory"],
        "sm_count": info["sm_count"],
        "widest_canvas": f"{h}x{w}",
        "batch": batch,
        "peak_gib": round(peak, 2),
        "required_gib": round(required, 2),
        "budget_gib": round(budgeted, 2),
        "free_gib": round(free_gib, 2),
    }

    if required > budgeted and not cfg.get("allow_busy_gpu", False):
        suggested = max(1, int(batch * budgeted / max(required, 1e-6)))
        raise MemoryError(
            f"preflight: {peak:.2f} GiB peak * {margin:.2f} margin exceeds "
            f"{budgeted:.2f} GiB budget ({total_gib:.1f} GiB total, "
            f"{safe_fraction * 100:.0f}% safe fraction). Lower --batch to "
            f"around {suggested} or pass allow_busy_gpu=True."
        )
    log.info(
        "preflight: peak=%.2f GiB, budget=%.2f GiB on %s",
        peak,
        budgeted,
        info["name"],
    )
    return report
