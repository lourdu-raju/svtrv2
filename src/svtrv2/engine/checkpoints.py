"""Checkpoint schema v2: weights, optimizer, scheduler, scaler, RNG, bins.

A ``last.pth`` carries *everything* that bit-exactly continues the run:
model state, EMA (state + decay + update count), optimizer, scheduler
(``last_epoch`` in particular), gradient scaler, RNG snapshots for
Python / NumPy / torch (CPU and every CUDA device), epoch counter, best
score so far, patience counter, and the full epoch history list.
``best.pth`` is the eval-side file and skips the optimizer/scheduler.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..config import DEFAULTS, validate_bins
from ..utils.artifacts import atomic_path
from ..utils.security import file_sha256, normalize_state, read_checkpoint
from .optimization import ModelEMA
from .runtime import capture_rng_state, restore_rng_state

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2


def save_checkpoint(
    path: str | Path,
    net: nn.Module,
    ema: ModelEMA,
    variant: str,
    model_cfg: dict[str, Any],
    cfg: dict[str, Any],
    epoch: int,
    metrics: dict[str, float],
    *,
    best_uses_ema: bool = True,
    include_trainer_state: bool = False,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: Any | None = None,
    best: float | None = None,
    wait: int | None = None,
    history: list[dict[str, Any]] | None = None,
) -> None:
    """Write a checkpoint atomically.

    ``include_trainer_state=False`` saves a "serving-grade" checkpoint
    (best.pth): weights, EMA, model/data config, metrics, epoch.  Setting
    it to ``True`` adds everything needed to resume (last.pth).
    """
    from ..decoding.codec import CTCCodec

    ckpt: dict[str, Any] = dict(
        schema_version=SCHEMA_VERSION,
        model_name=variant,
        model_config=dict(model_cfg),
        model_state=net.state_dict(),
        ema_state=ema.ema.state_dict(),
        ema_decay=ema.decay,
        ema_updates=int(ema.updates),
        best_uses_ema=bool(best_uses_ema),
        charset=CTCCodec.charset,
        epoch=int(epoch),
        metrics=dict(metrics),
        val_acc=metrics.get("exact"),
        config=dict(cfg),
    )
    if include_trainer_state:
        if optimizer is not None:
            ckpt["optimizer_state"] = optimizer.state_dict()
        if scheduler is not None:
            ckpt["scheduler_state"] = scheduler.state_dict()
        if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
            ckpt["scaler_state"] = scaler.state_dict()
        ckpt["rng_state"] = capture_rng_state()
        if best is not None:
            ckpt["best"] = float(best)
        if wait is not None:
            ckpt["wait"] = int(wait)
        if history is not None:
            ckpt["history"] = list(history)

    with atomic_path(path, mode="wb") as fh:
        torch.save(ckpt, fh)


def restore_msr_bins_into(
    cfg: dict[str, Any], ckpt: dict[str, Any]
) -> bool:
    """Install the canvas geometry this checkpoint was trained with into ``cfg``.

    Returns ``True`` when the checkpoint carried bins.  Older checkpoints
    predate configurable geometry; leaving the active bins alone is the
    right fallback for them.
    """
    bins = (ckpt.get("model_config") or {}).get("msr_bins")
    if not bins:
        return False
    cfg["msr_bins"] = list(validate_bins(bins))
    return True


def load_checkpoint(
    path: str | Path,
    device: torch.device,
    *,
    prefer_ema: bool = True,
    trusted_legacy: bool = False,
    expected_sha256: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint into a fresh ``SVTRNet`` (for eval and inference).

    The MSR bin set the checkpoint was trained with is installed into the
    returned dict's ``model_config["msr_bins"]`` so the caller can drive
    the preprocessing pipeline from it.
    """
    from ..models.network import SVTRNet

    ckpt = read_checkpoint(
        path,
        map_location="cpu",
        trusted_legacy=trusted_legacy,
        expected_sha256=expected_sha256,
    )

    mc = dict(ckpt.get("model_config") or {})
    build_kwargs = {
        k: v
        for k, v in mc.items()
        if k
        in {
            "num_classes",
            "dims",
            "depths",
            "mixers",
            "heads",
            "drop",
            "drop_path",
            "mlp_ratio",
            "sgm_layers",
            "sgm_max_len",
            "blank_bias",
        }
    }
    net = SVTRNet(**build_kwargs)
    state = ckpt["ema_state"] if (prefer_ema and "ema_state" in ckpt) else ckpt["model_state"]
    net.load_state_dict(normalize_state(state))
    net.eval().to(device)
    return net, ckpt


def load_training_init(
    net: nn.Module,
    path: str | Path,
    *,
    prefer_ema: bool = True,
    trusted_legacy: bool = False,
) -> dict[str, Any]:
    """Copy weights from ``path`` into an already-built training model.

    For fine-tuning: we want the parameters from a previous run but a
    fresh optimizer / scheduler / EMA / epoch budget.  Raises if the
    checkpoint's state does not match the fresh model's keys.
    """
    ckpt = read_checkpoint(
        path, map_location="cpu", trusted_legacy=trusted_legacy
    )
    state = (
        ckpt["ema_state"] if (prefer_ema and "ema_state" in ckpt) else ckpt["model_state"]
    )
    cleaned = normalize_state(state)
    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"checkpoint {path} is not compatible with the current model "
            f"(missing={missing}, unexpected={unexpected})"
        )
    return ckpt


def hash_checkpoint(path: str | Path) -> str:
    """SHA-256 of a checkpoint file (identical to ``file_sha256``)."""
    return file_sha256(path)


def summarize_checkpoint(path: str | Path) -> dict[str, Any]:
    """One-line summary of a checkpoint for inspection commands."""
    ckpt = read_checkpoint(path, map_location="cpu")
    mc = ckpt.get("model_config") or {}
    bins = mc.get("msr_bins") or []
    return {
        "path": str(Path(path).expanduser()),
        "sha256": hash_checkpoint(path),
        "schema": int(ckpt.get("schema_version", 1)),
        "model": str(ckpt.get("model_name", "?")),
        "epoch": int(ckpt.get("epoch", 0)),
        "val_exact": ckpt.get("val_acc"),
        "dims": tuple(mc.get("dims", DEFAULTS.get("dims", ()))),
        "depths": tuple(mc.get("depths", DEFAULTS.get("depths", ()))),
        "bins": [f"{b['height']}x{b['width']}" for b in bins],
        "best_uses_ema": bool(ckpt.get("best_uses_ema", True)),
    }
