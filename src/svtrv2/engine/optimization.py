"""Optimizer, cosine schedule with warmup, and parameter EMA."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn


class ModelEMA:
    """Exponential moving average of the weights, used for eval and serving.

    CTC training weights are peaky epoch to epoch; the average is smoother
    and consistently scores better, so ``best.pth`` stores it by default.
    The decay warms up with ``updates`` so early steps do not fossilize
    the random initialisation.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        with torch.no_grad():
            for ep, mp in zip(self.ema.parameters(), model.parameters(), strict=True):
                ep.mul_(d).add_(mp.detach(), alpha=1 - d)
            for eb, mb in zip(self.ema.buffers(), model.buffers(), strict=True):
                eb.copy_(mb)

    def state_dict(self) -> dict[str, Any]:
        return {"ema_state": self.ema.state_dict(), "decay": self.decay, "updates": self.updates}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "ema_state" in state:
            self.ema.load_state_dict(state["ema_state"])
        if "decay" in state:
            self.decay = float(state["decay"])
        if "updates" in state:
            self.updates = int(state["updates"])


def build_optimizer(net: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    """AdamW with the recipe's lr / wd / betas."""
    return torch.optim.AdamW(
        net.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
        betas=tuple(cfg.get("betas", (0.9, 0.999))),
        eps=float(cfg.get("eps", 1e-8)),
    )


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict[str, Any]
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup then cosine decay to ``min_lr``."""
    warmup = int(cfg.get("warmup_epochs", 3))
    total = int(cfg["epochs"])
    min_ratio = float(cfg.get("min_lr", 1e-6)) / float(cfg["lr"])

    def lr_fn(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / max(warmup, 1)
        prog = (epoch - warmup) / max(total - warmup, 1)
        return min_ratio + (1 - min_ratio) * 0.5 * (
            1 + math.cos(math.pi * min(prog, 1.0))
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
