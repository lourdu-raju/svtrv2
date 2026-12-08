"""Two-phase SVTRv2 loss schedule.

Phase 1 is CTC with a uniform-alignment warmup that decays to zero: it
exists only to stop the early all-blank collapse, and leaving it on
would fight CTC's own alignment later.  Phase 2 ramps SGM in once the
visual path is already emitting digits.

``finetune`` skips both schedules and returns the state a converged run
ends in.  Both schedules key off the epoch counter, which a fine-tune
resets to 1; without this flag a fine-tune re-applies the anti-collapse
warmup at full strength to an already-aligned model and switches SGM
back off.
"""

from __future__ import annotations

from typing import Any


def loss_weights(epoch: int, cfg: dict[str, Any]) -> tuple[float, float, float]:
    """Weights for ``(CTC, alignment warmup, SGM)`` at a given 1-based epoch."""
    ctc_w = float(cfg.get("ctc_weight", 1.0))
    if cfg.get("finetune"):
        return ctc_w, 0.0, float(cfg.get("sgm_weight", 1.0))

    warm = int(cfg.get("align_warmup_epochs", 40))
    align_w = float(cfg.get("align_weight", 0.5))
    align_w = (
        align_w * max(0.0, 1.0 - (epoch - 1) / max(warm, 1)) if warm > 0 else 0.0
    )

    start = int(cfg.get("sgm_start_epoch", 5))
    ramp = int(cfg.get("sgm_warmup_epochs", 10))
    sgm_w = float(cfg.get("sgm_weight", 1.0))
    if epoch < start:
        sgm_w = 0.0
    elif ramp > 0:
        sgm_w *= min(1.0, (epoch - start + 1) / ramp)
    return ctc_w, align_w, sgm_w
