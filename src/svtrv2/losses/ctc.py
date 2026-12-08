"""CTC loss with optional focal weighting.

``gamma=0`` recovers standard CTC.  The implementation normalises the
per-sample CTC loss by target length before exponentiating, which is the
gotcha focal CTC has: exponentiating the summed loss gives
``p ~ 1e-5`` for any real label, so ``(1 - p)^gamma`` collapses to 1 and
the focal term silently does nothing.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FocalCTCLoss(nn.Module):
    """CTC loss with focal weighting to focus on hard examples."""

    def __init__(
        self,
        blank: int = 0,
        gamma: float = 2.0,
        zero_infinity: bool = True,
    ) -> None:
        super().__init__()
        self.ctc = nn.CTCLoss(blank=blank, zero_infinity=zero_infinity, reduction="none")
        self.gamma = gamma

    def forward(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        per_sample = self.ctc(log_probs, targets, input_lengths, target_lengths)
        per_char = per_sample / target_lengths.clamp(min=1).to(per_sample.dtype)
        p = torch.exp(-per_char)
        focal = ((1.0 - p) ** self.gamma) * per_char
        return focal.mean()
