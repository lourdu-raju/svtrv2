"""Uniform-alignment anti-collapse loss for the CTC warmup.

Meter labels are read left-to-right from tightly cropped windows.  During
the first epochs, this gives the visual classifier a direct non-blank
signal at every valid timestep, which stops the early all-blank collapse.
CTC remains the main objective and handles final alignment.

With ``content`` passed, the label is spread over the content region only
and padding timesteps are left unsupervised so CTC is free to put blanks
there.  Without it the label is spread across every timestep -- including
the region ``fit_pad`` filled with padding -- which trains the model to
emit digits on padding.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class UniformAlignmentLoss(nn.Module):
    def __init__(self, ignore_index: int = -100) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(
        self,
        log_probs: torch.Tensor,
        padded_targets: torch.Tensor,
        target_lengths: torch.Tensor,
        input_lengths: torch.Tensor,
        content: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = log_probs.shape
        device = log_probs.device
        lengths = target_lengths.to(device).view(b, 1)
        ar = torch.arange(t, device=device).view(1, t)

        if content is None:
            lo = torch.zeros(b, 1, dtype=torch.long, device=device)
            hi = input_lengths.to(device).view(b, 1).clamp(min=0, max=t)
        else:
            content = content.to(device)
            lo = content[:, 0].view(b, 1).clamp(0, t - 1)
            hi = content[:, 1].view(b, 1).clamp(min=1, max=t)
        span = (hi - lo).clamp(min=1)

        # positions[i, j] = (j - lo_i) * length_i // span_i, clamped so the
        # final timestep of the content region still supervises.
        pos = ((ar - lo).clamp(min=0) * lengths) // span
        pos = torch.minimum(pos, (lengths - 1).clamp(min=0))
        pos = pos.clamp(0, padded_targets.size(1) - 1)

        valid = (ar >= lo) & (ar < hi) & (lengths > 0)
        aligned = torch.where(
            valid,
            padded_targets.to(device).gather(1, pos),
            torch.full_like(pos, self.ignore_index),
        )
        return F.nll_loss(
            log_probs.reshape(-1, c),
            aligned.reshape(-1),
            ignore_index=self.ignore_index,
        )
