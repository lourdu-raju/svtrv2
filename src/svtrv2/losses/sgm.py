"""Cross-entropy for the two SVTRv2 semantic-guidance streams."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SGMLoss(nn.Module):
    def __init__(self, ignore_index: int = 0) -> None:
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """``logits``: ``(B, 2, L, C)``; ``targets``: ``(B, L)`` padded with ignore_index."""
        if targets.numel() == 0:
            return logits.sum() * 0.0
        expanded = targets.unsqueeze(1).expand(-1, logits.size(1), -1)
        mask = expanded.ne(self.ignore_index)
        if not bool(mask.any()):
            return logits.sum() * 0.0
        num_classes = logits.size(-1)
        return F.cross_entropy(
            logits.reshape(-1, num_classes)[mask.reshape(-1)],
            expanded.reshape(-1)[mask.reshape(-1)],
        )
