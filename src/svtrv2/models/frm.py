"""Feature Rearrangement Module.

Takes a 2D stage-3 feature map ``(B, D, H', W')`` and produces a 1D
reading-order sequence ``(B, W', D)``, which is what the CTC head
consumes.  Row attention first, then a learned-token vertical selector
to collapse the height dimension.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import MLP, MultiHeadAttention, svtrv2_heads


class FeatureRearrangementModule(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int | None = None,
        drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        num_heads = num_heads or svtrv2_heads(dim)
        self.horizontal_attn = MultiHeadAttention(dim, num_heads, drop)
        self.h_norm1 = nn.LayerNorm(dim)
        self.h_norm2 = nn.LayerNorm(dim)
        self.h_mlp = MLP(dim, int(dim * mlp_ratio), drop)

        self.select_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.vertical_attn = MultiHeadAttention(dim, num_heads, drop)
        self.v_norm = nn.LayerNorm(dim)
        self.v_mlp_norm = nn.LayerNorm(dim)
        self.v_mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, D, H', W')``; returns ``(B, W', D)``."""
        b, d, h, w = x.shape
        rows = x.permute(0, 2, 3, 1).reshape(b * h, w, d)
        attn_rows = self.horizontal_attn(rows, rows, rows)
        rows = self.h_norm1(rows + attn_rows)
        rows = self.h_norm2(rows + self.h_mlp(rows))
        fmap = rows.reshape(b, h, w, d)

        cols = fmap.permute(0, 2, 1, 3).reshape(b * w, h, d)
        query = self.select_token.expand(b * w, -1, -1)
        selected = self.vertical_attn(query, cols, cols)
        seq = selected.reshape(b, w, d)
        seq = self.v_norm(seq)
        return self.v_mlp_norm(seq + self.v_mlp(seq))
