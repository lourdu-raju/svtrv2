"""Shared building blocks: drop-path, MLP, fused-attention MHA."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def svtrv2_heads(dim: int) -> int:
    """Paper rule: heads = groups = D_i / 32."""
    return max(1, dim // 32)


class DropPath(nn.Module):
    """Stochastic depth, per-sample.  Off at eval."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = (torch.rand(shape, dtype=x.dtype, device=x.device) + keep).floor_()
        return x * mask / keep


class MLP(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int | None = None, drop: float = 0.0
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or dim * 2
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiHeadAttention(nn.Module):
    """MHSA / MHCA on fused scaled-dot-product attention.

    ``F.scaled_dot_product_attention`` never materializes the
    ``(B, heads, N, N)`` score matrix, which is what dominates runtime on
    bandwidth-bound parts.  It also exports to ONNX without the trace-time
    shape constants ``nn.MultiheadAttention`` bakes in, so dynamic MSR
    height/width still work.
    """

    def __init__(self, dim: int, num_heads: int, drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop_p = float(drop)
        self.proj_drop = nn.Dropout(drop)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self._shape(self.q_proj(query))
        k = self._shape(self.k_proj(key))
        v = self._shape(self.v_proj(value))
        # Our masks are True == "block this position"; SDPA's bool mask is
        # True == "attend here", so invert.
        mask = None
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            mask = ~attn_mask
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).reshape(query.shape[0], query.shape[1], -1)
        return self.proj_drop(self.out_proj(out))
