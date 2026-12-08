"""SVTRv2 mixing blocks: local-only or global-only, never both.

Paper Sec. 3.2 and Supplementary Sec. 6: SVTRv2 replaces SVTR's sliding-
window local attention with two consecutive grouped convolutions ("Conv^2")
with **no normalization or activation between them**, so the block
captures character-level detail -- edges, textures, strokes.  Global
mixing is plain MHSA.  A mixing block is one or the other -- never both.
Summing a conv branch onto an attention branch inside every block is a
different architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import MLP, DropPath, svtrv2_heads


class GlobalMixing(nn.Module):
    """Multi-head self-attention over all tokens of the stage."""

    def __init__(
        self, dim: int, num_heads: int | None = None, drop: float = 0.0
    ) -> None:
        super().__init__()
        self.num_heads = num_heads or svtrv2_heads(dim)
        if dim % self.num_heads != 0:
            raise ValueError(
                f"dim={dim} must be divisible by heads={self.num_heads}"
            )
        self.head_dim = dim // self.num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop_p = float(drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        out = (
            F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.attn_drop_p if self.training else 0.0
            )
            .transpose(1, 2)
            .reshape(b, n, c)
        )
        return self.proj_drop(self.proj(out))


class LocalMixing(nn.Module):
    """Conv^2: two consecutive grouped convolutions, no norm between.

    The convolutions are 2D over the ``(H/stride, W/stride)`` feature map.
    Convolving the flattened sequence instead would only ever reach
    horizontal neighbours and would wrap across row boundaries, which is
    not local mixing.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int | None = None,
        local_k: tuple[int, int] = (5, 5),
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        groups = num_heads or svtrv2_heads(dim)
        pad = (local_k[0] // 2, local_k[1] // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, local_k, 1, pad, groups=groups),
            nn.Conv2d(dim, dim, local_k, 1, pad, groups=groups),
        )
        self.proj_drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        b, n, c = x.shape
        h, w = hw
        y = x.transpose(1, 2).reshape(b, c, h, w)
        y = self.conv(y)
        return self.proj_drop(y.flatten(2).transpose(1, 2))


class SVTRBlock(nn.Module):
    """One mixing block: local **or** global, never both.

    The paper's [L]_m[G]_n permutation gives each block a single mixer --
    early blocks mix locally, later ones globally.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int | None = None,
        mixer: str = "Global",
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        if mixer not in ("Local", "Global"):
            raise ValueError(f"mixer must be 'Local' or 'Global', got {mixer!r}")
        self.mixer_type = mixer
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = (
            LocalMixing(dim, num_heads, drop=drop)
            if mixer == "Local"
            else GlobalMixing(dim, num_heads, drop=drop)
        )
        self.drop_path1 = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)
        self.drop_path2 = (
            DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        x = x + self.drop_path1(self.mixer(self.norm1(x), hw))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x
