"""Semantic Guidance Module -- training-only linguistic context.

Left and right context streams exclude the current target character,
attend to the FRM visual sequence, and predict the target at each label
position.  Fuses away at inference: calling ``SVTRNet.forward`` never
touches this module, so an exported ONNX graph contains none of it.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .blocks import MLP, MultiHeadAttention, svtrv2_heads


class SemanticGuidanceBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = MultiHeadAttention(dim, num_heads, drop)
        self.drop1 = nn.Dropout(drop)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = MultiHeadAttention(dim, num_heads, drop)
        self.drop2 = nn.Dropout(drop)
        self.norm3 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)

    def forward(
        self,
        x: torch.Tensor,
        visual: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        y = self.norm1(x)
        y = self.self_attn(y, y, y, attn_mask=attn_mask)
        x = x + self.drop1(y)
        y = self.norm2(x)
        y = self.cross_attn(y, visual, visual)
        x = x + self.drop2(y)
        return x + self.mlp(self.norm3(x))


class SemanticGuidanceModule(nn.Module):
    def __init__(
        self,
        dim: int,
        num_classes: int,
        num_heads: int | None = None,
        num_layers: int = 2,
        max_len: int = 32,
        drop: float = 0.0,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        num_heads = num_heads or svtrv2_heads(dim)
        self.num_classes = num_classes
        self.max_len = max_len
        self.char_embed = nn.Embedding(num_classes, dim, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.side_embed = nn.Parameter(torch.zeros(2, 1, 1, dim))
        self.layers = nn.ModuleList(
            [
                SemanticGuidanceBlock(dim, num_heads, drop, mlp_ratio)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, num_classes)

    @staticmethod
    def _stream_mask(ids: torch.Tensor, forward: bool) -> torch.Tensor:
        """Attention mask for one context stream.  True == blocked.

        Combines:
          - direction: left stream looks backwards only, right stream
            forwards only;
          - key padding: positions holding pad id 0 carry no context and
            must not be attended to.  Without this the streams would
            spend most of their attention on padding since labels are
            padded to a fixed length (32) but are only ~6 characters.

        The diagonal is always left open, otherwise a query whose entire
        context is padding would have every key masked and softmax would
        produce NaN.
        """
        b, length = ids.shape
        device = ids.device
        ones = torch.ones(length, length, dtype=torch.bool, device=device)
        direction = ones.triu(1) if forward else ones.tril(-1)
        blocked = direction.unsqueeze(0) | ids.eq(0).view(b, 1, length)
        blocked = blocked & ~torch.eye(length, dtype=torch.bool, device=device)
        return blocked.unsqueeze(1)

    def _position_slice(self, length: int, device: torch.device) -> torch.Tensor:
        if length <= self.max_len:
            return self.pos_embed[:, :length]
        extra = torch.zeros(
            1, length - self.max_len, self.pos_embed.size(-1), device=device
        )
        return torch.cat([self.pos_embed, extra], dim=1)

    def forward(
        self, visual: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Visual ``(B, T, D)`` + padded targets ``(B, L)`` -> ``(B, 2, L, C)``."""
        b, length = targets.shape
        if length == 0:
            return visual.new_zeros(b, 2, 0, self.num_classes)

        left_ids = torch.zeros_like(targets)
        left_ids[:, 1:] = targets[:, :-1]
        right_ids = torch.zeros_like(targets)
        right_ids[:, :-1] = targets[:, 1:]

        pos = self._position_slice(length, targets.device)
        left = self.char_embed(left_ids) + pos + self.side_embed[0]
        right = self.char_embed(right_ids) + pos + self.side_embed[1]

        # An anti-causal mask gives the right stream its forward context
        # in place, so no flip is needed and padding stays at the tail
        # where the key-padding mask handles it.
        left_mask = self._stream_mask(left_ids, forward=True)
        right_mask = self._stream_mask(right_ids, forward=False)
        for layer in self.layers:
            left = layer(left, visual, left_mask)
            right = layer(right, visual, right_mask)

        left_logits = self.proj(self.norm(left))
        right_logits = self.proj(self.norm(right))
        return torch.stack([left_logits, right_logits], dim=1)
