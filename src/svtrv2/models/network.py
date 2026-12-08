"""SVTRv2 network: three stages of mixing blocks, FRM, CTC head, SGM.

Structural invariants the paper is specific about, and which a looser
implementation tends to get wrong:

- A mixing block is **local or global, never both**.  See
  ``svtrv2.models.mixing``.
- Heads = groups = ``D_i / 32``.  Rejecting a mismatched ``heads`` arg
  stops a wrong config from being silently ignored.
- **No positional encoding anywhere**, which is what lets one set of
  weights accept all three MSR canvas sizes.  Positional information
  comes from the grouped convolutions in local mixing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any, Sequence

import torch
import torch.nn as nn

from ..config import BLANK_IDX, NUM_CLASSES
from .blocks import svtrv2_heads
from .frm import FeatureRearrangementModule
from .mixing import SVTRBlock
from .sgm import SemanticGuidanceModule


class SVTRNet(nn.Module):
    """SVTRv2 recognition network for digital-meter OCR."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dims: tuple[int, int, int] = (96, 192, 384),
        depths: tuple[int, int, int] = (3, 6, 3),
        mixers: tuple[tuple[str, ...], ...] | None = None,
        heads: tuple[int, int, int] | None = None,
        drop: float = 0.08,
        drop_path: float = 0.1,
        sgm_layers: int = 2,
        sgm_max_len: int = 32,
        mlp_ratio: float = 4.0,
        blank_bias: float = -2.0,
        **_: Any,
    ) -> None:
        super().__init__()

        derived = tuple(svtrv2_heads(d) for d in dims)
        if heads is not None and tuple(int(h) for h in heads) != derived:
            raise ValueError(
                f"heads {tuple(heads)} must be dims/32 = {derived} "
                "(SVTRv2: heads = groups = D_i / 32)"
            )
        heads = derived

        # Default permutation: stage1 all local, stage2 half local then
        # half global (floor-half), stage3 all global.
        if mixers is None:
            half = depths[1] // 2
            mixers = (
                ("Local",) * depths[0],
                ("Local",) * half + ("Global",) * (depths[1] - half),
                ("Global",) * depths[2],
            )
        if len(mixers) != 3 or any(len(m) != d for m, d in zip(mixers, depths)):
            raise ValueError(
                f"mixers {[len(m) for m in mixers]} must match depths {list(depths)}"
            )

        total_blocks = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path, total_blocks)]

        # Stem: two strided 3x3 convs with BN + GELU (paper Fig. 2).
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, dims[0] // 2, 3, 2, 1, bias=False),
            nn.BatchNorm2d(dims[0] // 2),
            nn.GELU(),
            nn.Conv2d(dims[0] // 2, dims[0], 3, 2, 1, bias=False),
            nn.BatchNorm2d(dims[0]),
            nn.GELU(),
        )

        idx = 0
        self.stage1 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[0],
                    heads[0],
                    mixer=mixers[0][i],
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[0])
            ]
        )
        idx += depths[0]
        # Merge: 3x3 conv then LayerNorm (paper Fig. 2, official sub_norm).
        self.merge1 = nn.Conv2d(dims[0], dims[1], 3, (2, 1), 1)
        self.merge1_norm = nn.LayerNorm(dims[1])
        self.stage2 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[1],
                    heads[1],
                    mixer=mixers[1][i],
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[1])
            ]
        )
        idx += depths[1]
        # Stride 2 in width as well: the paper emits W/4 timesteps (up to
        # 25 chars); meter labels are 5-7, so W/4 ran T/L ~= 10.7 and CTC
        # settled into the all-blank minimum.  W/8 brings T/L to ~5 while
        # staying well above the 2L-1 frames CTC needs to emit repeats.
        self.merge2 = nn.Conv2d(dims[1], dims[2], 3, (1, 2), 1)
        self.merge2_norm = nn.LayerNorm(dims[2])
        self.stage3 = nn.ModuleList(
            [
                SVTRBlock(
                    dims[2],
                    heads[2],
                    mixer=mixers[2][i],
                    mlp_ratio=mlp_ratio,
                    drop=drop,
                    drop_path=dpr[idx + i],
                )
                for i in range(depths[2])
            ]
        )
        self.mixers = mixers
        self.norm = nn.LayerNorm(dims[2])
        self.frm = FeatureRearrangementModule(
            dims[2], heads[2], drop, mlp_ratio=mlp_ratio
        )
        self.head = nn.Linear(dims[2], num_classes)
        self.sgm = SemanticGuidanceModule(
            dims[2],
            num_classes,
            heads[2],
            num_layers=sgm_layers,
            max_len=sgm_max_len,
            drop=drop,
            mlp_ratio=mlp_ratio,
        )
        self.feature_dim = dims[2]
        self.num_classes = num_classes
        self.blank_bias = blank_bias
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

        nn.init.trunc_normal_(self.frm.select_token, std=0.02)
        nn.init.trunc_normal_(self.sgm.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.sgm.side_embed, std=0.02)
        if self.head.bias is not None:
            with torch.no_grad():
                self.head.bias.zero_()
                self.head.bias[0] = self.blank_bias

    @staticmethod
    def _to_2d(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, c = x.shape
        return x.transpose(1, 2).contiguous().view(b, c, h, w)

    @staticmethod
    def _run_stage(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        seq = x.flatten(2).transpose(1, 2)
        for block in blocks:
            seq = block(seq, (h, w))
        return SVTRNet._to_2d(seq, h, w)

    @staticmethod
    def _apply_norm_2d(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        seq = norm(x.flatten(2).transpose(1, 2))
        return SVTRNet._to_2d(seq, h, w)

    def forward_feature_map(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x = self._run_stage(self.stage1, x)
        x = self._apply_norm_2d(self.merge1_norm, self.merge1(x))
        x = self._run_stage(self.stage2, x)
        x = self._apply_norm_2d(self.merge2_norm, self.merge2(x))
        x = self._run_stage(self.stage3, x)
        h, w = x.shape[2], x.shape[3]
        seq = self.norm(x.flatten(2).transpose(1, 2))
        return self._to_2d(seq, h, w)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.frm(self.forward_feature_map(x))

    def forward_sgm(
        self, features: torch.Tensor, padded_targets: torch.Tensor
    ) -> torch.Tensor:
        return self.sgm(features, padded_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        # fp32 head: keeps CTC log-probs numerically stable under AMP.
        return self.head(features.float()).float().log_softmax(dim=2)


@dataclass(frozen=True)
class SVTRv2Config:
    """Declarative form of the network.

    ``mixers`` is the paper's flat ``[L]_m[G]_n`` permutation over all
    blocks; the network wants it grouped per stage, and ``to_kwargs``
    does that split against ``depths`` so the two cannot drift apart.
    """

    model_name: str = "svtrv2-base"
    num_classes: int = NUM_CLASSES
    blank_idx: int = BLANK_IDX
    dims: tuple[int, ...] = (96, 192, 384)
    depths: tuple[int, ...] = (3, 6, 3)
    mixers: Sequence[str] | None = None
    heads: Sequence[int] | None = None
    drop: float = 0.05
    drop_path: float = 0.08
    mlp_ratio: float = 4.0
    sgm_layers: int = 2
    sgm_max_len: int = 32
    blank_bias: float = -2.0

    def to_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = dict(
            num_classes=self.num_classes,
            dims=tuple(self.dims),
            depths=tuple(self.depths),
            drop=self.drop,
            drop_path=self.drop_path,
            mlp_ratio=self.mlp_ratio,
            sgm_layers=self.sgm_layers,
            sgm_max_len=self.sgm_max_len,
            blank_bias=self.blank_bias,
        )
        if self.mixers is not None:
            kw["mixers"] = _group_mixers(self.mixers, self.depths)
        if self.heads is not None:
            kw["heads"] = tuple(self.heads)
        return kw

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _group_mixers(
    mixers: Sequence[str], depths: Sequence[int]
) -> tuple[tuple[str, ...], ...]:
    """``['L', 'L', 'G', ...]`` over all blocks -> one tuple per stage.

    Accepts the single-letter form the YAML configs use as well as the
    explicit ``'Local'``/``'Global'`` names, and fails loudly on a length
    mismatch rather than silently truncating a stage.
    """
    full = {"L": "Local", "G": "Global", "Local": "Local", "Global": "Global"}
    try:
        names = [full[str(m)] for m in mixers]
    except KeyError as exc:
        raise ValueError(
            f"unknown mixer {exc.args[0]!r}; expected L/G or Local/Global"
        ) from exc
    if len(names) != sum(depths):
        raise ValueError(
            f"{len(names)} mixers for {sum(depths)} blocks (depths={list(depths)})"
        )
    out, i = [], 0
    for d in depths:
        out.append(tuple(names[i : i + d]))
        i += d
    return tuple(out)


def SVTRv2Net(config: SVTRv2Config | None = None, **kwargs: Any) -> SVTRNet:
    """Build an ``SVTRNet`` from an ``SVTRv2Config`` or from its fields."""
    if config is None:
        known = {f.name for f in fields(SVTRv2Config)}
        config = SVTRv2Config(**{k: v for k, v in kwargs.items() if k in known})
    return SVTRNet(**config.to_kwargs())
