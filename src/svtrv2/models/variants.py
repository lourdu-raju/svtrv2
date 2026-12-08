"""The six SVTRv2 sizes.

Every size is the same network -- three mixing stages, feature
rearrangement, CTC head, training-only semantic guidance -- at a different
width and depth.  ``base`` is the reference size.

The paper publishes three recipes (T / S / B); the six here keep every
structural rule the paper sets (heads = D_i / 32, local blocks first,
global last, stage 2 as the crossover) and only scale width and depth.
Dims are multiples of 32 so the head-count rule is satisfied in every
stage.

Parameter counts are reported at build time (``count_parameters``) rather
than baked here, so a config change is visible immediately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config import NUM_CLASSES
from .network import SVTRNet, SVTRv2Config


@dataclass(frozen=True)
class Variant:
    name: str
    dims: tuple[int, int, int]
    depths: tuple[int, int, int]
    drop_path: float
    drop: float
    summary: str


VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in (
        Variant(
            "nano",
            (64, 128, 192),
            (2, 3, 2),
            0.02,
            0.02,
            "Smallest; embedded CPUs and very high throughput",
        ),
        Variant(
            "small",
            (64, 128, 256),
            (3, 6, 3),
            0.05,
            0.05,
            "CPU serving with most of the base capacity",
        ),
        Variant(
            "base",
            (96, 192, 384),
            (3, 6, 3),
            0.08,
            0.05,
            "Reference size; balanced accuracy and speed",
        ),
        Variant(
            "medium",
            (128, 256, 384),
            (3, 6, 6),
            0.10,
            0.08,
            "Deeper final stage for larger datasets",
        ),
        Variant(
            "large",
            (128, 256, 512),
            (6, 6, 6),
            0.12,
            0.08,
            "Wide and deep; GPU training and serving",
        ),
        Variant(
            "xlarge",
            (160, 320, 640),
            (6, 8, 6),
            0.15,
            0.10,
            "Largest; needs a large, clean dataset to pay off",
        ),
    )
}
DEFAULT_VARIANT = "base"

# Short aliases so ``--model n`` works for the common sizes.
_ALIASES: dict[str, str] = {
    "n": "nano",
    "s": "small",
    "b": "base",
    "m": "medium",
    "l": "large",
    "xl": "xlarge",
    # Legacy names from the paper-named earlier variants.
    "svtrv2-s": "small",
    "svtrv2-m": "base",
    "svtrv2-l": "medium",
    "svtrv2-xl": "large",
}


def get_variant(name: str) -> Variant:
    """The registered size called ``name``; raises with the valid names otherwise."""
    canonical = resolve_model_name(name)
    if canonical not in VARIANTS:
        raise ValueError(
            f"model must be one of {', '.join(VARIANTS)}; got {name!r}"
        )
    return VARIANTS[canonical]


def resolve_model_name(name: str) -> str:
    """Accept short aliases and legacy names; otherwise return lower-cased input."""
    lowered = str(name).lower()
    return _ALIASES.get(lowered, lowered)


def variant_name(dims: Any, depths: Any) -> str:
    """The registered name for a width/depth pair, or ``'custom'``."""
    key = (tuple(int(d) for d in dims), tuple(int(d) for d in depths))
    for v in VARIANTS.values():
        if (v.dims, v.depths) == key:
            return v.name
    return "custom"


def model_config(name: str = DEFAULT_VARIANT, **overrides: Any) -> SVTRv2Config:
    """Declarative ``SVTRv2Config`` for a registered size."""
    v = get_variant(name)
    if "dims" in overrides or "depths" in overrides:
        raise ValueError(
            "dims and depths come from the variant; construct SVTRv2Config directly for a custom size"
        )
    overrides.setdefault("drop_path", v.drop_path)
    overrides.setdefault("drop", v.drop)
    overrides.setdefault("num_classes", NUM_CLASSES)
    overrides.setdefault("model_name", f"svtrv2-{v.name}")
    return SVTRv2Config(dims=v.dims, depths=v.depths, **overrides)


def build_model(name: str = DEFAULT_VARIANT, **overrides: Any) -> SVTRNet:
    """A freshly initialised network of a registered size."""
    cfg = model_config(name, **overrides)
    return SVTRNet(**cfg.to_kwargs())


def count_parameters(net: SVTRNet) -> dict[str, int]:
    """Parameters held while training and those an exported model keeps.

    The semantic guidance module is train-only (``forward`` never calls
    it), so inference parameters exclude the ``sgm.*`` subtree.
    """
    total = sum(p.numel() for p in net.parameters())
    sgm = sum(p.numel() for n, p in net.named_parameters() if n.startswith("sgm."))
    return {"train": total, "inference": total - sgm}
