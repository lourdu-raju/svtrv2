"""SVTRv2 network, mixing blocks, feature rearrangement, semantic guidance.

Two naming conventions are exported on purpose: ``SVTRv2Net`` /
``SVTRv2Config`` are the public, configuration-first API; ``SVTRNet`` is
the underlying ``nn.Module`` the config builds.
"""

from .network import SVTRNet, SVTRv2Config, SVTRv2Net
from .variants import (
    DEFAULT_VARIANT,
    VARIANTS,
    Variant,
    build_model,
    count_parameters,
    get_variant,
    model_config,
    resolve_model_name,
    variant_name,
)

__all__ = [
    "DEFAULT_VARIANT",
    "SVTRNet",
    "SVTRv2Config",
    "SVTRv2Net",
    "VARIANTS",
    "Variant",
    "build_model",
    "count_parameters",
    "get_variant",
    "model_config",
    "resolve_model_name",
    "variant_name",
]
