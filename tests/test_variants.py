"""Every registered size builds, obeys the paper rules, and accepts every bin."""

from __future__ import annotations

import torch

from svtrv2.config import DEFAULT_MSR_BINS
from svtrv2.models.variants import (
    DEFAULT_VARIANT,
    VARIANTS,
    build_model,
    count_parameters,
    get_variant,
    resolve_model_name,
)


def test_six_registered_sizes():
    assert set(VARIANTS) == {"nano", "small", "base", "medium", "large", "xlarge"}
    assert DEFAULT_VARIANT == "base"


def test_variants_follow_the_paper_rules():
    for name, v in VARIANTS.items():
        # Heads = D_i / 32 means every dim is a multiple of 32.
        assert all(d % 32 == 0 for d in v.dims), (name, v.dims)
        # Three stages, and depths are positive.
        assert len(v.dims) == 3 and len(v.depths) == 3 and all(d >= 1 for d in v.depths)


def test_short_aliases_resolve():
    assert resolve_model_name("n") == "nano"
    assert resolve_model_name("S") == "small"
    assert resolve_model_name("B") == "base"
    assert resolve_model_name("m") == "medium"
    assert resolve_model_name("l") == "large"
    assert resolve_model_name("xl") == "xlarge"


def test_legacy_aliases_resolve():
    # The old (pre-six-sizes) names still find a sensible home.
    assert resolve_model_name("svtrv2-m") == "base"
    assert resolve_model_name("svtrv2-l") == "medium"
    assert resolve_model_name("svtrv2-xl") == "large"


def test_every_variant_builds_and_accepts_every_bin():
    for name in VARIANTS:
        net = build_model(name).eval()
        for b in DEFAULT_MSR_BINS:
            with torch.no_grad():
                out = net(torch.randn(1, 3, int(b["height"]), int(b["width"])))
            assert out.shape[1] == int(b["timesteps"])
            assert out.shape[2] == net.num_classes


def test_count_parameters_separates_inference_from_training():
    net = build_model("base")
    pc = count_parameters(net)
    assert pc["train"] > pc["inference"]
    # SGM is non-trivial: at least a few hundred k of params at base.
    assert pc["train"] - pc["inference"] > 100_000


def test_get_variant_reports_registered_names():
    assert get_variant("base").dims == (96, 192, 384)
