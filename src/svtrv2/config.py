"""Charset, MSR canvas geometry and the validated training recipe.

The defaults train a ``base`` model on the shipped h96 canvas set, the
geometry fitted to production detector crops rather than estimated from
digit counts.  Use ``load_config`` (the one place external YAML enters the
engine) for any override that might come from a file.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

# --------------------------------------------------------------- vocabulary

# 10 digits + '.'.  Index 0 is the CTC blank, characters occupy 1..11.
CHARSET: str = "0123456789."
BLANK_IDX: int = 0
NUM_CLASSES: int = len(CHARSET) + 1  # 12

# The backbone reduces width by 8 (patch_embed /4, merge2 /2); every canvas
# width must be a multiple of this stride or the CTC input length disagrees
# with what the backbone emits.
WIDTH_STRIDE: int = 8

# Registered sizes; widths and depths live in ``svtrv2.models.variants``.
MODEL_NAMES: tuple[str, ...] = ("nano", "small", "base", "medium", "large", "xlarge")

Bins = tuple[dict[str, Any], ...]

# Three canvases cover the aspect ratios of typical digital-meter crops.
# Height 96 keeps the thin gaps between segments resolvable; edges 2.5 / 3.1
# are fitted to measured production-crop percentiles (p10=2.19, p50=2.80,
# p90=3.35).  The paper's h64 / 3.5 / 5.0 defaults put 96% of traffic in
# ``short`` on this domain.
DEFAULT_MSR_BINS: Bins = (
    dict(name="short", min_ar=0.0, max_ar=2.5, height=96, width=240, feature_h=12, timesteps=30),
    dict(name="medium", min_ar=2.5, max_ar=3.1, height=96, width=304, feature_h=12, timesteps=38),
    dict(
        name="long",
        min_ar=3.1,
        max_ar=float("inf"),
        height=96,
        width=408,
        feature_h=12,
        timesteps=51,
    ),
)


def validate_bins(bins: Sequence[Mapping[str, Any]]) -> Bins:
    """Return ``bins`` as a tuple of dicts, raising on any silent failure.

    Rejects a gap or overlap between bin edges (an aspect ratio lands in no
    bin, or in two), and a width whose ``// 8`` disagrees with the declared
    timesteps (CTC input lengths would then not match what the backbone emits).
    """
    b = tuple(dict(x) for x in bins)
    if not b:
        raise ValueError("at least one MSR bin is required")
    required = {"name", "min_ar", "max_ar", "height", "width", "feature_h", "timesteps"}
    names: set[str] = set()
    for item in b:
        if missing := required - item.keys():
            raise ValueError(f"MSR bin is missing fields: {sorted(missing)}")
        if item["max_ar"] is None:
            item["max_ar"] = float("inf")
        name = item["name"]
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or Path(name).name != name
            or name in {".", ".."}
        ):
            raise ValueError(f"MSR bin names must be unique file-safe names: {name!r}")
        names.add(name)
        for key in ("height", "width", "feature_h", "timesteps"):
            if isinstance(item[key], bool) or not isinstance(item[key], int) or item[key] < 1:
                raise ValueError(f"bin {name}: {key} must be a positive integer")
        if item["height"] > 256 or item["width"] > 2048:
            raise ValueError(f"bin {name}: supported canvas limit is 256 high and 2048 wide")
        if item["height"] % 8 or item["feature_h"] != item["height"] // 8:
            raise ValueError(
                f"bin {name}: height must be divisible by 8 and feature_h must equal height//8"
            )
        lo, hi = item["min_ar"], item["max_ar"]
        if (
            not isinstance(lo, (int, float))
            or not isinstance(hi, (int, float))
            or not math.isfinite(lo)
            or lo < 0
            or math.isnan(hi)
            or hi <= lo
        ):
            raise ValueError(f"bin {name}: aspect-ratio edges must be increasing and non-negative")
    if b[0]["min_ar"] != 0.0:
        raise ValueError(f"first bin must start at 0.0, got {b[0]['min_ar']}")
    if b[-1]["max_ar"] != float("inf"):
        raise ValueError("last bin must be unbounded (max_ar=inf)")
    for lo, hi in zip(b, b[1:], strict=False):
        if lo["max_ar"] != hi["min_ar"]:
            raise ValueError(
                f"bin edge gap: {lo['name']} ends {lo['max_ar']}, "
                f"{hi['name']} starts {hi['min_ar']}"
            )
    for x in b:
        if int(x["width"]) % WIDTH_STRIDE:
            raise ValueError(
                f"bin {x['name']}: width {x['width']} is not a multiple of {WIDTH_STRIDE}"
            )
        if int(x["timesteps"]) != int(x["width"]) // WIDTH_STRIDE:
            raise ValueError(
                f"bin {x['name']}: timesteps {x['timesteps']} != "
                f"width//{WIDTH_STRIDE} ({int(x['width']) // WIDTH_STRIDE})"
            )
    return b


def make_msr_bins(
    height: int = 96,
    edges: Sequence[float] = (2.5, 3.1),
    cap_ar: float | None = None,
    names: Sequence[str] | None = None,
) -> Bins:
    """Bin set from a canvas height and aspect-ratio edges.

    Each canvas width is the bin's upper aspect ratio times the height,
    snapped up to a multiple of 8.  The unbounded last bin uses ``cap_ar``
    (default: a quarter above the last edge) so the tail does not resolve
    onto a canvas that is mostly padding.
    """
    edges = list(edges)
    if height <= 0 or height % 8:
        raise ValueError("height must be positive and divisible by 8")
    if any(not math.isfinite(e) or e <= 0 for e in edges) or edges != sorted(set(edges)):
        raise ValueError("edges must be finite, positive, and strictly increasing")
    cap = float(cap_ar) if cap_ar is not None else (edges[-1] * 1.25 if edges else 4.0)
    if not math.isfinite(cap) or cap <= (edges[-1] if edges else 0):
        raise ValueError("cap_ar must be finite and exceed the last edge")
    if names is not None and len(names) != len(edges) + 1:
        raise ValueError("names must contain one name per bin")
    uppers, lowers = edges + [cap], [0.0] + edges
    if names is None:
        names = (
            ["short", "medium", "long", "xlong", "xxlong"][: len(uppers)]
            if len(uppers) <= 5
            else [f"b{i}" for i in range(len(uppers))]
        )
    out: list[dict[str, Any]] = []
    for i, (lo, up) in enumerate(zip(lowers, uppers, strict=True)):
        width = int(-(-(up * height) // WIDTH_STRIDE) * WIDTH_STRIDE)
        out.append(
            dict(
                name=str(names[i]),
                min_ar=float(lo),
                max_ar=float("inf") if i == len(uppers) - 1 else float(edges[i]),
                height=int(height),
                width=width,
                feature_h=int(height) // 8,
                timesteps=width // WIDTH_STRIDE,
            )
        )
    return validate_bins(out)


def select_msr_bin(height: int, width: int, bins: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The bin a crop of ``height x width`` is read on (by raw aspect ratio)."""
    ar = width / max(height, 1)
    for b in bins:
        if ar < b["max_ar"]:
            return dict(b)
    return dict(bins[-1])


# ------------------------------------------------------------ training recipe


@dataclass(frozen=True)
class TrainingConfig:
    """Typed training recipe; serialized as plain data in checkpoints.

    Use ``from_dict`` or ``load_config`` at application boundaries to
    validate external values.  ``to_dict`` always returns independent nested
    containers.
    """

    model: str = "base"
    msr_bins: list[dict[str, Any]] = field(
        default_factory=lambda: [dict(b) for b in DEFAULT_MSR_BINS]
    )
    pad_mode: str = "edge"
    aug_level: str = "digital"
    crop_jitter: float = 0.10

    # schedule
    epochs: int = 150
    batch: int = 256
    accum_steps: int = 1
    lr: float = 3e-4
    min_lr: float = 1e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 3
    patience: int = 60
    grad_clip: float = 5.0

    # compute
    amp: bool = True
    amp_dtype: str = "bf16"
    compile: bool = True
    channels_last: bool = False
    workers: int = 8
    prefetch_factor: int = 2
    pin_memory: bool = True
    seed: int = 42

    # EMA
    ema_decay: float = 0.9999
    eval_ema: bool = True

    # splits
    split: tuple[float, float, float] | list[float] = (0.9, 0.05, 0.05)
    group_split: bool = True

    # loss schedule (SVTRv2 two-phase recipe)
    ctc_weight: float = 1.0
    align_weight: float = 0.5
    align_warmup_epochs: int = 40
    align_content_only: bool = False
    sgm_weight: float = 1.0
    sgm_start_epoch: int = 5
    sgm_warmup_epochs: int = 10
    blank_bias: float = -2.0

    # resume / finetune
    init_ckpt: str | None = None
    resume: bool = False
    finetune: bool = False
    keep_active_bins: bool = False
    trusted_legacy: bool = False
    resume_reset_patience: bool = False

    # memory preflight
    gpu_safe_fraction: float = 0.85
    gpu_budget_gib: int = 48
    gpu_margin: float = 1.15
    allow_busy_gpu: bool = False

    # subsampling (for sweeps)
    max_train_samples: int | None = None
    max_val_samples: int | None = None

    device: str = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "msr_bins", list(validate_bins(self.msr_bins)))
        validate_recipe(self.to_dict())

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> TrainingConfig:
        if not isinstance(values, Mapping) or any(not isinstance(key, str) for key in values):
            raise ValueError("Recipe must be a mapping with string keys")
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**deepcopy(dict(values)))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_recipe(cfg: Mapping[str, Any]) -> None:
    """Reject inconsistent recipes before constructing models or loaders."""
    positive_ints = ("epochs", "batch", "accum_steps", "patience", "prefetch_factor")
    nonnegative_ints = (
        "workers",
        "seed",
        "warmup_epochs",
        "align_warmup_epochs",
        "sgm_start_epoch",
        "sgm_warmup_epochs",
    )
    for key in positive_ints + nonnegative_ints:
        value = cfg[key]
        minimum = 1 if key in positive_ints else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("lr", "grad_clip", "gpu_margin"):
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in (
        "min_lr",
        "weight_decay",
        "crop_jitter",
        "ctc_weight",
        "align_weight",
        "sgm_weight",
    ):
        v = cfg[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{key} must be finite and non-negative")
    if cfg["model"] not in MODEL_NAMES:
        raise ValueError(f"model must be one of {', '.join(MODEL_NAMES)}; got {cfg['model']!r}")
    if cfg["seed"] >= 2**32:
        raise ValueError("seed must be less than 2**32")
    if not isinstance(cfg["device"], str) or not re.fullmatch(
        r"auto|cpu|cuda(?::[0-9]+)?", cfg["device"]
    ):
        raise ValueError("device must be auto, cpu, cuda, or cuda:N")
    if cfg["min_lr"] > cfg["lr"]:
        raise ValueError("min_lr cannot exceed lr")
    for key in ("ema_decay", "gpu_safe_fraction"):
        if not isinstance(cfg[key], (int, float)) or not 0 <= cfg[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    for key in (
        "amp",
        "compile",
        "channels_last",
        "eval_ema",
        "group_split",
        "allow_busy_gpu",
        "pin_memory",
        "align_content_only",
        "finetune",
        "resume",
        "trusted_legacy",
        "keep_active_bins",
        "resume_reset_patience",
    ):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a boolean")
    ratios = cfg["split"]
    if (
        not isinstance(ratios, (list, tuple))
        or len(ratios) != 3
        or any(not isinstance(r, (int, float)) or not math.isfinite(r) or r < 0 for r in ratios)
        or not math.isclose(sum(ratios), 1.0, abs_tol=1e-8)
    ):
        raise ValueError("split must contain three non-negative ratios summing to 1")
    if ratios[0] <= 0 or ratios[1] <= 0:
        raise ValueError("training and validation split ratios must be positive")
    if cfg["amp_dtype"] not in {"bf16", "fp16"}:
        raise ValueError("amp_dtype must be bf16 or fp16")
    if cfg["pad_mode"] not in {"edge", "black", "reflect"}:
        raise ValueError("pad_mode must be edge, black, or reflect")
    if cfg["aug_level"] not in {"digital", "light", "none"}:
        raise ValueError("aug_level must be digital, light, or none")
    if not isinstance(cfg["blank_bias"], (int, float)) or not math.isfinite(cfg["blank_bias"]):
        raise ValueError("blank_bias must be finite")
    if (
        not isinstance(cfg["gpu_budget_gib"], (int, float))
        or not math.isfinite(cfg["gpu_budget_gib"])
        or cfg["gpu_budget_gib"] <= 0
    ):
        raise ValueError("gpu_budget_gib must be positive")
    for key in ("max_train_samples", "max_val_samples"):
        v = cfg[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v <= 0):
            raise ValueError(f"{key} must be a positive integer or null")
    validate_bins(cfg["msr_bins"])


DEFAULTS: dict[str, Any] = TrainingConfig().to_dict()


def load_config(path: str | None = None, **overrides: Any) -> dict[str, Any]:
    """DEFAULTS <- YAML <- explicit overrides; None values ignored.

    The YAML loader rejects duplicate keys and non-string keys, and refuses
    files over 1 MiB, so a malformed config fails loudly rather than
    silently importing partial fields.
    """
    cfg = TrainingConfig().to_dict()
    if path:
        import yaml

        config_path = Path(path).expanduser()
        if config_path.stat().st_size > 1024 * 1024:
            raise ValueError("Configuration YAML exceeds the 1 MiB limit")

        class UniqueSafeLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                if any(
                    not isinstance(key, yaml.ScalarNode) or key.tag != "tag:yaml.org,2002:str"
                    for key, _ in node.value
                ):
                    raise ValueError("YAML configuration keys must be strings")
                keys = [key.value for key, _ in node.value]
                if len(keys) != len(set(keys)):
                    raise ValueError("Duplicate YAML configuration keys are not allowed")
                return super().construct_mapping(node, deep=deep)

        with config_path.open(encoding="utf-8") as handle:
            loader = UniqueSafeLoader(handle)
            try:
                values = loader.get_single_data()
            except yaml.YAMLError as error:
                raise ValueError(f"Invalid configuration YAML: {error}") from error
            finally:
                loader.dispose()
        if values is None:
            values = {}
        if not isinstance(values, dict):
            raise ValueError("Training YAML must contain a mapping of configuration keys")
        if values.get("trusted_legacy"):
            raise ValueError(
                "Legacy checkpoint trust must be passed explicitly through the API/CLI"
            )
        cfg.update({k: v for k, v in values.items() if v is not None})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    validated = TrainingConfig.from_dict(cfg).to_dict()
    validated["msr_bins"] = list(validate_bins(validated["msr_bins"]))
    return validated
