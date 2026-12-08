"""MSR fit-pad, pipeline builders, and the inference-side MSR callable.

``fit_pad`` preserves aspect ratio and centres the result on a padded
canvas.  Padding defaults to edge replication (not black) because a
digital register sits on light LCD glass or in a dark LED window, and a
hard black border against light glass reads like an extra stroke.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

import cv2
import numpy as np

from ..config import select_msr_bin
from .augment import (
    backlight_bloom,
    glare,
    moire,
    segment_fade,
    viewing_angle_washout,
)
from .jitter import detector_jitter

_PAD_MODES = {
    "edge": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT_101,
    "black": cv2.BORDER_CONSTANT,
}


def require_rgb(image: np.ndarray, where: str) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"{where}: expected a 3-channel RGB image, got shape {image.shape}. "
            "This engine is RGB-only end to end."
        )
    return image


# --------------------------------------------------------------- resize / pad


def fit_pad(
    image: np.ndarray,
    target_h: int = 96,
    target_w: int = 304,
    pad_mode: str = "edge",
    **_,
) -> np.ndarray:
    """Aspect-preserving resize onto a padded canvas, centred."""
    require_rgb(image, "fit_pad")
    h, w = image.shape[:2]
    s = min(target_h / max(h, 1), target_w / max(w, 1))
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)

    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    return cv2.copyMakeBorder(
        resized,
        top,
        target_h - nh - top,
        left,
        target_w - nw - left,
        _PAD_MODES.get(pad_mode, cv2.BORDER_REPLICATE),
        value=0,
    )


def _safe(make):
    """Albumentations renames arguments between majors; skip an op rather
    than crashing the whole pipeline on a version we did not pin."""
    try:
        return make()
    except Exception:
        return None


def _gauss_noise():
    """Version-safe GaussNoise: albumentations >= 2.0 renamed ``var_limit``
    (absolute pixel range) to ``std_range`` (fraction of 255)."""
    import albumentations as A

    major = (
        int(A.__version__.split(".")[0])
        if getattr(A, "__version__", "2") != "unknown"
        else 2
    )
    if major >= 2:
        return A.GaussNoise(std_range=(0.02, 0.10), p=0.25)
    return A.GaussNoise(var_limit=(5.0, 25.0), p=0.25)


def build_transforms(
    img_h: int,
    img_w: int,
    training: bool = True,
    aug_level: str = "digital",
    pad_mode: str = "edge",
    crop_jitter: float = 0.0,
):
    """One Albumentations pipeline.  Never flips -- digit orientation is fixed."""
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    ops = []
    # Before fit_pad, because it re-frames the *raw* crop.
    if training and aug_level != "none" and crop_jitter > 0:
        jitter = _safe(
            lambda: A.Lambda(
                image=partial(
                    detector_jitter,
                    grow_max=crop_jitter,
                    shrink_max=crop_jitter / 3.0,
                    shift_max=crop_jitter * 0.4,
                ),
                name="detector_jitter",
                p=0.5,
            )
        )
        if jitter is not None:
            ops.append(jitter)

    ops.append(
        A.Lambda(
            image=partial(fit_pad, target_h=img_h, target_w=img_w, pad_mode=pad_mode),
            name="fit_pad",
        )
    )

    if training and aug_level != "none":
        # One display effect per sample: stacking glare on top of washout on
        # top of bloom produces images no camera would ever produce.
        display = [
            _safe(lambda: A.Lambda(image=glare, name="glare", p=1.0)),
            _safe(
                lambda: A.Lambda(image=viewing_angle_washout, name="washout", p=1.0)
            ),
            _safe(lambda: A.Lambda(image=backlight_bloom, name="bloom", p=1.0)),
            _safe(lambda: A.Lambda(image=segment_fade, name="segment_fade", p=1.0)),
            _safe(lambda: A.Lambda(image=moire, name="moire", p=1.0)),
        ]
        display = [d for d in display if d is not None]
        if display:
            ops.append(A.OneOf(display, p=0.65))

        candidates = [
            lambda: A.Affine(
                scale=(0.92, 1.08),
                rotate=(-4, 4),
                shear=(-3, 3),
                translate_percent=(-0.03, 0.03),
                border_mode=cv2.BORDER_REPLICATE,
                p=0.4,
            ),
            lambda: A.Perspective(
                scale=(0.02, 0.05),
                keep_size=True,
                border_mode=cv2.BORDER_REPLICATE,
                p=0.25,
            ),
            lambda: A.RandomBrightnessContrast(
                brightness_limit=0.35, contrast_limit=0.35, p=0.6
            ),
            lambda: A.RandomGamma(gamma_limit=(65, 145), p=0.3),
            lambda: A.OneOf(
                [
                    A.MotionBlur(blur_limit=(3, 7)),
                    A.GaussianBlur(blur_limit=(3, 7)),
                    A.Defocus(radius=(1, 3)),
                ],
                p=0.3,
            ),
            _gauss_noise,
            lambda: A.ImageCompression(quality_range=(45, 92), p=0.25),
        ]
        if aug_level == "light":
            candidates = candidates[:4]
        ops.extend([t for t in (_safe(c) for c in candidates) if t is not None])

    ops.extend(
        [A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)), ToTensorV2()]
    )
    return A.Compose(ops)


def build_msr_transforms(
    bins: Sequence[Mapping[str, Any]],
    training: bool = True,
    aug_level: str = "digital",
    pad_mode: str = "edge",
    crop_jitter: float = 0.0,
) -> dict[str, Any]:
    """One Albumentations pipeline per MSR bin, keyed by bin name."""
    return {
        str(b["name"]): build_transforms(
            int(b["height"]),
            int(b["width"]),
            training=training,
            aug_level=aug_level,
            pad_mode=pad_mode,
            crop_jitter=crop_jitter,
        )
        for b in bins
    }


class MSRTransform:
    """Callable transform that picks the bin from the raw image aspect ratio.

    Carries the bin table that was active when it was built, so inference
    through a dataset trained on a different canvas set stays consistent
    with the weights.
    """

    def __init__(
        self,
        bins: Sequence[Mapping[str, Any]],
        training: bool = False,
        aug_level: str = "none",
        pad_mode: str = "edge",
        crop_jitter: float = 0.0,
    ) -> None:
        self.bins = tuple(dict(b) for b in bins)
        self.transforms = build_msr_transforms(
            self.bins,
            training=training,
            aug_level=aug_level,
            pad_mode=pad_mode,
            crop_jitter=crop_jitter,
        )

    def __call__(self, *, image: np.ndarray):
        require_rgb(image, "MSRTransform")
        b = select_msr_bin(image.shape[0], image.shape[1], self.bins)
        return self.transforms[str(b["name"])](image=image)

    def bin_for(self, image: np.ndarray) -> dict[str, Any]:
        """The bin a raw ``(h, w)`` image would route to."""
        return select_msr_bin(image.shape[0], image.shape[1], self.bins)
