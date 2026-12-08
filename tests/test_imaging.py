"""Image pre-processing and augmentations."""

from __future__ import annotations

import numpy as np

from svtrv2.config import DEFAULT_MSR_BINS, select_msr_bin
from svtrv2.imaging.augment import (
    DEAD_RANGE,
    backlight_bloom,
    band_range,
    glare,
    keep_legible,
    moire,
    segment_fade,
    viewing_angle_washout,
)
from svtrv2.imaging.jitter import detector_jitter
from svtrv2.imaging.transforms import MSRTransform, fit_pad


def _label_strip(h: int = 96, w: int = 320) -> np.ndarray:
    """A legible synthetic register."""
    img = np.full((h, w, 3), 220, dtype=np.uint8)
    for x in range(10, w - 10, 20):
        img[20 : h - 20, x : x + 6] = 30
    return img


def test_fit_pad_shapes_and_pad_modes():
    img = _label_strip(60, 240)
    out = fit_pad(img, target_h=96, target_w=304, pad_mode="edge")
    assert out.shape == (96, 304, 3)
    out_black = fit_pad(img, target_h=96, target_w=304, pad_mode="black")
    assert out_black.shape == (96, 304, 3)


def test_display_augmentations_are_shape_and_dtype_preserving():
    img = _label_strip()
    for fn in (glare, viewing_angle_washout, backlight_bloom, segment_fade, moire):
        out = fn(img)
        assert out.shape == img.shape and out.dtype == img.dtype


def test_segment_fade_never_erases_a_segment():
    img = _label_strip()
    before = band_range(img)
    for _ in range(20):
        out = segment_fade(img)
        assert band_range(out) >= DEAD_RANGE


def test_keep_legible_blends_back_a_destructive_augmentation():
    img = _label_strip()
    killed = img.copy()
    killed[:, 100:160] = 128  # flattens a band
    out = keep_legible(img, killed)
    assert band_range(out) >= DEAD_RANGE


def test_detector_jitter_preserves_shape_contract():
    img = _label_strip()
    out = detector_jitter(img, grow_max=0.10, shrink_max=0.03, shift_max=0.04)
    assert out.ndim == 3 and out.shape[2] == 3


def test_msr_transform_routes_by_aspect_ratio():
    tf = MSRTransform(bins=DEFAULT_MSR_BINS, training=False, aug_level="none")
    tall = _label_strip(h=200, w=240)
    wide = _label_strip(h=96, w=400)
    assert tf.bin_for(tall)["name"] == "short"
    assert tf.bin_for(wide)["name"] == "long"


def test_select_msr_bin_is_contiguous():
    bins = list(DEFAULT_MSR_BINS)
    seen = set()
    for ar_times100 in range(1, 500):
        seen.add(select_msr_bin(100, ar_times100, bins)["name"])
    assert seen == {b["name"] for b in bins}
