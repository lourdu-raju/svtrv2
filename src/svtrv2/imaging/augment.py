"""Display-specific augmentations for digital-meter capture.

Derived from documented failure modes for seven-segment LCD/LED capture
-- specular reflection off the enclosure, contrast collapse at oblique
angles, segment bleeding, non-uniform illumination, lens blur, auto-
exposure swing, day-vs-night -- rather than from a generic image-
classifier recipe.

**The rule**: augmentation attenuates, it never erases.  A label asserting
a digit the image no longer contains trains the model to hallucinate.
``segment_fade`` honours this by construction; ``glare`` and
``viewing_angle_washout`` cannot (their effect depends on the input), so
``keep_legible`` blends the output back until every digit group is still
readable.
"""

from __future__ import annotations

import random

import cv2
import numpy as np

# Below this, a crop's digits are graded unreadable.  The same number is
# the right floor for augmentation: an augmented sample that would be
# quarantined is a sample whose label asserts digits the image no longer
# shows.
DEAD_RANGE: float = 30.0


def band_range(image: np.ndarray, nx: int = 6) -> float:
    """Lowest robust dynamic range over ``nx`` horizontal bands (~one digit group).

    A global range statistic misses the failure that matters: a glare
    hotspot can wipe out two digits while the untouched rest of the
    register keeps the global spread wide.  Scoring the worst band catches
    that.
    """
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    step = max(1, grey.shape[1] // nx)
    bands = (grey[:, i * step : (i + 1) * step] for i in range(nx))
    return min(
        float(np.percentile(b, 98) - np.percentile(b, 2))
        for b in bands
        if b.size
    )


def keep_legible(
    original: np.ndarray,
    augmented: np.ndarray,
    floor: float = DEAD_RANGE,
) -> np.ndarray:
    """Blend ``augmented`` back toward ``original`` until every band clears ``floor``.

    A sample already below ``floor`` before augmentation passes through
    unchanged -- that one is the dataset's problem, and clamping it here
    would silently disable the augmentation for the hardest inputs.
    """
    if band_range(original) < floor:
        return augmented
    for alpha in (1.0, 0.6, 0.3):
        blended = (
            augmented
            if alpha == 1.0
            else cv2.addWeighted(augmented, alpha, original, 1.0 - alpha, 0.0)
        )
        if band_range(blended) >= floor:
            return blended
    return original


def glare(image: np.ndarray, **_) -> np.ndarray:
    """Specular hotspot from the meter's transparent cover.

    A reflection does not just brighten pixels -- it saturates, destroying
    the contrast between lit and unlit segments underneath.  The hotspot
    is sized to the headroom actually above the panel, so a bright LCD
    glares gently and a dim display glares hard (which is what a camera
    does).
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)

    # p90 approximates the panel level; the gap above it is the headroom.
    headroom = max(20.0, 255.0 - float(np.percentile(out, 90)))

    for _ in range(random.randint(1, 2)):
        cx, cy = random.uniform(0.1, 0.9) * w, random.uniform(0.1, 0.9) * h
        # Wide and shallow: cover reflections streak along the glass.
        ax = random.uniform(0.08, 0.26) * w
        ay = random.uniform(0.25, 0.90) * h
        ang = random.uniform(-25, 25)

        mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(mask, (int(cx), int(cy)), (int(ax), int(ay)), ang, 0, 360, 1.0, -1)
        blur_k = max(3, (int(min(ax, ay)) // 2) * 2 + 1)
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0)
        out += mask[..., None] * headroom * random.uniform(0.55, 1.0)

    return keep_legible(image, np.clip(out, 0, 255).astype(np.uint8))


def segment_fade(image: np.ndarray, **_) -> np.ndarray:
    """Attenuate a segment-shaped bar toward the local background.

    Simulates an aging LCD or a weak drive voltage, where a segment is
    present but faint.  It never erases: ``alpha`` stays below 1 so the
    stroke survives at reduced contrast and the label remains true.
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)

    for _ in range(random.randint(1, 3)):
        horizontal = random.random() < 0.5
        if horizontal:
            bh = max(2, int(h * random.uniform(0.05, 0.12)))
            bw = max(4, int(w * random.uniform(0.03, 0.07)))
        else:
            bh = max(4, int(h * random.uniform(0.20, 0.40)))
            bw = max(2, int(w * random.uniform(0.010, 0.025)))
        y0 = random.randint(0, max(0, h - bh))
        x0 = random.randint(0, max(0, w - bw))

        patch = out[y0 : y0 + bh, x0 : x0 + bw]
        # Fade toward the median of the surrounding area, not toward black.
        # An unlit LCD segment takes the panel's colour, it does not go dark.
        bg = float(
            np.median(out[max(0, y0 - bh) : y0 + 2 * bh, max(0, x0 - bw) : x0 + 2 * bw])
        )
        alpha = random.uniform(0.35, 0.75)
        out[y0 : y0 + bh, x0 : x0 + bw] = patch * alpha + bg * (1.0 - alpha)

    return np.clip(out, 0, 255).astype(np.uint8)


def backlight_bloom(image: np.ndarray, **_) -> np.ndarray:
    """Segment bleeding: strokes spread outward and thin gaps start to close.

    Polarity-aware: emissive displays bleed outward in their strokes
    (bright on panel); reflective LCDs bleed outward in their dark strokes
    (dark on light glass).  The side of the panel further from the median
    decides which way the bleed runs.
    """
    k = random.choice([5, 7, 9, 11])
    img = image.astype(np.float32)
    blurred = cv2.GaussianBlur(image, (k, k), 0).astype(np.float32)
    strength = random.uniform(0.35, 0.75)

    panel = float(np.median(img))
    emissive = (float(img.max()) - panel) > (panel - float(img.min()))
    if emissive:
        out = img + strength * np.maximum(blurred - img, 0)
    else:
        out = img - strength * np.maximum(img - blurred, 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def viewing_angle_washout(image: np.ndarray, **_) -> np.ndarray:
    """Contrast collapse past the LCD's narrow viewing cone.

    LCDs greys out and partially invert past their viewing-cone spec.
    Modelled as a strong contrast compression around a shifted midpoint,
    applied as a vertical gradient so one end of the register washes out
    more than the other -- which is what a photo taken from below or
    above looks like.

    The low end of the contrast multiplier is clamped above zero; a
    multiplier of 0.0 flattens a band to one grey value and erases every
    digit in it while the label still lists them.
    """
    h, w = image.shape[:2]
    out = image.astype(np.float32)
    lo, hi = random.uniform(0.35, 0.7), random.uniform(0.22, 0.45)
    ramp = np.linspace(lo, hi, h, dtype=np.float32)
    if random.random() < 0.5:
        ramp = ramp[::-1]
    contrast = ramp[:, None, None]
    mid = float(out.mean())
    out = (out - mid) * contrast + mid + random.uniform(-15, 15)
    return keep_legible(image, np.clip(out, 0, 255).astype(np.uint8))


def moire(image: np.ndarray, **_) -> np.ndarray:
    """Fine periodic interference from photographing a pixel/segment grid."""
    h, w = image.shape[:2]
    period = random.uniform(2.5, 6.0)
    ang = random.uniform(0, np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = (xx * np.cos(ang) + yy * np.sin(ang)) * (2 * np.pi / period)
    pattern = np.sin(phase) * random.uniform(6, 18)
    return np.clip(image.astype(np.float32) + pattern[..., None], 0, 255).astype(
        np.uint8
    )
