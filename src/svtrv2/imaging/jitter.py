"""Detector-framing jitter for training-time crop variance.

Serving crops come from a YOLO box whose edges move with the meter, the
angle and the light, but every crop the model trains on is from one
detector at one threshold -- so it never has to tolerate that variation.
Measured: growing the box 6% costs 3.4 points of accuracy and 12% costs
6.5, with no weight changed.  Covering that in training removes the
dependence.

Expansion replicates the border rather than inventing one, matching
``fit_pad``'s ``edge`` default: a hard black frame against light LCD glass
reads like an extra stroke.  Contraction is capped at roughly a third of
the expansion on purpose -- cropping inward can cut a digit off while the
label still lists it.
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def detector_jitter(
    image: np.ndarray,
    grow_max: float = 0.10,
    shrink_max: float = 0.035,
    shift_max: float = 0.04,
    **_,
) -> np.ndarray:
    """Re-frame the crop as a slightly different detector box would have."""
    h, w = image.shape[:2]
    gx = random.uniform(-shrink_max, grow_max)
    gy = random.uniform(-shrink_max, grow_max)
    dx = random.uniform(-shift_max, shift_max) * w
    dy = random.uniform(-shift_max, shift_max) * h

    x1 = int(round(-gx * w + dx))
    y1 = int(round(-gy * h + dy))
    x2 = int(round(w + gx * w + dx))
    y2 = int(round(h + gy * h + dy))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return image

    # A negative coordinate means "expand past the original edge".
    pad_l, pad_t = max(0, -x1), max(0, -y1)
    pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)
    if pad_l or pad_t or pad_r or pad_b:
        image = cv2.copyMakeBorder(
            image, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
        )
        x1 += pad_l
        x2 += pad_l
        y1 += pad_t
        y2 += pad_t

    out = image[max(0, y1) : y2, max(0, x1) : x2]
    return out if out.size else image
