"""Test fixtures: tiny synthetic meter images generated on the fly.

Every test here runs on CPU with synthetic data; no corpus is required.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest


def render_digit(digit: str, h: int = 48, w: int = 32) -> np.ndarray:
    """A single seven-segment digit on a light panel.

    Not a faithful seven-segment renderer -- just something that varies
    per digit so a tiny model can learn to tell them apart on a canvas.
    """
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    rng = np.random.default_rng(ord(digit))
    for _ in range(4):
        y1 = int(rng.integers(2, h - 6))
        y2 = min(h - 1, y1 + int(rng.integers(2, 6)))
        x1 = int(rng.integers(2, w - 6))
        x2 = min(w - 1, x1 + int(rng.integers(2, 6)))
        img[y1:y2, x1:x2] = 40
    return img


def render_label(label: str, h: int = 96, pad: int = 8) -> np.ndarray:
    """Render ``label`` as a strip of digits on a light panel."""
    digits = [render_digit(c, h=h - 2 * pad, w=int((h - 2 * pad) * 0.6)) for c in label]
    w = sum(d.shape[1] for d in digits) + pad * 2
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    x = pad
    for d in digits:
        img[pad : pad + d.shape[0], x : x + d.shape[1]] = d
        x += d.shape[1]
    return img


@pytest.fixture
def tmp_dataset(tmp_path: Path) -> Path:
    """A minimal corpus (24 samples across 3 meter_ids) that satisfies the loader."""
    (tmp_path / "images").mkdir()
    labels = []
    rng = random.Random(0)
    # Eight meter_ids so splits with small val/test ratios still land a
    # whole group in each one.
    for k in range(8):
        meter = f"1234560{k}"
        for i in range(4):
            label = "".join(rng.choices("0123456789", k=rng.choice([5, 6, 7])))
            fname = f"20240101120000000000_{meter}-{i:03d}.jpg"
            img = render_label(label)
            cv2.imwrite(
                str(tmp_path / "images" / fname),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
            )
            labels.append(f"{fname}\t{label}")
    (tmp_path / "labels.txt").write_text("\n".join(labels), encoding="utf-8")
    return tmp_path
