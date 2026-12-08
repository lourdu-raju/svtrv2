"""Reading images off disk, as the engine wants them (RGB, uint8)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"})


def read_rgb(path: str | Path) -> np.ndarray:
    """Return a 3-channel RGB uint8 image.

    ``IMREAD_COLOR`` always yields 3 channels, so a single-channel file on
    disk still satisfies the RGB-only contract.  Raises if the file is
    unreadable, because callers treat missing files as end-to-end failures.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def image_files(source: str | Path | Iterable[str | Path]) -> Iterator[Path]:
    """Iterate over image paths under ``source`` in sorted order.

    Accepts a single file, a directory, or any iterable of paths.  Non-
    image files are filtered by extension; the walk is non-recursive by
    design (production crops arrive at one flat directory).
    """
    if isinstance(source, (str, Path)):
        src = Path(source)
        if src.is_file():
            if src.suffix.lower() in IMAGE_EXTS:
                yield src
            return
        if src.is_dir():
            for f in sorted(src.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    yield f
            return
        raise FileNotFoundError(f"source not found: {src}")
    for p in source:
        yield from image_files(p)
