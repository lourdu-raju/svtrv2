"""Image-geometry helpers: JPEG header reads and content-span math.

The engine routes each sample to an MSR bin from its raw aspect ratio, so
the dataset needs the ``(h, w)`` of every image before the training loop
starts.  Reading the JPEG SOF header lets it skip decoding pixels, which
at hundreds of thousands of files is the difference between an epoch-zero
that finishes and one that stalls.
"""

from __future__ import annotations

import logging
import struct
from collections.abc import Mapping
from pathlib import Path

log = logging.getLogger(__name__)

# JPEG start-of-frame markers that carry the (h, w) in their first bytes.
_SOF_MARKERS = frozenset(
    b"\xc0\xc1\xc2\xc3\xc5\xc6\xc7\xc9\xca\xcb\xcd\xce\xcf"[i : i + 1]
    for i in range(13)
)


def jpeg_size(path: str | Path) -> tuple[int, int] | None:
    """Read ``(h, w)`` straight from JPEG SOF headers, without decoding pixels.

    Returns ``None`` for non-JPEG files, truncated files, or anything the
    header walker cannot make sense of.  Caller is expected to fall back
    on a full decode in that case.
    """
    try:
        with Path(path).open("rb") as f:
            if f.read(2) != b"\xff\xd8":
                return None
            while True:
                b = f.read(1)
                if not b:
                    return None
                if b != b"\xff":
                    continue
                op = f.read(1)
                if op in _SOF_MARKERS:
                    f.read(3)  # precision byte, which we ignore
                    hw = f.read(4)
                    if len(hw) != 4:
                        return None
                    h, w = struct.unpack(">HH", hw)
                    return int(h), int(w)
                length = f.read(2)
                if len(length) != 2:
                    return None
                f.seek(int.from_bytes(length, "big") - 2, 1)
    except OSError as exc:
        log.debug("jpeg_size: %s: %s", path, exc)
        return None


def content_span(src_h: int, src_w: int, bin_info: Mapping[str, object]) -> tuple[int, int]:
    """Timestep range ``[lo, hi)`` that ``fit_pad`` fills with real pixels.

    ``fit_pad`` scales to fit and centres the result, so a crop narrower
    than the canvas leaves padding on both sides.  Anything that assumes
    the label spans the whole canvas is placing digits on padding --
    worst on low-aspect crops because those carry the most of it.

    Mirrors ``fit_pad``'s arithmetic exactly; if that changes, this must
    change with it.
    """
    bin_h, bin_w = int(bin_info["height"]), int(bin_info["width"])
    timesteps = int(bin_info["timesteps"])
    stride = bin_w / max(timesteps, 1)
    s = min(bin_h / max(src_h, 1), bin_w / max(src_w, 1))
    nw = max(1, round(src_w * s))
    left = (bin_w - nw) // 2
    lo = int(left // stride)
    hi = int(-(-(left + nw) // stride))
    return max(0, min(lo, timesteps - 1)), max(lo + 1, min(hi, timesteps))
