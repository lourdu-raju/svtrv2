"""Label-file parsing and consumer-id recovery.

``labels.txt`` format: ``filename<TAB>reading`` per line (whitespace works
too).  Rows that are malformed, point at a missing image or carry a bad
label are skipped but **counted and reported** -- silently dropping them
is how a run ends up training on a fraction of the dataset without anyone
noticing until the accuracy is inexplicably bad.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .records import MeterSample

log = logging.getLogger(__name__)

# Crop/copy suffixes a pipeline appends to one source photo.  Two crops of
# the same frame are the same meter and must not straddle a split.
_SUFFIX = re.compile(r"(_obj\d+|_dial\d+|_copy_\d+|\s*\(\d+\))$", re.I)
_EXT = re.compile(r"\.(jpg|jpeg|png|bmp|webp)$", re.I)


def meter_id_of(fname: str) -> str:
    """Recover the physical-meter / consumer id from the filename.

    The obvious ``fname.split('-', 1)[0]`` is a trap on common field drops
    because they contain no ``-`` at all, which silently turns a
    group-split into a plain random split: every image becomes its own
    group, and near-duplicate repeat photos sit in train and val
    simultaneously.

    These patterns cover the common field layouts; anything unmatched
    falls back to the whole stem (safe, just not grouping).
    """
    b = _EXT.sub("", fname)
    b = _SUFFIX.sub("", b)
    m = re.match(r"^\d{20}_(\d+)", b)  # <timestamp>_<consumer>
    if m:
        return "C" + m.group(1)
    m = re.match(r"^(\d{6,12})(?:[_-]|$)", b)  # leading consumer number
    if m:
        return "C" + m.group(1)
    m = re.search(r"([QM]MR\d+)", b)  # QMR / MMR register id
    if m:
        return "M" + m.group(1)
    return "F" + b.split("-", 1)[0]


def parse_manifest(
    data_dir: str | Path, *, codec_valid: callable | None = None, verbose: bool = True
) -> list[MeterSample]:
    """Read ``labels.txt`` and return the samples that can be loaded.

    ``codec_valid`` is the label-validity predicate (usually
    ``CTCCodec().is_valid_label``); it is injected rather than imported
    so this module does not pull torch through the decoding stack.
    """
    data_path = Path(data_dir)
    labels_file = data_path / "labels.txt"
    images_dir = data_path / "images"
    if not labels_file.exists():
        raise FileNotFoundError(f"{labels_file} not found")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{images_dir} not found")

    if codec_valid is None:
        from ..decoding.codec import is_valid_label as codec_valid

    out: list[MeterSample] = []
    skipped = {"malformed": 0, "bad_label": 0, "missing_image": 0}
    examples: dict[str, str] = {}
    with labels_file.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip():
                continue
            parts = raw.split("\t") if "\t" in raw else raw.split()
            if len(parts) < 2:
                skipped["malformed"] += 1
                examples.setdefault("malformed", raw[:60])
                continue
            fname, label = parts[0].strip(), parts[1].strip()
            if not codec_valid(label):
                skipped["bad_label"] += 1
                examples.setdefault("bad_label", f"{fname} -> {label!r}")
                continue
            if not (images_dir / fname).exists():
                skipped["missing_image"] += 1
                examples.setdefault("missing_image", fname)
                continue
            out.append(MeterSample(fname, label, meter_id_of(fname)))

    total_skipped = sum(skipped.values())
    if verbose and total_skipped:
        log.info("manifest: kept %d, skipped %d", len(out), total_skipped)
        for reason, n in skipped.items():
            if n:
                log.info("  %s: %d (e.g. %s)", reason, n, examples.get(reason, ""))
    return out
