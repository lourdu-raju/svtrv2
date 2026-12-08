"""TTY-safe progress wrapper around ``tqdm``.

When stderr is not a terminal (log file, CI, container stdout tee) the
usual tqdm bar prints a line per redraw, which floods the log.  This
falls back to a quiet counter and periodic log lines in that case.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterable, Iterator
from typing import TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


def progress(
    iterable: Iterable[T],
    *,
    desc: str = "",
    total: int | None = None,
    leave: bool = False,
) -> Iterator[T]:
    """Wrap ``iterable`` in a tqdm bar when stderr is a tty, else a quiet counter."""
    if sys.stderr.isatty():
        try:
            from tqdm import tqdm

            return iter(
                tqdm(
                    iterable,
                    desc=desc,
                    total=total,
                    leave=leave,
                    bar_format="{l_bar}{bar:24}{r_bar}",
                )
            )
        except ImportError:
            pass
    return _quiet(iterable, desc=desc, total=total)


def _quiet(iterable: Iterable[T], *, desc: str, total: int | None) -> Iterator[T]:
    """Print a status line every ~5% of the iterable, or every 100 items."""
    step = max(100, (total or 0) // 20)
    for i, item in enumerate(iterable, 1):
        yield item
        if i % step == 0:
            if total:
                log.info("%s %d/%d (%.0f%%)", desc, i, total, 100 * i / total)
            else:
                log.info("%s %d", desc, i)


def format_duration(seconds: float) -> str:
    """Compact ``HH:MM:SS`` (or ``MM:SS`` under an hour) string."""
    s = int(seconds)
    h, m = divmod(s, 3600)
    m, s = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"
