"""Atomic file writes and small JSON helpers.

Atomic writes are a plain ``os.replace`` after writing a sibling temporary
file: on the same filesystem it is atomic for other readers, which is the
property the trainer needs so a crashed run never leaves a half-written
``last.pth``.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


@contextmanager
def atomic_path(path: str | Path, *, mode: str = "wb") -> Iterator[Any]:
    """Yield a handle to a sibling temp file; rename onto ``path`` on close.

    Caller owns the file handle inside the ``with`` block and writes to it
    normally.  On a clean exit the temp file is flushed, ``fsync``'d and
    renamed over ``path``; on any exception the temp file is removed and
    ``path`` is unchanged.
    """
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", dir=dest.parent)
    try:
        with os.fdopen(fd, mode) as handle:
            yield handle
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        os.replace(tmp, dest)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def write_json(path: str | Path, data: Any, *, indent: int | None = 2) -> None:
    """Write ``data`` to ``path`` as UTF-8 JSON, atomically."""
    with atomic_path(path, mode="w") as handle:
        json.dump(data, handle, indent=indent, default=_json_default)
        handle.write("\n")


def _json_default(value: Any) -> Any:
    """Permit a few non-JSON-native types the engine actually produces."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and value != value:  # NaN
        return None
    if value == float("inf"):
        return "inf"
    if value == float("-inf"):
        return "-inf"
    raise TypeError(f"not JSON-serializable: {type(value).__name__}")
