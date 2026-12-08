"""Checkpoint loading with content hashing and safety controls.

``torch.load(weights_only=True)`` is the default: an attacker-supplied
checkpoint cannot execute code during load.  ``trusted_legacy=True`` falls
back to the full unpickle for checkpoints written before the schema shipped
``weights_only``-compatible, and never without the caller asking.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _safe_globals() -> list[Any]:
    """Allowlist the numpy objects our own RNG-state snapshot contains.

    ``torch.load(weights_only=True)`` rejects anything not in its safe list
    by default, but ``np.random.get_state()`` returns a tuple that carries
    ``np.ndarray`` and ``np.dtype`` instances. These are only data, and we
    write them ourselves; allowlist them here so our own checkpoints load
    with ``weights_only=True`` while a hostile checkpoint from elsewhere
    cannot inject new classes.
    """
    allowed: list[Any] = [np.ndarray, np.dtype]
    for name in (
        "UInt32DType",
        "UInt64DType",
        "Int64DType",
        "Float64DType",
        "BoolDType",
    ):
        obj = getattr(getattr(np, "dtypes", None), name, None)
        if obj is not None:
            allowed.append(obj)
    try:
        allowed.append(np._core.multiarray._reconstruct)  # type: ignore[attr-defined]
    except AttributeError:  # numpy < 2.0
        allowed.append(np.core.multiarray._reconstruct)  # type: ignore[attr-defined]
    try:
        allowed.append(np._core.multiarray.scalar)  # type: ignore[attr-defined]
    except AttributeError:
        allowed.append(np.core.multiarray.scalar)  # type: ignore[attr-defined]
    return allowed


def file_sha256(path: str | Path) -> str:
    """Hex SHA-256 of the whole file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with Path(path).expanduser().open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
    trusted_legacy: bool = False,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load a checkpoint, verifying content hash when supplied.

    ``weights_only=True`` is tried first; ``trusted_legacy`` opts into the
    pre-safety pickle format and must be set by the caller, never by a YAML
    file or an environment variable.
    """
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint not found: {resolved}")
    if expected_sha256 is not None:
        actual = file_sha256(resolved)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(
                f"checkpoint hash mismatch: expected {expected_sha256}, got {actual}"
            )
    try:
        with torch.serialization.safe_globals(_safe_globals()):
            return torch.load(resolved, map_location=map_location, weights_only=True)
    except Exception as safe_exc:
        if not trusted_legacy:
            raise RuntimeError(
                f"checkpoint {resolved} could not be loaded with weights_only=True "
                f"({type(safe_exc).__name__}: {safe_exc}). Pass trusted_legacy=True to "
                "fall back to the full-pickle loader; only do this for checkpoints you "
                "produced yourself."
            ) from safe_exc
        return torch.load(resolved, map_location=map_location, weights_only=False)


def normalize_state(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip ``torch.compile``'s ``_orig_mod.`` prefix from keys.

    Compiled modules save their weights under ``<module>._orig_mod.<param>``;
    loading them into a freshly built (uncompiled) module needs the prefix
    removed first, otherwise every key looks unexpected.
    """
    return {k.replace("_orig_mod.", ""): v for k, v in state.items()}
