"""Result types returned by the inference and evaluation paths."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Prediction:
    """A single read.  ``filename`` is empty when the source was an array."""

    filename: str
    literal: str
    reading: str
    confidence: float
    per_char: tuple[float, ...]
    bin: str

    @property
    def flagged(self) -> bool:
        """``True`` when the minimum per-digit probability is low."""
        return self.confidence < 0.9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
