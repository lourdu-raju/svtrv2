"""Run directory layout: ``<project>/<name>/{best,last}.pth + splits/ + history.json``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunDirectory:
    """Paths the trainer writes to.  Always a fresh directory per ``name``."""

    root: Path
    best: Path
    last: Path
    splits: Path
    history: Path
    test_report: Path
    preflight: Path

    @classmethod
    def ensure(cls, project: str | Path, name: str) -> RunDirectory:
        root = Path(project) / name
        root.mkdir(parents=True, exist_ok=True)
        return cls(
            root=root,
            best=root / "best.pth",
            last=root / "last.pth",
            splits=root / "splits",
            history=root / "history.json",
            test_report=root / "test.json",
            preflight=root / "preflight.json",
        )
