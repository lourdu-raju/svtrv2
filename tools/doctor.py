#!/usr/bin/env python
"""Dataset and checkpoint sanity -- a thin wrapper over ``svtrv2 doctor``.

    python tools/doctor.py /path/to/dataset
    python tools/doctor.py runs/exp/best.pth
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from svtrv2.engine.doctor import inspect_checkpoint, inspect_dataset  # noqa: E402


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if len(argv) != 1:
        print("usage: tools/doctor.py <dataset_dir | checkpoint>", file=sys.stderr)
        return 2
    target = Path(argv[0])
    if target.is_dir():
        print(json.dumps(inspect_dataset(target), indent=2))
    elif target.is_file():
        print(json.dumps(inspect_checkpoint(target), indent=2))
    else:
        print(f"error: not a dataset or checkpoint: {target}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
