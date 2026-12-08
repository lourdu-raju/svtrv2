#!/usr/bin/env python
"""Throughput and latency for one checkpoint, across MSR bins and sizes.

    python tools/bench.py --ckpt runs/exp/best.pth
    python tools/bench.py --variant base --device cpu
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from statistics import median

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch  # noqa: E402

from svtrv2.config import DEFAULT_MSR_BINS  # noqa: E402
from svtrv2.engine.runtime import describe_device, resolve_device  # noqa: E402
from svtrv2.models.variants import VARIANTS, build_model, count_parameters  # noqa: E402


def _run(net, device, h, w, batch, iters):
    x = torch.randn(batch, 3, h, w, device=device)
    with torch.no_grad():
        for _ in range(5):  # warm
            net(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            net(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ts.append(time.perf_counter() - t0)
    return median(ts) * 1000.0 / batch  # ms per sample


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="load weights from this checkpoint")
    g.add_argument(
        "--variant", choices=list(VARIANTS), help="benchmark a randomly init'd variant"
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args(argv)

    device = resolve_device(args.device)
    info = describe_device(device)
    print(f"device: {info['name']}  bf16={info['bf16']}  unified={info['unified_memory']}")

    if args.ckpt:
        from svtrv2.engine.checkpoints import load_checkpoint

        net, ckpt = load_checkpoint(args.ckpt, device)
        print(f"loaded {args.ckpt} ({ckpt.get('model_name')})")
        bins = (ckpt.get("model_config") or {}).get("msr_bins") or DEFAULT_MSR_BINS
    else:
        net = build_model(args.variant).to(device).eval()
        bins = DEFAULT_MSR_BINS
        print(f"variant: {args.variant}  params: {count_parameters(net)}")

    for b in bins:
        ms = _run(net, device, int(b["height"]), int(b["width"]), args.batch, args.iters)
        print(
            f"  {b['name']:>6}  {b['height']}x{b['width']}  "
            f"batch={args.batch}  {ms:.2f} ms/img"
        )


if __name__ == "__main__":
    main()
