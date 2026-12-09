"""Command handlers for ``svtrv2 <subcommand>``."""

from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path

from .. import __version__
from ..config import load_config
from ..models.variants import VARIANTS, get_variant, resolve_model_name
from .parser import build_parser

# Aliases map to their canonical command name.
_ALIASES = {
    "fit": "train",
    "eval": "val",
    "evaluate": "val",
    "test": "val",
    "read": "predict",
    "infer": "predict",
    "onnx": "predict-onnx",
    "predict-ort": "predict-onnx",
    "bench": "benchmark",
}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="  %(asctime)s  %(message)s", datefmt="%H:%M:%S"
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        return 0
    if not args.command:
        parser.print_help()
        return 0
    cmd = _ALIASES.get(args.command, args.command)
    print(f"\n  svtrv2 v{__version__}\n")
    return _DISPATCH[cmd](args)


def _cmd_quickstart(args) -> int:
    data = args.data
    model = args.model
    name = args.name
    print(
        f"""\
  Quickstart for svtrv2 (model: {model}, data: {data}, name: {name})

  1. Sanity-check the dataset
     svtrv2 doctor {data}

  2. (Recommended) fit MSR canvas edges to your data
     svtrv2 bins   --data {data}
     # then edit configs/train.yaml if suggested edges differ

  3. Train
     svtrv2 train  --model {model} --data {data} --name {name}

  4. Evaluate
     svtrv2 eval   --ckpt runs/{name}/best.pth --data {data}

  5. Predict on a folder (writes CSV, flags low-confidence rows)
     svtrv2 predict --ckpt runs/{name}/best.pth --source photos/ -o out.csv

  6. Export to ONNX (per-bin, with SHA-256 manifest)
     svtrv2 export  --ckpt runs/{name}/best.pth --all --output release/

  7. Serve with ONNX Runtime (hash-verified on open)
     svtrv2 predict-onnx --release release/ --source photos/ -o out.csv

  Tips
   - --resume continues from <project>/<name>/last.pth bit-exactly.
   - --init-ckpt + --finetune --config configs/finetune.yaml for finetuning.
   - --device cuda:0, cuda, cpu, or auto (default).
   - svtrv2 info --model {model}   prints parameter counts and MSR timesteps.
"""
    )
    return 0


def _cmd_train(args) -> int:
    variant = resolve_model_name(args.model)
    if variant not in VARIANTS:
        print(f"error: unknown model {args.model!r}", file=sys.stderr)
        return 1

    from ..engine.trainer import fit

    overrides = {
        k: v
        for k, v in vars(args).items()
        if k
        not in (
            "command",
            "model",
            "data",
            "config",
            "project",
            "name",
            "no_ema_eval",
            "no_compile",
            "finetune",
            "align_content_only",
            "channels_last",
            "trusted_legacy",
            "version",
        )
    }
    if args.align_content_only:
        overrides["align_content_only"] = True
    if args.finetune:
        overrides["finetune"] = True
    if args.no_ema_eval:
        overrides["eval_ema"] = False
    if args.no_compile:
        overrides["compile"] = False
    if args.channels_last:
        overrides["channels_last"] = True
    if args.trusted_legacy:
        overrides["trusted_legacy"] = True
    cfg = load_config(args.config, **overrides)
    fit(variant, args.data, cfg, args.project, args.name)
    return 0


def _cmd_val(args) -> int:
    import torch.nn as nn

    from ..data import build_loaders
    from ..decoding.codec import CTCCodec
    from ..engine.checkpoints import load_checkpoint
    from ..engine.evaluator import evaluate
    from ..engine.runtime import resolve_device

    device = resolve_device(args.device)
    net, ckpt = load_checkpoint(
        args.ckpt, device, trusted_legacy=args.trusted_legacy
    )
    cfg = dict(ckpt.get("config") or load_config())
    if args.batch:
        cfg["batch"] = args.batch
    cfg["msr_bins"] = list((ckpt.get("model_config") or {}).get("msr_bins") or cfg["msr_bins"])

    split_dir = Path(args.ckpt).parent / "splits"
    _train, val_loader, test_loader, _meta = build_loaders(
        args.data, cfg, CTCCodec(), str(split_dir) if split_dir.is_dir() else None
    )

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    for split, loader in (("val", val_loader), ("test", test_loader)):
        if loader is None:
            continue
        m = evaluate(net, loader, device, cfg, CTCCodec(), ctc)
        print(
            f"  {split:>5}:  n={int(m['n']):,}  loss={m['loss']:.4f}  "
            f"exact={m['exact']:.1%}  char={m['char_acc']:.1%}  cer={m['cer']:.4f}"
        )
    return 0


def _cmd_predict(args) -> int:
    from ..decoding.codec import CTCCodec
    from ..engine.checkpoints import load_checkpoint
    from ..engine.predictor import predict_dir, predict_image, transform_for
    from ..engine.runtime import resolve_device

    device = resolve_device(args.device)
    net, ckpt = load_checkpoint(
        args.ckpt,
        device,
        trusted_legacy=args.trusted_legacy,
        expected_sha256=args.expected_sha256,
    )
    codec = CTCCodec()
    transform = transform_for(ckpt)
    src = Path(args.source)
    if not src.exists():
        print(f"error: source not found: {src}", file=sys.stderr)
        return 1

    acc = ckpt.get("val_acc")
    print(
        f"  {ckpt.get('model_name', '?')}  |  epoch {ckpt.get('epoch')}"
        f"{f'  |  val {acc:.1%}' if isinstance(acc, float) else ''}"
        f"  |  device {device}\n"
    )

    if src.is_file():
        pred = predict_image(net, src, codec, device, transform, amp=not args.no_amp)
        flag = "  REVIEW" if pred.confidence < args.min_conf else ""
        print(
            f"  {pred.filename} -> {pred.literal or '<empty>'}  "
            f"(conf {pred.confidence:.3f}){flag}"
        )
        return 0

    out_path = Path(args.out) if args.out else src / "predictions.csv"
    flagged = total = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "literal", "reading", "confidence", "bin", "flag"])
        for pred in predict_dir(
            net,
            src,
            codec,
            device,
            transform,
            batch=args.batch,
            amp=not args.no_amp,
            on_error=args.on_error,
        ):
            total += 1
            is_flagged = pred.confidence < args.min_conf
            flagged += int(is_flagged)
            w.writerow(
                [
                    pred.filename,
                    pred.literal,
                    pred.reading,
                    f"{pred.confidence:.4f}",
                    pred.bin,
                    "REVIEW" if is_flagged else "",
                ]
            )
    print(f"  {total:,} images  |  {flagged:,} flagged below {args.min_conf:.2f}")
    print(f"  wrote {out_path}")
    return 0


def _cmd_predict_onnx(args) -> int:
    from ..engine.onnx_reader import OnnxReader

    providers = (
        [p.strip() for p in args.providers.split(",") if p.strip()]
        if args.providers
        else None
    )
    reader = OnnxReader(args.release, providers=providers)
    src = Path(args.source)
    if not src.exists():
        print(f"error: source not found: {src}", file=sys.stderr)
        return 1
    if src.is_file():
        pred = reader.predict_image(src)
        flag = "  REVIEW" if pred.confidence < args.min_conf else ""
        print(
            f"  {pred.filename} -> {pred.literal or '<empty>'}  "
            f"(conf {pred.confidence:.3f}){flag}"
        )
        return 0

    out_path = Path(args.out) if args.out else src / "predictions.csv"
    flagged = total = 0
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "literal", "reading", "confidence", "bin", "flag"])
        for pred in reader.predict_dir(src, batch=args.batch):
            total += 1
            is_flagged = pred.confidence < args.min_conf
            flagged += int(is_flagged)
            w.writerow(
                [
                    pred.filename,
                    pred.literal,
                    pred.reading,
                    f"{pred.confidence:.4f}",
                    pred.bin,
                    "REVIEW" if is_flagged else "",
                ]
            )
    print(f"  {total:,} images  |  {flagged:,} flagged below {args.min_conf:.2f}")
    print(f"  wrote {out_path}")
    return 0


def _cmd_export(args) -> int:
    from ..engine.exporter import export_release, run_export

    if args.all:
        manifest = export_release(
            args.ckpt,
            args.output or ".",
            args.opset,
            trusted_legacy=args.trusted_legacy,
        )
        print(json.dumps(manifest, indent=2))
    else:
        run_export(
            args.ckpt,
            args.output,
            args.opset,
            args.bin,
            trusted_legacy=args.trusted_legacy,
        )
    return 0


def _cmd_benchmark(args) -> int:
    import torch

    from ..engine.checkpoints import load_checkpoint
    from ..engine.runtime import amp_dtype, resolve_device

    def _bin_shape(bins: list[dict], name: str) -> tuple[int, int]:
        for b in bins:
            if b.get("name") == name:
                return int(b["height"]), int(b["width"])
        raise SystemExit(f"error: no bin named {name!r} in {[b.get('name') for b in bins]}")

    def _pretty(iters: int, total_s: float, batch: int) -> None:
        per = total_s / iters * 1000.0
        ips = batch * iters / total_s
        print(
            f"  iters={iters}  batch={batch}  mean={per:.2f} ms  "
            f"throughput={ips:.1f} images/s"
        )

    if args.ckpt:
        from ..config import DEFAULT_MSR_BINS

        device = resolve_device(args.device)
        net, ckpt = load_checkpoint(
            args.ckpt, device, trusted_legacy=args.trusted_legacy
        )
        bins = (ckpt.get("model_config") or {}).get("msr_bins") or DEFAULT_MSR_BINS
        h, w = _bin_shape(list(bins), args.bin)
        x = torch.randn(args.batch, 3, h, w, device=device)
        net.eval()
        dtype = amp_dtype(device) if not args.no_amp else None
        with torch.inference_mode():
            use_amp = dtype is not None and device.type == "cuda"
            autocast = torch.autocast(
                device_type=device.type, dtype=dtype, enabled=use_amp
            )
            with autocast:
                for _ in range(args.warmup):
                    net(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with autocast:
                for _ in range(args.iters):
                    net(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
        print(
            f"  {ckpt.get('model_name', '?')}  |  bin {args.bin} ({h}x{w})  |  "
            f"device {device}  |  amp {'on' if use_amp else 'off'}"
        )
        _pretty(args.iters, dt, args.batch)
        return 0

    # ONNX release path
    from ..engine.onnx_reader import OnnxReader

    reader = OnnxReader(args.release)
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        print("error: numpy is required for the ONNX benchmark", file=sys.stderr)
        return 1
    bin_spec = next((b for b in reader.bins if b["name"] == args.bin), None)
    if bin_spec is None:
        raise SystemExit(
            f"error: no bin named {args.bin!r} in release "
            f"({[b['name'] for b in reader.bins]})"
        )
    h, w = int(bin_spec["height"]), int(bin_spec["width"])
    sess = reader._sessions[args.bin]
    input_name = sess.get_inputs()[0].name
    x = np.random.randn(args.batch, 3, h, w).astype(np.float32)
    for _ in range(args.warmup):
        sess.run(None, {input_name: x})
    t0 = time.perf_counter()
    for _ in range(args.iters):
        sess.run(None, {input_name: x})
    dt = time.perf_counter() - t0
    print(
        f"  onnx release  |  bin {args.bin} ({h}x{w})  |  "
        f"providers={sess.get_providers()}"
    )
    _pretty(args.iters, dt, args.batch)
    return 0


def _cmd_info(args) -> int:
    import torch

    from ..config import CHARSET, DEFAULT_MSR_BINS, NUM_CLASSES
    from ..models.variants import build_model, count_parameters

    variant = resolve_model_name(args.model)
    v = get_variant(variant)
    net = build_model(variant).eval()
    pc = count_parameters(net)

    print(f"  name:        {variant}")
    print(
        f"  params:      {pc['train']:,} total  |  "
        f"{pc['inference']:,} at inference (SGM is train-only)"
    )
    print(f"  dims:        {v.dims}")
    print(f"  depths:      {v.depths}")
    print(f"  drop_path:   {v.drop_path}")
    print(f"  summary:     {v.summary}")
    print(f"  charset:     {CHARSET!r}  ->  {NUM_CLASSES} classes (incl. CTC blank)")
    for b in DEFAULT_MSR_BINS:
        with torch.no_grad():
            out = net(torch.randn(1, 3, int(b["height"]), int(b["width"])))
        print(
            f"  msr {b['name']:>6}:  {b['height']}x{b['width']}  ->  "
            f"{out.shape[1]} timesteps x {out.shape[2]} classes"
        )
    return 0


def _cmd_bins(args) -> int:
    from ..config import DEFAULT_MSR_BINS
    from ..data import measure_bins

    stats = measure_bins(args.data)
    if not stats.get("n"):
        print(f"error: no readable images in {args.data}", file=sys.stderr)
        return 1

    print(f"  images:      {stats['n']:,}")
    print(
        f"  aspect:      min {stats['min']:.2f}  mean {stats['mean']:.2f}  "
        f"max {stats['max']:.2f}"
    )
    print(
        "  percentiles: "
        + "  ".join(f"p{p}={v:.2f}" for p, v in stats["percentiles"].items())
    )
    ll = stats["label_len"]
    print(
        f"  label len:   min {ll['min']}  mean {ll['mean']:.1f}  max {ll['max']}"
    )
    print(
        f"  current bin edges: "
        f"{[b['max_ar'] for b in DEFAULT_MSR_BINS[:-1]]}"
    )
    lo, hi = stats["suggested_edges"]
    print(f"  suggested edges (terciles): [{lo:.2f}, {hi:.2f}]")
    return 0


def _cmd_doctor(args) -> int:
    target = Path(args.target)
    from ..engine.doctor import inspect_checkpoint, inspect_dataset

    if target.is_dir():
        print(json.dumps(inspect_dataset(target), indent=2))
    elif target.is_file():
        print(json.dumps(inspect_checkpoint(target), indent=2))
    else:
        print(f"error: not a directory or file: {target}", file=sys.stderr)
        return 1
    return 0


def _cmd_check(args) -> int:
    from ..engine.checkpoints import summarize_checkpoint

    print(json.dumps(summarize_checkpoint(args.ckpt), indent=2))
    return 0


_DISPATCH = {
    "quickstart": _cmd_quickstart,
    "train": _cmd_train,
    "val": _cmd_val,
    "predict": _cmd_predict,
    "predict-onnx": _cmd_predict_onnx,
    "export": _cmd_export,
    "benchmark": _cmd_benchmark,
    "info": _cmd_info,
    "bins": _cmd_bins,
    "doctor": _cmd_doctor,
    "check": _cmd_check,
}
