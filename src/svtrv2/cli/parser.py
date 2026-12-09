"""Argument parser for ``svtrv2``: one subcommand per engine entry point.

Each subcommand carries its own usage examples in its ``--help`` output so
``svtrv2 <command> --help`` is a self-contained reference.
"""

from __future__ import annotations

import argparse

from ..models.variants import VARIANTS


class _Fmt(argparse.RawDescriptionHelpFormatter, argparse.ArgumentDefaultsHelpFormatter):
    """Preserves the epilog layout *and* prints default values."""


_EPILOG = """\
Common workflow:

  svtrv2 doctor DATA                             # sanity-check the dataset
  svtrv2 bins   --data DATA                      # fit MSR canvases to the data
  svtrv2 train  --model base --data DATA --name run1
  svtrv2 eval   --ckpt runs/run1/best.pth --data DATA
  svtrv2 predict --ckpt runs/run1/best.pth --source img_or_dir -o out.csv
  svtrv2 export  --ckpt runs/run1/best.pth --all --output release/
  svtrv2 predict-onnx --release release/ --source img_or_dir -o out.csv

Say ``svtrv2 <command> --help`` for the flags and examples for that command.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svtrv2",
        description="SVTRv2 digital-meter OCR — train, evaluate, read, export.",
        epilog=_EPILOG,
        formatter_class=_Fmt,
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    _add_quickstart(
        sub.add_parser(
            "quickstart",
            help="print the end-to-end command sequence tailored to a dataset",
            formatter_class=_Fmt,
        )
    )
    _add_train(
        sub.add_parser(
            "train",
            help="train from scratch, resume, or finetune",
            aliases=["fit"],
            formatter_class=_Fmt,
            description="Train or continue a model. --resume continues from last.pth bit-exactly.",
            epilog=_TRAIN_EXAMPLES,
        )
    )
    _add_val(
        sub.add_parser(
            "val",
            help="evaluate a checkpoint on val and test splits",
            aliases=["eval", "evaluate", "test"],
            formatter_class=_Fmt,
            description="Run a checkpoint over the val and test splits, print exact/char accuracy and CER.",
            epilog=_EVAL_EXAMPLES,
        )
    )
    _add_predict(
        sub.add_parser(
            "predict",
            help="read one image or a folder, write CSV",
            aliases=["read", "infer"],
            formatter_class=_Fmt,
            description="PyTorch inference for one image or a directory. AMP matches the device.",
            epilog=_PREDICT_EXAMPLES,
        )
    )
    _add_predict_onnx(
        sub.add_parser(
            "predict-onnx",
            help="read via a hash-verified ONNX release",
            aliases=["onnx", "predict-ort"],
            formatter_class=_Fmt,
            description="ONNX Runtime inference against an exported release directory.",
            epilog=_PREDICT_ONNX_EXAMPLES,
        )
    )
    _add_export(
        sub.add_parser(
            "export",
            help="export ONNX graphs (one bin or every bin as a release)",
            formatter_class=_Fmt,
            description="Export ONNX. --all writes one graph per MSR bin + a release.json with SHA-256s.",
            epilog=_EXPORT_EXAMPLES,
        )
    )
    _add_benchmark(
        sub.add_parser(
            "benchmark",
            help="measure throughput and latency for a checkpoint or release",
            aliases=["bench"],
            formatter_class=_Fmt,
            description="Warm up then time a checkpoint (PyTorch) or a release (ONNX).",
            epilog=_BENCHMARK_EXAMPLES,
        )
    )
    _add_info(
        sub.add_parser(
            "info",
            help="show a variant's shape, parameter count and MSR timesteps",
            formatter_class=_Fmt,
        )
    )
    _add_bins(
        sub.add_parser(
            "bins",
            help="measure aspect ratios and suggest MSR bin edges",
            formatter_class=_Fmt,
            description="Scan the dataset's aspect ratios and print percentiles + suggested edges.",
        )
    )
    _add_doctor(
        sub.add_parser(
            "doctor",
            help="dataset or checkpoint sanity report (pass either)",
            formatter_class=_Fmt,
        )
    )
    _add_check(
        sub.add_parser(
            "check",
            help="hash and summarize a checkpoint",
            formatter_class=_Fmt,
        )
    )
    return parser


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device", default=None, help="cuda, cuda:N, cpu, auto (default auto)"
    )


_TRAIN_EXAMPLES = """\
Examples:
  # Train base from scratch
  svtrv2 train --model base --data DATA --name run1

  # Resume bit-exactly from last.pth
  svtrv2 train --model base --data DATA --name run1 --resume

  # Finetune a converged checkpoint with the shipped recipe
  svtrv2 train --model base --data DATA --name run2 \\
               --init-ckpt runs/run1/best.pth --finetune \\
               --config configs/finetune.yaml

  # Short aliases: n, s, b, m, l, xl all work with --model
"""

_EVAL_EXAMPLES = """\
Examples:
  svtrv2 eval  --ckpt runs/run1/best.pth --data DATA
  svtrv2 test  --ckpt runs/run1/best.pth --data DATA --batch 64
"""

_PREDICT_EXAMPLES = """\
Examples:
  # One image
  svtrv2 predict --ckpt runs/run1/best.pth --source img.jpg

  # A directory, write CSV, flag anything under 0.95 confidence
  svtrv2 predict --ckpt runs/run1/best.pth --source photos/ -o out.csv --min-conf 0.95
"""

_PREDICT_ONNX_EXAMPLES = """\
Examples:
  svtrv2 predict-onnx --release release/ --source photos/ -o out.csv
  svtrv2 predict-onnx --release release/ --source img.jpg --providers CUDAExecutionProvider,CPUExecutionProvider
"""

_EXPORT_EXAMPLES = """\
Examples:
  # One graph (medium bin)
  svtrv2 export --ckpt runs/run1/best.pth --output model.onnx

  # Full release: one graph per bin + release.json with SHA-256s
  svtrv2 export --ckpt runs/run1/best.pth --all --output release/
"""

_BENCHMARK_EXAMPLES = """\
Examples:
  # PyTorch benchmark on a checkpoint
  svtrv2 benchmark --ckpt runs/run1/best.pth --bin medium --iters 200

  # ONNX benchmark on a release
  svtrv2 benchmark --release release/ --bin medium --iters 200
"""


def _add_quickstart(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", default="DATA", help="dataset path to put in the printed commands")
    p.add_argument("--model", default="base")
    p.add_argument("--name", default="run1")


def _add_train(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--model",
        default="base",
        help=f"one of {', '.join(VARIANTS)} (or n/s/b/m/l/xl)",
    )
    p.add_argument("--data", required=True, help="dataset dir (images/ + labels.txt)")
    p.add_argument("--config", default=None, help="YAML overriding the defaults")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--project", default="runs")
    p.add_argument("--name", default="exp")
    p.add_argument(
        "--init-ckpt",
        default=None,
        help="initialize model weights from a checkpoint before training",
    )
    p.add_argument(
        "--finetune",
        action="store_true",
        help="hold the loss schedule where the base checkpoint ended "
        "(alignment warmup off, SGM at full weight). Required when "
        "continuing a converged model, otherwise the anti-collapse "
        "warmup fights an already-aligned model (measured: -14.4 pts).",
    )
    p.add_argument(
        "--aug-level", default=None, choices=["digital", "light", "none"]
    )
    p.add_argument(
        "--pad-mode", default=None, choices=["edge", "reflect", "black"]
    )
    p.add_argument("--amp-dtype", default=None, choices=["bf16", "fp16"])
    p.add_argument(
        "--resume",
        action="store_true",
        help="continue from <project>/<name>/last.pth with optimizer, "
        "scheduler, EMA, scaler, RNG, epoch and history intact",
    )
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-ema-eval", action="store_true")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--ctc-weight", type=float, default=None)
    p.add_argument("--align-weight", type=float, default=None)
    p.add_argument("--align-warmup-epochs", type=int, default=None)
    p.add_argument("--sgm-weight", type=float, default=None)
    p.add_argument(
        "--crop-jitter",
        type=float,
        default=None,
        help="detector-framing jitter as a fraction of crop size "
        "(0.10 cut reframing degradation from -6.5 to -1.1 points)",
    )
    p.add_argument("--align-content-only", action="store_true")
    p.add_argument("--sgm-start-epoch", type=int, default=None)
    p.add_argument("--sgm-warmup-epochs", type=int, default=None)
    p.add_argument(
        "--trusted-legacy",
        action="store_true",
        help="load checkpoints produced before weights_only=True support; "
        "only do this for checkpoints you produced yourself",
    )
    _common(p)


def _add_val(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True, help="checkpoint path (best.pth or last.pth)")
    p.add_argument("--data", required=True, help="dataset dir (reuses the saved split if present)")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--trusted-legacy", action="store_true")
    _common(p)


def _add_predict(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True)
    p.add_argument("--source", required=True, help="image file or directory")
    p.add_argument(
        "-b", "--batch", type=int, default=32, help="batch size for directory input"
    )
    p.add_argument(
        "-o", "--out", default=None, help="CSV path for directory input"
    )
    p.add_argument(
        "--min-conf",
        type=float,
        default=0.90,
        help="rows below this are flagged REVIEW (default 0.90)",
    )
    p.add_argument("--no-amp", action="store_true")
    p.add_argument(
        "--on-error",
        default="raise",
        choices=["raise", "skip"],
        help="what to do with unreadable files in a directory",
    )
    p.add_argument("--trusted-legacy", action="store_true")
    p.add_argument(
        "--expected-sha256",
        default=None,
        help="require the checkpoint to have this SHA-256",
    )
    _common(p)


def _add_predict_onnx(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--release",
        required=True,
        help="directory containing release.json and the exported ONNX graphs",
    )
    p.add_argument("--source", required=True, help="image file or directory")
    p.add_argument("-b", "--batch", type=int, default=32)
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--min-conf", type=float, default=0.90)
    p.add_argument(
        "--providers",
        default=None,
        help="comma-separated ORT providers; default picks the best available",
    )


def _add_export(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ckpt", required=True)
    p.add_argument("--output", default=None, help="file or directory (with --all)")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument(
        "--bin", default="medium", help="bin name to export (ignored with --all)"
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="export every bin and write a release.json manifest",
    )
    p.add_argument("--trusted-legacy", action="store_true")


def _add_benchmark(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", default=None, help="PyTorch checkpoint to benchmark")
    g.add_argument("--release", default=None, help="exported ONNX release directory")
    p.add_argument(
        "--bin",
        default="medium",
        help="MSR bin name to time (any of the names in the release / ckpt)",
    )
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--iters", type=int, default=100, help="timed iterations after warmup")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--trusted-legacy", action="store_true")
    _common(p)


def _add_info(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="base", help=f"one of {', '.join(VARIANTS)}")


def _add_bins(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", required=True)


def _add_doctor(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "target",
        help="dataset directory (images/ + labels.txt) or checkpoint path",
    )


def _add_check(p: argparse.ArgumentParser) -> None:
    p.add_argument("ckpt")
