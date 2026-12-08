"""Argument parser for ``svtrv2``: one subcommand per engine entry point."""

from __future__ import annotations

import argparse

from ..models.variants import VARIANTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svtrv2", description="SVTRv2 digital meter OCR"
    )
    parser.add_argument("--version", action="store_true", help="print version and exit")
    sub = parser.add_subparsers(dest="command")

    _add_train(sub.add_parser("train", help="train or continue a model"))
    _add_val(sub.add_parser("val", help="evaluate a checkpoint"))
    _add_predict(sub.add_parser("predict", help="read one image or a folder"))
    _add_predict_onnx(sub.add_parser("predict-onnx", help="read via an exported release"))
    _add_export(sub.add_parser("export", help="export ONNX for one bin or all bins"))
    _add_info(sub.add_parser("info", help="show a variant's shape and parameter count"))
    _add_bins(sub.add_parser("bins", help="measure a dataset and suggest MSR bin edges"))
    _add_doctor(sub.add_parser("doctor", help="dataset and checkpoint sanity checks"))
    _add_check(sub.add_parser("check", help="hash and summarize a checkpoint"))
    return parser


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--device", default=None, help="cuda, cuda:N, cpu, auto (default auto)"
    )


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
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", required=True)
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


def _add_info(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", default="base")


def _add_bins(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", required=True)


def _add_doctor(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "target",
        help="dataset directory (images/ + labels.txt) or checkpoint path",
    )


def _add_check(p: argparse.ArgumentParser) -> None:
    p.add_argument("ckpt")
