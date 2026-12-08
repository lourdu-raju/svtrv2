"""ONNX export per MSR bin, with a mandatory torch<->onnxruntime parity check.

Width is fixed (dynamic batch only): fixed-width graphs export and run
far more reliably under TensorRT than fully-dynamic widths.  Export one
graph per bin and route at inference time by aspect ratio.

The parity check is an *assertion*, not a try/except that tucks failure
behind a warning.  A diff over the tolerance means the exported graph is
different from the eager model and should not be shipped.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from ..utils.artifacts import write_json
from ..utils.security import file_sha256
from .checkpoints import load_checkpoint

log = logging.getLogger(__name__)


def export_onnx(
    net: nn.Module,
    img_h: int,
    img_w: int,
    output: str | Path = "svtrv2.onnx",
    opset: int = 18,
    *,
    check: bool = True,
    tolerance: float = 1e-3,
) -> str:
    """Export ``net`` to ONNX at ``(img_h, img_w)`` and verify parity."""
    net = net.cpu().eval()
    dummy = torch.randn(1, 3, img_h, img_w)
    output = str(output)

    torch.onnx.export(
        net,
        dummy,
        output,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )
    size_mb = Path(output).stat().st_size / 1024 / 1024
    with torch.no_grad():
        out = net(dummy)
    log.info(
        "exported %s (%.1f MB) input 1x3x%dx%d output 1x%dx%d",
        output,
        size_mb,
        img_h,
        img_w,
        out.shape[1],
        out.shape[2],
    )

    if check:
        import numpy as np
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(output), providers=["CPUExecutionProvider"]
        )
        ort_out = sess.run(None, {"image": dummy.numpy()})[0]
        diff = float(np.max(np.abs(out.numpy() - ort_out)))
        if diff > tolerance:
            raise RuntimeError(
                f"ONNX parity failed for {output}: max|diff|={diff:.2e} > "
                f"tolerance {tolerance:.2e}"
            )
        log.info("parity %s max|diff|=%.2e [ok]", output, diff)
    return output


def run_export(
    ckpt_path: str,
    output: str | None = None,
    opset: int = 18,
    bin_name: str = "medium",
    *,
    trusted_legacy: bool = False,
) -> str:
    """Export one MSR canvas from a checkpoint."""
    net, ckpt = load_checkpoint(
        ckpt_path, torch.device("cpu"), trusted_legacy=trusted_legacy
    )
    bins = {str(b["name"]): b for b in (ckpt["model_config"] or {}).get("msr_bins") or []}
    if not bins:
        from ..config import DEFAULT_MSR_BINS

        bins = {str(b["name"]): b for b in DEFAULT_MSR_BINS}
    if bin_name not in bins:
        raise ValueError(
            f"unknown MSR bin {bin_name!r}; expected one of {sorted(bins)}"
        )
    b = bins[bin_name]
    output = output or f"{Path(ckpt_path).stem}-{bin_name}.onnx"
    return export_onnx(net, int(b["height"]), int(b["width"]), output, opset)


def export_release(
    ckpt_path: str,
    output_dir: str | Path = ".",
    opset: int = 18,
    *,
    trusted_legacy: bool = False,
) -> dict[str, Any]:
    """Export every bin and emit a ``release.json`` manifest with SHA-256s."""
    net, ckpt = load_checkpoint(
        ckpt_path, torch.device("cpu"), trusted_legacy=trusted_legacy
    )
    bins = (ckpt["model_config"] or {}).get("msr_bins") or []
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for b in bins:
        name = out_dir / f"{Path(ckpt_path).stem}-{b['name']}.onnx"
        export_onnx(net, int(b["height"]), int(b["width"]), name, opset)
        entries.append(
            dict(
                bin=str(b["name"]),
                height=int(b["height"]),
                width=int(b["width"]),
                timesteps=int(b["timesteps"]),
                max_ar=float(b["max_ar"]),
                onnx=str(name),
                sha256=file_sha256(name),
                size_mb=round(Path(name).stat().st_size / 1024 / 1024, 2),
            )
        )

    manifest = dict(
        checkpoint=str(Path(ckpt_path).expanduser()),
        checkpoint_sha256=file_sha256(ckpt_path),
        variant=str(ckpt.get("model_name", "?")),
        epoch=int(ckpt.get("epoch", 0)),
        opset=int(opset),
        num_classes=int(net.num_classes),
        charset="0123456789.",
        bins=entries,
    )
    write_json(out_dir / "release.json", manifest)
    return manifest


class Exporter:
    """Object wrapper over ``export_release`` and ``run_export``."""

    def __init__(self, ckpt_path: str, opset: int = 18) -> None:
        self.ckpt_path = ckpt_path
        self.opset = opset

    def export(self, bin_name: str = "medium", output: str | None = None) -> str:
        return run_export(self.ckpt_path, output, self.opset, bin_name)

    def export_all(self, output_dir: str | Path = ".") -> list[str]:
        manifest = export_release(self.ckpt_path, output_dir, self.opset)
        return [e["onnx"] for e in manifest["bins"]]
