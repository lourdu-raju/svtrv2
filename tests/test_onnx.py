"""ONNX export + torch-vs-ORT parity; skipped if onnxruntime is missing."""

from __future__ import annotations

import torch

from svtrv2.engine.exporter import export_onnx
from svtrv2.models.variants import build_model

pytest = __import__("pytest")
try:
    import onnxruntime  # noqa: F401
except ImportError:
    HAVE_ORT = False
else:
    HAVE_ORT = True


@pytest.mark.skipif(not HAVE_ORT, reason="onnxruntime not installed")
def test_onnx_parity(tmp_path):
    net = build_model("nano").eval()
    out = tmp_path / "nano.onnx"
    export_onnx(net, 96, 240, output=str(out), opset=18, tolerance=1e-3)
    assert out.is_file()
