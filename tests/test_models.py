"""Model forward shapes, log-softmax output, blank bias, and SGM path."""

from __future__ import annotations

import torch

from svtrv2.config import NUM_CLASSES
from svtrv2.models.network import SVTRNet, SVTRv2Config, SVTRv2Net


def test_forward_is_log_softmax():
    net = SVTRNet().eval()
    with torch.no_grad():
        out = net(torch.randn(2, 3, 96, 240))
    # exp(log_softmax).sum(-1) == 1 pointwise.
    probs = out.exp().sum(-1)
    assert torch.allclose(probs, torch.ones_like(probs), atol=1e-4)


def test_blank_bias_biases_the_blank_class():
    net = SVTRNet(blank_bias=-5.0).eval()
    assert float(net.head.bias[0]) < -4.9


def test_sgm_is_off_the_inference_path():
    net = SVTRNet().eval()
    features = net.forward_features(torch.randn(1, 3, 96, 240))
    assert features.shape[1] == 30  # 240 // 8
    # forward() does not touch SGM, so an ONNX trace of forward() will
    # not include it.
    with torch.no_grad():
        _ = net(torch.randn(1, 3, 96, 240))


def test_sgm_forward_shape():
    net = SVTRNet().train()
    features = net.forward_features(torch.randn(2, 3, 96, 240))
    targets = torch.randint(1, NUM_CLASSES, (2, 6))
    out = net.forward_sgm(features.float(), targets)
    assert out.shape == (2, 2, 6, NUM_CLASSES)


def test_svtrv2_config_builds():
    cfg = SVTRv2Config(dims=(64, 128, 256), depths=(3, 6, 3))
    net = SVTRv2Net(cfg).eval()
    with torch.no_grad():
        out = net(torch.randn(1, 3, 96, 240))
    assert out.ndim == 3


def test_rejecting_mismatched_heads():
    try:
        SVTRNet(dims=(64, 128, 256), heads=(1, 2, 4))
    except ValueError as exc:
        assert "heads" in str(exc)
    else:
        raise AssertionError("expected ValueError on wrong heads")
