"""Train -> predict -> export round-trip; resume restores state; preflight on CPU."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from svtrv2.config import DEFAULT_MSR_BINS, load_config
from svtrv2.decoding.codec import CTCCodec
from svtrv2.engine.checkpoints import load_checkpoint, summarize_checkpoint
from svtrv2.engine.predictor import predict_image, transform_for
from svtrv2.engine.runtime import resolve_device, seed_all


def _cfg_for_smoke(bins, epochs: int = 1) -> dict:
    return load_config(
        None,
        model="nano",
        msr_bins=list(bins),
        epochs=epochs,
        batch=4,
        workers=0,
        pin_memory=False,
        amp=False,
        compile=False,
        warmup_epochs=0,
        align_warmup_epochs=1,
        sgm_start_epoch=100,  # keep SGM off for the 1-epoch smoke
        seed=0,
        split=(0.5, 0.25, 0.25),
        patience=5,
        device="cpu",
    )


def test_train_predict_roundtrip(tmp_path, tmp_dataset):
    seed_all(0)
    from svtrv2.engine.trainer import fit

    cfg = _cfg_for_smoke(DEFAULT_MSR_BINS)
    best = fit("nano", str(tmp_dataset), cfg, project=str(tmp_path), name="smoke")
    best_path = Path(best)
    assert best_path.is_file()

    summary = summarize_checkpoint(best_path)
    assert summary["model"] == "nano"
    assert summary["dims"] == (64, 128, 192)

    net, ckpt = load_checkpoint(best_path, torch.device("cpu"))
    transform = transform_for(ckpt)
    codec = CTCCodec()

    # Predict on one image from the dataset; we only check the shape of
    # the result, not its content (one epoch of CPU training).
    img = next((tmp_dataset / "images").iterdir())
    pred = predict_image(net, img, codec, torch.device("cpu"), transform, amp=False)
    assert isinstance(pred.literal, str)
    assert 0.0 <= pred.confidence <= 1.0


def test_resume_restores_epoch_and_history(tmp_path, tmp_dataset):
    seed_all(0)
    from svtrv2.engine.trainer import fit

    cfg = _cfg_for_smoke(DEFAULT_MSR_BINS, epochs=1)
    fit("nano", str(tmp_dataset), cfg, project=str(tmp_path), name="resume")

    # Continue to epoch 2 with resume=True.
    cfg2 = _cfg_for_smoke(DEFAULT_MSR_BINS, epochs=2)
    cfg2["resume"] = True
    fit("nano", str(tmp_dataset), cfg2, project=str(tmp_path), name="resume")

    hist = json.loads((tmp_path / "resume" / "history.json").read_text())
    assert hist[-1]["epoch"] == 2
    assert len(hist) == 2


def test_resume_without_a_checkpoint_fails_loudly(tmp_path, tmp_dataset):
    from svtrv2.engine.trainer import fit

    cfg = _cfg_for_smoke(DEFAULT_MSR_BINS)
    cfg["resume"] = True
    try:
        fit("nano", str(tmp_dataset), cfg, project=str(tmp_path), name="nope")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError on missing last.pth")


def test_runtime_resolves_devices():
    d = resolve_device("cpu")
    assert d.type == "cpu"
    d_auto = resolve_device("auto")
    assert d_auto.type in {"cpu", "cuda"}
    try:
        resolve_device("mps")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError on unsupported device")
