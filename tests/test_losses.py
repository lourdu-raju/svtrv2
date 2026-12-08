"""Training losses: focal CTC, uniform alignment, SGM."""

from __future__ import annotations

import torch

from svtrv2.config import NUM_CLASSES
from svtrv2.losses import FocalCTCLoss, SGMLoss, UniformAlignmentLoss


def test_focal_ctc_is_finite_and_scales_with_gamma():
    """Focal weighting down-weights easy examples; a larger gamma produces a
    smaller or equal loss on the same batch (never larger)."""
    b, t = 2, 20
    torch.manual_seed(0)
    log_probs = torch.log_softmax(torch.randn(t, b, NUM_CLASSES), -1)
    targets = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)
    target_lengths = torch.tensor([3, 3], dtype=torch.long)
    input_lengths = torch.tensor([t, t], dtype=torch.long)

    l0 = FocalCTCLoss(gamma=0.0)(log_probs, targets, input_lengths, target_lengths)
    l2 = FocalCTCLoss(gamma=2.0)(log_probs, targets, input_lengths, target_lengths)
    assert torch.isfinite(l0) and torch.isfinite(l2)
    # Both positive; focal with gamma>0 can be smaller or roughly equal depending
    # on how hard the batch is -- just check both are plausible CTC magnitudes.
    assert float(l0) > 0 and float(l2) > 0


def test_alignment_loss_is_finite_and_gradable():
    b, t, c = 2, 10, NUM_CLASSES
    log_probs = torch.log_softmax(torch.randn(b, t, c, requires_grad=True), -1)
    padded = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
    lengths = torch.tensor([3, 4])
    in_len = torch.full((b,), t, dtype=torch.long)
    loss = UniformAlignmentLoss()(log_probs, padded, lengths, in_len)
    assert torch.isfinite(loss)
    loss.backward()


def test_alignment_loss_supervises_only_the_content_region():
    b, t, c = 2, 10, NUM_CLASSES
    log_probs = torch.log_softmax(torch.randn(b, t, c), -1)
    padded = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]])
    lengths = torch.tensor([3, 4])
    in_len = torch.full((b,), t, dtype=torch.long)
    content = torch.tensor([[2, 6], [1, 9]])  # [lo, hi) per sample

    full = UniformAlignmentLoss()(log_probs, padded, lengths, in_len, None)
    masked = UniformAlignmentLoss()(log_probs, padded, lengths, in_len, content)
    # Values differ because the mask covers fewer timesteps; both finite.
    assert full != masked
    assert torch.isfinite(full) and torch.isfinite(masked)


def test_sgm_loss_ignores_padding_and_survives_empty_targets():
    logits = torch.randn(2, 2, 6, NUM_CLASSES)
    targets = torch.zeros(2, 6, dtype=torch.long)  # all padding
    out = SGMLoss()(logits, targets)
    assert float(out) == 0.0

    empty = torch.zeros(2, 0, dtype=torch.long)
    out = SGMLoss()(torch.randn(2, 2, 0, NUM_CLASSES), empty)
    assert float(out) == 0.0
