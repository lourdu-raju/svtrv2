"""Single-bin batches: a batch is one canvas size.

Bins have different widths so images from two bins cannot be stacked.
Keeping a batch inside one bin also means ``torch.compile`` sees exactly
``len(bins)`` static shapes instead of a dynamic one.
"""

from __future__ import annotations

import random
from collections.abc import Iterator

import torch
from torch.utils.data import Sampler

from .dataset import MeterDataset


class MSRBatchSampler(Sampler):
    """Yield batches drawn from a single MSR bin, shuffled per epoch."""

    def __init__(
        self,
        dataset: MeterDataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = True,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._cache: list[list[int]] | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch
        self._cache = None

    def _batches(self) -> list[list[int]]:
        if self._cache is not None:
            return self._cache
        rng = random.Random(self.seed + self.epoch)
        batches: list[list[int]] = []
        for indices in self.dataset.bin_to_indices.values():
            idx = list(indices)
            if not idx:
                continue
            if self.shuffle:
                rng.shuffle(idx)
            for start in range(0, len(idx), self.batch_size):
                chunk = idx[start : start + self.batch_size]
                if len(chunk) < self.batch_size and self.drop_last:
                    continue
                batches.append(chunk)
        if self.shuffle:
            rng.shuffle(batches)
        self._cache = batches
        return batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())

    def __len__(self) -> int:
        return len(self._batches())


def collate_fn(batch):
    """Stack a single-bin batch.

    Returns ``(images, flat_targets, lengths, labels, padded_targets,
    bin_name, content_spans)``.  ``flat`` is what ``nn.CTCLoss`` wants;
    ``padded`` is the right-padded ``(B, L)`` form the semantic guidance
    module and the alignment warmup consume.
    """
    imgs, targets, lengths, labels, bin_names, spans = zip(*batch, strict=True)
    images = torch.stack(imgs, 0)
    flat = torch.cat(targets, 0) if targets else torch.zeros(0, dtype=torch.long)

    max_len = max((len(t) for t in targets), default=0)
    padded = torch.zeros(len(targets), max_len, dtype=torch.long)
    for i, t in enumerate(targets):
        padded[i, : len(t)] = t

    return (
        images,
        flat,
        torch.tensor(lengths, dtype=torch.long),
        list(labels),
        padded,
        bin_names[0],
        torch.tensor(spans, dtype=torch.long),
    )
