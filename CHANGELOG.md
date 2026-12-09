# Changelog

All notable changes to this project are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project adheres to [Semantic Versioning](https://semver.org/).

## [2.0.0] — 2026-12-09

Initial public release. Clean rebuild of the SVTRv2 engine on the svtrv3
layout. **Backwards-incompatible** with pre-v2 checkpoints unless loaded
through `svtrv2 check --trusted-legacy`.

### Added

- **Six registered model sizes**: `nano`, `small`, `base` (default),
  `medium`, `large`, `xlarge`. Short aliases `n`, `s`, `b`, `m`, `l`,
  `xl`. Legacy names (`svtrv2-s`, `svtrv2-m`, `svtrv2-l`, `svtrv2-x`)
  are aliased to the new ones.
- **Multi-Size Resizing (MSR)** with three shipped canvases
  (`96×240`, `96×304`, `96×408`), routed by raw aspect ratio.
  Width-stride-8 preserved so timesteps = `width // 8`.
- **Training-only Semantic Guidance Module (SGM)**; `forward()` used by
  the ONNX trace never touches SGM.
- **Two-phase loss**: focal CTC + uniform alignment warmup (decays over
  epochs) + SGM ramp.
- **Checkpoint schema v2** (`SCHEMA_VERSION=2`): carries full RNG state
  (Python, NumPy, torch CPU + all CUDA devices), optimizer, scheduler,
  scaler, EMA, patience counter, and the MSR bin spec. `--resume` is
  bit-exact.
- **Finetune mode** (`--init-ckpt --finetune [--config configs/finetune.yaml]`)
  that holds the schedule where a converged base ended and adopts its
  MSR canvases unless `--keep-active-bins` is passed.
- **Preflight memory check** at the widest MSR canvas before training;
  refuses to launch if the measured peak exceeds `gpu_safe_fraction` of
  the pool, with a suggested batch size.
- **Device autoresolve**: bf16 on Ampere+, fp16 on pre-Ampere (with
  `GradScaler`), AMP off on CPU. DGX Spark / GB10 unified-memory parts
  detected from SM count + total memory.
- **ONNX export with mandatory parity check**: one graph per MSR bin,
  SHA-256 digests in `release.json`, torch-vs-ORT max-diff asserted
  (not warned) at export time.
- **`OnnxReader`** that verifies release hashes at open, picks the best
  available execution provider (TensorRT → CUDA → CoreML → CPU), and
  caches one session per bin.
- **Group-safe splits**: `meter_id_of` extracts the physical-meter id
  from filename patterns (`C<timestamp>_<consumer>`, leading consumer
  number, `QMR` / `MMR` registers), so every photo of one meter stays
  in one split.
- **Augmentation**: display-specific corruptions (glare, washout, bloom,
  fade, moire) that attenuate without ever erasing. `keep_legible`
  blends outputs back toward the input until band dynamic range
  stays above `DEAD_RANGE=30`.
- **CLI**: `train`, `val`, `predict`, `predict-onnx`, `export`, `info`,
  `bins`, `doctor`, `check`.
- **Docs**: `docs/ARCHITECTURE.md` with module map, invariants, MSR
  table, loss schedule, resume-vs-finetune table, schema v2 table.
- **Security**: `read_checkpoint` with `weights_only=True` under a
  narrow numpy allowlist; YAML loader rejects duplicate/non-string keys
  and caps files at 1 MiB; ONNX releases are hash-verified on open.
- **Tests**: 56 CPU-only synthetic tests, no dataset required.

### Changed

- Full rewrite of the layout: flat `src/svtrv2/*.py` became eight
  subpackages (`cli`, `data`, `imaging`, `models`, `losses`, `decoding`,
  `engine`, `utils`) mirroring the svtrv3 reference.
- MIT license (previous drafts carried a `Proprietary` marker in
  `pyproject.toml` that did not match the `LICENSE` file).

### Removed

- Serving / orchestration surface (`docker/`, `helm/`, `model_repository/`,
  DVC pipelines, benchmark PDFs, demo scripts, inference zips). Those
  live at `../svtrv2-archive/` and are explicitly out of scope for this
  engine repository.
