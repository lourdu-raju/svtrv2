# Security Policy

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Email the
maintainer at the address listed on the GitHub profile
([@lourdu-raju](https://github.com/lourdu-raju)) with:

- a short description of the issue,
- steps to reproduce (ideally a minimal script or payload),
- the commit hash or release you tested against.

You can expect an acknowledgement within 72 hours. Once a fix is prepared
I will coordinate the disclosure window with the reporter.

## Supported versions

| Version | Status  |
|---------|---------|
| 2.x     | ✅ supported, current line |
| older   | ❌ out of scope |

## Threat model and hardening

SVTRv2 is a training/inference library. It is **not** a network service,
and it is not intended to be exposed to untrusted callers directly. The
assets worth protecting are the host machine running training or export,
the training data, and the produced checkpoints and ONNX graphs.

The following untrusted inputs are handled with explicit hardening:

### 1. Checkpoints (`.pth` files)

- Loaded by `svtrv2.utils.security.read_checkpoint` with
  `torch.load(weights_only=True)` — arbitrary `pickle` globals cannot be
  reached from a malicious file.
- A **narrow allowlist** (`_safe_globals`) permits exactly the numpy
  classes we actually serialise for RNG state: `np.ndarray`, `np.dtype`,
  the concrete `UInt32DType` / `UInt64DType` wrappers, and
  `np._core.multiarray._reconstruct` / `_scalar`. Nothing else is
  deserialised.
- A `trusted_legacy=True` flag is available for pre-v2 checkpoints that
  the operator can vouch for; it falls back to the full pickle loader
  and is opt-in only, never the default.
- Every exported ONNX bin has a SHA-256 digest in `release.json`; the
  ONNX reader verifies that hash on `open`, so a swapped graph on disk
  is rejected before any inference runs.
- `svtrv2 check <ckpt>` prints the schema, model config and a content
  hash so you can confirm what you have before feeding it anywhere.

### 2. YAML configs

- Loaded with a `UniqueSafeLoader` that **rejects duplicate keys** and
  **non-string keys**.
- Files above **1 MiB are refused** before parsing — YAML billion-laughs
  style amplification is capped by size, not by heuristic.
- No `!!python/...` tags are reachable; the loader is a safe loader.

### 3. Images (dataset or CLI `--source`)

- Decoded with OpenCV; invalid files return `None` and are counted,
  never raised as uncaught exceptions mid-batch.
- Albumentations is used for geometric/photometric transforms only; no
  pickled transform specs are accepted from configs.

### 4. Downloaded / extracted archives

Downloaded files and extracted archives are **not** processed by this
library directly. If you script around it, follow the usual rules:
place each extracted tree in its own empty directory, do not run any
interpreter from inside it, and pass paths as arguments to your tools.

## What this package does **not** do

- No network calls at import, train or predict time. No telemetry.
- No automatic model download. Checkpoints are files you provide.
- No arbitrary-code hooks loaded from config strings.

## Recommended operational hygiene

- Keep PyTorch pinned to the version range in `pyproject.toml` or
  newer; the `weights_only` loader has improved repeatedly.
- Use `svtrv2 check <ckpt>` on any checkpoint you did not produce
  yourself before loading it for training or export.
- Pin your ONNX runtime, and use `svtrv2 predict-onnx --release <dir>`
  so the hash check runs on every open.
