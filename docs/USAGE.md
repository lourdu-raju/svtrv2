# Usage guide

This is the step-by-step path for anyone picking up svtrv2 for the
first time. For a shape-and-API tour see [ARCHITECTURE.md](ARCHITECTURE.md).

> **Shortcut.** `svtrv2 quickstart --data DATA --model base --name run1`
> prints the whole sequence below with your paths substituted in.

---

## 0. Install

```bash
# CPU only
pip install -e ".[dev,export]"

# CUDA (matches your platform)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev,export]"
```

Sanity-check the install:

```bash
svtrv2 --version
svtrv2 info --model base
```

## 1. Prepare the dataset

```
<data_dir>/
  images/
    IMG_0001.jpg
    IMG_0002.jpg
    ...
  labels.txt        # "<filename><TAB><reading>" per line
```

`labels.txt` is TAB-separated. The reading is the digit string as it
appears on the glass (`"00012345"`, `"1234.5"`).

Group-safe splits use `svtrv2.data.meter_id_of` — all photos of one
physical meter stay in one split. The filename conventions it
understands are listed in `src/svtrv2/data/manifest.py`.

## 2. Sanity-check the dataset

```bash
svtrv2 doctor /path/to/data
```

Prints per-split counts, label-length distribution, charset coverage
and obvious issues (missing images, unreadable labels).

## 3. Fit MSR canvases to your data (optional but recommended)

```bash
svtrv2 bins --data /path/to/data
```

If the suggested edges differ from the shipped `[2.5, 3.1]`, update
`msr_bins` in your config. The shipped defaults were fitted to real
detector crops with `p10=2.19 / p50=2.80 / p90=3.35`.

## 4. Pick a model size

| when | pick |
|---|---|
| embedded CPU, high throughput | `nano` (3.1M infer params) |
| CPU serving | `small` (6.4M) |
| reference setup | **`base`** (13.6M) |
| GPU serving, deeper tail | `medium` (21.7M) |
| GPU training & serving | `large` (34.0M) |
| largest, clean + big dataset required | `xlarge` (54.9M) |

Short aliases work: `--model n|s|b|m|l|xl`.

## 5. Train

```bash
svtrv2 train --model base --data /path/to/data --name run1
```

Common overrides:

```bash
svtrv2 train --model base --data DATA --name run1 \
             --epochs 200 --batch 64 --lr 1e-3 \
             --device cuda:0
```

What the trainer does:

- Autoresolves the device (bf16 on Ampere+, fp16 on pre-Ampere, AMP off
  on CPU; `--device cpu` or `cuda:N` to override).
- Runs a **preflight memory check** at the widest MSR canvas before any
  epoch, and refuses to launch if the measured peak would exceed
  `gpu_safe_fraction` of the pool (suggests a batch size).
- Writes checkpoints atomically to `<project>/<name>/{best,last}.pth`.
- Saves the resolved config + the group-safe split into
  `<project>/<name>/`.

### Resume (bit-exact)

```bash
svtrv2 train --model base --data DATA --name run1 --resume
```

Restores the optimizer, scheduler, AMP scaler, EMA, RNG snapshots
(Python/NumPy/torch CPU + every CUDA device), epoch counter and
patience from `last.pth`.

### Finetune a converged checkpoint

```bash
svtrv2 train --model base --data DATA --name run2 \
             --init-ckpt runs/run1/best.pth --finetune \
             --config configs/finetune.yaml
```

`--finetune` holds the loss schedule where the converged run ended:
alignment warmup off, SGM at full weight. The MSR canvases from the
init checkpoint are adopted unless you pass `--keep-active-bins`.

## 6. Evaluate

```bash
svtrv2 eval --ckpt runs/run1/best.pth --data /path/to/data
```

(`eval`, `evaluate`, `test` and `val` are the same subcommand.)

Prints per-split `n`, loss, exact-match accuracy, character accuracy
and CER.

## 7. Predict

One image:

```bash
svtrv2 predict --ckpt runs/run1/best.pth --source img.jpg
```

A directory → CSV:

```bash
svtrv2 predict --ckpt runs/run1/best.pth \
               --source photos/ -o out.csv \
               --min-conf 0.95
```

- The CSV has `filename, literal, reading, confidence, bin, flag`.
- Rows under `--min-conf` are flagged `REVIEW`.
- `--on-error skip` keeps going past unreadable files (default
  `raise`).

## 8. Export to ONNX

Per-bin release (recommended for serving):

```bash
svtrv2 export --ckpt runs/run1/best.pth --all --output release/
```

Writes one graph per MSR bin and a `release.json` with SHA-256 digests.
Export **asserts** torch-vs-ORT parity; a graph that drifts from the
PyTorch forward is refused, not warned.

## 9. Serve via ONNX Runtime

```bash
svtrv2 predict-onnx --release release/ --source photos/ -o out.csv
```

The reader verifies `release.json` hashes at open, picks the best
available execution provider (TensorRT → CUDA → CoreML → CPU, or set
`--providers CUDAExecutionProvider,CPUExecutionProvider`), and caches
one `InferenceSession` per bin.

## 10. Benchmark

PyTorch:

```bash
svtrv2 benchmark --ckpt runs/run1/best.pth --bin medium --iters 200
```

ONNX release:

```bash
svtrv2 benchmark --release release/ --bin medium --iters 200
```

Prints mean latency and throughput at the chosen bin and batch size.

---

## Reference: every subcommand

| command | aliases | purpose |
|---|---|---|
| `quickstart` | | print the end-to-end command sequence for a dataset |
| `info` | | variant shape, parameter count, MSR timesteps |
| `doctor` | | dataset or checkpoint sanity report |
| `bins` | | aspect-ratio percentiles + suggested MSR edges |
| `train` | `fit` | train / resume / finetune |
| `val` | `eval`, `evaluate`, `test` | per-split loss + exact/char/CER |
| `predict` | `read`, `infer` | PyTorch inference, one image or a folder |
| `predict-onnx` | `onnx`, `predict-ort` | ORT inference against a release |
| `export` | | ONNX export; `--all` writes a release with SHA-256s |
| `benchmark` | `bench` | throughput/latency for a checkpoint or release |
| `check` | | hash + summarize a checkpoint |

Every subcommand has `--help` with its own examples.
