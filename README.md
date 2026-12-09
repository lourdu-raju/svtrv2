<h1 align="center">SVTRv2</h1>

<p align="center">
  <b>Digital meter OCR.</b> Reads the digit string from a pre-cropped seven-segment LCD/LED register.<br>
  Train, evaluate, read and export from one package, on GPU or CPU, in six sizes.
</p>

<p align="center">
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.3+" src="https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <img alt="Six model sizes" src="https://img.shields.io/badge/sizes-nano%20%E2%86%92%20xlarge-4fd1c5">
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-green"></a>
  <img alt="Paper" src="https://img.shields.io/badge/paper-arXiv%202411.15858-b31b1b">
  <img alt="Tests" src="https://img.shields.io/badge/tests-56%20passing-brightgreen">
</p>

<p align="center">
  Developed by <a href="https://github.com/lourdu-raju"><b>Lourdu Raju</b></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#model-sizes">Model sizes</a> ·
  <a href="#command-line">Command line</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="docs/USAGE.md">Usage guide</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
</p>

## Highlights

<table>
<tr>
<td width="33%" valign="top">

**Six sizes, one command**

`nano` to `xlarge`, ~3M to ~55M inference parameters. Pick one with
`--model`.

</td>
<td width="33%" valign="top">

**Multi-size resizing**

Three canvases, routed by raw aspect ratio. One set of weights accepts
all three. No positional encoding means no shape constants in the ONNX
graph.

</td>
<td width="33%" valign="top">

**GPU, CPU, DGX Spark**

The same commands run on CUDA, on unified-memory machines and on CPU,
with a memory check before training starts.

</td>
</tr>
<tr>
<td valign="top">

**Resume is bit-exact**

`--resume` restores optimizer, scheduler, scaler, EMA, RNG snapshots
and epoch counter from `last.pth`.

</td>
<td valign="top">

**Augmentation never erases**

Display-specific corruptions (glare, washout, bloom, fade, moire) that
attenuate without ever contradicting the label.

</td>
<td valign="top">

**ONNX export with parity check**

One graph per MSR bin, SHA-256s in a `release.json`, torch vs ORT
agreement verified (fails on mismatch, never warns).

</td>
</tr>
</table>

## Quick start

```bash
pip install -e ".[export]"
svtrv2 quickstart --data /path/to/dataset --model base --name run1   # prints the whole flow
```

Or run it directly:

```bash
svtrv2 doctor  /path/to/dataset                                      # sanity-check
svtrv2 bins    --data /path/to/dataset                                # fit MSR edges
svtrv2 train   --model base --data /path/to/dataset --name run1
svtrv2 eval    --ckpt runs/run1/best.pth --data /path/to/dataset
svtrv2 predict --ckpt runs/run1/best.pth --source /path/to/images -o out.csv
svtrv2 export  --ckpt runs/run1/best.pth --all --output release/
svtrv2 predict-onnx --release release/ --source /path/to/images -o out.csv
svtrv2 benchmark --ckpt runs/run1/best.pth --bin medium               # throughput
```

`eval`, `evaluate`, `test`, `val` are the same command; `read`, `infer`,
`predict` too; `bench` is `benchmark`. Full walk-through:
[docs/USAGE.md](docs/USAGE.md).

## How it works

```
raw crop ─► MSR bin select ─► fit_pad (edge) ─► SVTRNet.forward ─► CTC decode
            (by aspect)       → normalize       → log_softmax       → literal string
                                                                     → to_reading()
```

The recognizer transcribes the digits lit on the glass, left to right.
Convention (leading zeros, decimal point) lives in
`svtrv2.decoding.postprocess`, so one set of weights serves every
billing policy.

## Model sizes

Every size is the same network -- three stages of local/global mixing
blocks, feature rearrangement, CTC head, training-only semantic guidance
-- at a different width and depth. Dims are multiples of 32 so the
paper's `heads = D_i / 32` rule holds in every stage.

| variant | dims | depths | drop_path | summary |
|---|---|---|---|---|
| `nano`   | (64, 128, 192) | (2, 3, 2) | 0.02 | Embedded CPUs, very high throughput |
| `small`  | (64, 128, 256) | (3, 6, 3) | 0.05 | CPU serving |
| **`base`** | (96, 192, 384) | (3, 6, 3) | 0.08 | Reference size |
| `medium` | (128, 256, 384) | (3, 6, 6) | 0.10 | Deeper final stage |
| `large`  | (128, 256, 512) | (6, 6, 6) | 0.12 | GPU training and serving |
| `xlarge` | (160, 320, 640) | (6, 8, 6) | 0.15 | Largest; large clean dataset required |

Short aliases work: `--model n|s|b|m|l|xl`. `svtrv2 info --model <v>`
prints exact parameter counts and the three canvas timesteps.

## MSR canvases (shipped defaults)

| bin | height × width | timesteps | aspect range |
|---|---|---|---|
| `short`  | 96 × 240 | 30 | `[0.0, 2.5)` |
| `medium` | 96 × 304 | 38 | `[2.5, 3.1)` |
| `long`   | 96 × 408 | 51 | `[3.1, ∞)` |

Edges are fitted to production detector crops (p10=2.19 / p50=2.80 /
p90=3.35). Refit to your data with `svtrv2 bins` and edit
`configs/train.yaml`.

## Command line

Every subcommand has `--help` with its own examples; `svtrv2 quickstart`
prints the whole flow tailored to your paths.

| command | aliases | purpose |
|---|---|---|
| `quickstart`   |                              | print the end-to-end command sequence |
| `info`         |                              | variant shape, parameter count, MSR timesteps |
| `doctor`       |                              | dataset or checkpoint sanity report |
| `bins`         |                              | aspect-ratio percentiles + suggested MSR edges |
| `train`        | `fit`                        | train / resume / finetune |
| `val`          | `eval`, `evaluate`, `test`   | per-split loss + exact/char/CER |
| `predict`      | `read`, `infer`              | PyTorch inference, one image or a folder |
| `predict-onnx` | `onnx`, `predict-ort`        | ORT inference against a release |
| `export`       |                              | ONNX export; `--all` writes a release with SHA-256s |
| `benchmark`    | `bench`                      | throughput/latency for a checkpoint or release |
| `check`        |                              | hash + summarize a checkpoint |

```bash
svtrv2 train         --model base --data DATA --name run1
svtrv2 train         --model base --data DATA --name run1 --resume
svtrv2 train         --model base --data DATA --name run2 \
                     --init-ckpt runs/run1/best.pth --finetune \
                     --config configs/finetune.yaml
svtrv2 eval          --ckpt runs/run1/best.pth --data DATA
svtrv2 predict       --ckpt runs/run1/best.pth --source img_or_dir -o readings.csv
svtrv2 predict-onnx  --release release/ --source img_or_dir -o readings.csv
svtrv2 export        --ckpt runs/run1/best.pth --all --output release/
svtrv2 benchmark     --ckpt runs/run1/best.pth --bin medium --iters 200
svtrv2 info          --model xl
svtrv2 bins          --data DATA
svtrv2 doctor        DATA          # or a checkpoint path
svtrv2 check         runs/run1/best.pth
```

- `--resume` continues from `<project>/<name>/last.pth` with the
  optimizer, scheduler, EMA, scaler, RNG and history intact. Fails
  loudly if the file is missing.
- `--init-ckpt PATH` starts a *fresh* training run initialised from
  those weights (new optimizer, new epoch budget). The checkpoint's
  canvas geometry is adopted unless `--keep-active-bins` is passed.
- `--finetune` holds the loss schedule where a converged run ended:
  alignment warmup off, SGM at full weight. Required when continuing a
  converged checkpoint.

## Devices

Device selection is explicit; no silent fallbacks.

```
--device auto      cuda when present, else cpu       (default)
--device cpu       force CPU
--device cuda      first CUDA device; errors if absent
--device cuda:N    the Nth CUDA device
```

Mixed precision follows the device: **bf16** on Ampere and later,
**fp16** on pre-Ampere (with gradient scaling), off on CPU. Unified-
memory parts (GB10 / DGX Spark) are detected from SM count and total
memory; the memory preflight sizes to the widest MSR canvas and refuses
to start if the measured peak exceeds `gpu_safe_fraction` of the pool.

## Python API

```python
import svtrv2

# Train
svtrv2.fit(
    variant="base",
    data_dir="/path/to/dataset",
    cfg=svtrv2.load_config("configs/train.yaml"),
    project="runs",
    name="run1",
)

# Read one image
net, ckpt = svtrv2.load_checkpoint("runs/run1/best.pth", svtrv2.resolve_device("auto"))
tf = svtrv2.engine.predictor.transform_for(ckpt)
pred = svtrv2.predict_image(net, "img.jpg", svtrv2.CTCCodec(), net.device, tf)
print(pred.literal, "->", pred.reading, "@", pred.confidence)

# Export
svtrv2.export_release("runs/run1/best.pth", output_dir="release")
```

## Augmentation

Derived from documented failure modes for seven-segment capture --
specular reflection, contrast collapse at oblique viewing angles,
segment bleeding, non-uniform illumination, lens blur, auto-exposure,
day-vs-night -- not from a generic image-classifier recipe.

| op | models |
|---|---|
| `glare` | saturating elliptical hotspot off the enclosure |
| `viewing_angle_washout` | contrast collapse past the LCD viewing cone |
| `backlight_bloom` | polarity-aware segment bleed (emissive vs reflective) |
| `segment_fade` | aging/under-driven segment -- faint, never erased |
| `moire` | pixel/segment grid interference |

One display effect per sample (`A.OneOf`, p=0.65); stacking them would
produce images no camera would ever produce. Augmentation **attenuates,
it never erases**: `keep_legible` blends outputs back toward the input
until every digit group's dynamic range stays above `DEAD_RANGE=30`.

## Dataset format

```
<data_dir>/
  images/
  labels.txt        # "filename<TAB>reading" per line
```

`meter_id` is recovered from the filename by `svtrv2.data.meter_id_of`
(timestamp prefix, leading consumer number, QMR/MMR register ids). Every
photo of one physical meter stays in one split.

## Tests

```bash
make test
```

CPU-only and fully synthetic -- the suite renders its own seven-segment
images, so no dataset is required.

## Security

See [SECURITY.md](SECURITY.md) for the threat model and reporting process. In
short: checkpoints are loaded with `torch.load(weights_only=True)` under a
tight numpy allowlist, YAML configs with a duplicate-key-rejecting safe
loader bounded at 1 MiB, and ONNX releases carry SHA-256 digests that are
verified at open time.

## Citation

If you use this code or its results in your work, please cite it:

```bibtex
@software{raju_svtrv2_2026,
  author  = {Lourdu Raju},
  title   = {{SVTRv2}: Digital-Meter OCR with Multi-Size Resizing},
  year    = {2026},
  url     = {https://github.com/lourdu-raju/svtrv2},
  version = {2.0.0}
}
```

See also [CITATION.cff](CITATION.cff).

## Author

**Lourdu Raju** — design, implementation, training recipe, release
engineering. Reach out via [GitHub](https://github.com/lourdu-raju) or
the repository's issue tracker.

## License

MIT. See [LICENSE](LICENSE).
