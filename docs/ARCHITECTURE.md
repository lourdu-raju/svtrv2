# Architecture

## What this engine is

A CTC OCR recognizer for **digital** utility meters -- seven-segment LCD
and LED registers photographed through a transparent enclosure. The
model is SVTRv2 (arXiv 2411.15858v2) with a training-only Semantic
Guidance Module and three Multi-Size Resizing canvases. One set of
weights serves all three canvases, routed by raw aspect ratio.

```
raw crop  ->  MSR bin select  ->  fit_pad (edge)  ->  SVTRNet.forward
              (by aspect ratio)   -> normalize       -> log_softmax
              -> one of 3 canvases                   -> CTC decode
```

## Module map

| package | files | responsibility |
|---|---|---|
| `svtrv2.config` | `config.py` | Charset, MSR bins, `TrainingConfig`, `load_config` |
| `svtrv2.data` | `records`, `manifest`, `splits`, `geometry`, `dataset`, `batching`, `loaders` | Read labels, group by meter_id, assign MSR bin per image, batch within bin |
| `svtrv2.imaging` | `sources`, `transforms`, `augment`, `jitter` | fit-pad, display augmentations, detector jitter, `MSRTransform` |
| `svtrv2.models` | `blocks`, `mixing`, `frm`, `sgm`, `network`, `variants` | Six sizes, three stages of Local/Global mixing, FRM, CTC head, SGM |
| `svtrv2.losses` | `ctc`, `align`, `sgm` | Focal-CTC, uniform-alignment warmup, semantic-guidance CE |
| `svtrv2.decoding` | `codec`, `postprocess` | CTC decode, literal→reading convention |
| `svtrv2.engine` | `runtime`, `memory`, `optimization`, `objective`, `checkpoints`, `trainer`, `evaluator`, `predictor`, `exporter`, `onnx_reader`, `doctor`, `run`, `progress` | Everything orchestration-shaped |
| `svtrv2.utils` | `artifacts`, `results`, `security` | Atomic writes, `Prediction` dataclass, `weights_only=True` checkpoint load |
| `svtrv2.cli` | `parser`, `commands` | argparse + dispatch |

## Structural invariants

These are the rules the paper is specific about, and which a looser
implementation tends to get wrong:

1. **A mixing block is local or global, never both.** Local mixing is
   two consecutive grouped convolutions with no normalization or
   activation between them; global mixing is MHSA.
2. **Heads = groups = D_i / 32.** All variant dims are multiples of 32.
3. **No positional encoding anywhere.** This is what lets one set of
   weights accept all three MSR canvas sizes.
4. **W/8 timesteps** (one stride-2 in height at `merge1`, one stride-2
   in width at `merge2`). Meter labels are 5-7 characters so T/L ~= 5,
   which is well above CTC's 2L-1 requirement for repeat digits.
5. **The semantic guidance module is train-only.** `forward` never
   touches it; an exported ONNX graph carries none of it.

## The six variants

Width and depth scale together; every width is a multiple of 32; drop
path escalates with size.

| name | dims | depths | drop_path | notes |
|---|---|---|---|---|
| nano | (64, 128, 192) | (2, 3, 2) | 0.02 | Embedded CPUs, high throughput |
| small | (64, 128, 256) | (3, 6, 3) | 0.05 | CPU serving |
| **base** | (96, 192, 384) | (3, 6, 3) | 0.08 | Reference |
| medium | (128, 256, 384) | (3, 6, 6) | 0.10 | Deeper final stage |
| large | (128, 256, 512) | (6, 6, 6) | 0.12 | GPU training & serving |
| xlarge | (160, 320, 640) | (6, 8, 6) | 0.15 | Largest; needs a big clean dataset |

Parameter counts are reported at build time (`svtrv2 info --model <v>`).

## Multi-Size Resizing

Three canvases, routed by raw aspect ratio:

| bin | height | width | timesteps | aspect range |
|---|---|---|---|---|
| short | 96 | 240 | 30 | `[0.0, 2.5)` |
| medium | 96 | 304 | 38 | `[2.5, 3.1)` |
| long | 96 | 408 | 51 | `[3.1, ∞)` |

The MSR batch sampler keeps each batch inside one bin so widths stack and
`torch.compile` sees exactly three static shapes.

Edges are a *starting* set, fitted to production detector crops
(p10=2.19 / p50=2.80 / p90=3.35). Refit to your own data with
`svtrv2 bins --data <dir>` and update the recipe.

## Two-phase loss schedule

- **CTC** (`svtrv2.losses.ctc`) is the main objective throughout, with
  `blank_bias=-2.0` on the output head to prevent early blank collapse.
- **Uniform-alignment warmup** (`svtrv2.losses.align`) decays linearly to
  zero over `align_warmup_epochs`, giving the visual classifier a direct
  non-blank signal at every valid timestep during the first epochs. Set
  `align_content_only=true` to supervise only the content region and leave
  fit-pad's padding unsupervised.
- **SGM** (`svtrv2.losses.sgm`) ramps in from `sgm_start_epoch` over
  `sgm_warmup_epochs`, once the visual path is already emitting digits.
  Train-only.
- `finetune=true` skips both schedules and holds the state a converged
  run ends in.

## Augmentation

Each sample picks **one** display-specific corruption (`A.OneOf`, p=0.65)
plus mild geometry / brightness / noise. The display set covers the
dominant failure modes:

- `glare` — specular hotspot from the cover, scaled to panel headroom
- `viewing_angle_washout` — contrast collapse past the LCD viewing cone
- `backlight_bloom` — segment bleed, polarity-aware (emissive vs
  reflective)
- `segment_fade` — attenuates a segment, never erases it
- `moire` — periodic interference from photographing a pixel grid

The rule the module enforces in code: **augmentation attenuates, it
never erases**. `keep_legible` blends `glare` and `washout` back toward
the original until every digit group's dynamic range stays above
`DEAD_RANGE=30`.

## Group-safe splits

`meter_id_of` recovers the physical-meter / consumer id from the
filename via regex (timestamp prefix, leading consumer number, QMR/MMR
register ids). Every photo of one meter stays in one split so near-
duplicate repeat photos do not inflate validation.

## Resume vs fine-tune

| flag | what it does |
|---|---|
| `--resume` | Continue `<project>/<name>/last.pth` with optimizer, scheduler, scaler, EMA, RNG, epoch and history intact. Fails loudly if `last.pth` is missing. |
| `--init-ckpt PATH` | Load weights into a *fresh* training run (new optimizer/scheduler/epoch budget). Adopts the checkpoint's MSR bin geometry unless `keep_active_bins=true`. |
| `--finetune` | Hold the loss schedule where the base run ended (alignment warmup off, SGM at full weight). Pair with `--init-ckpt`. |

## Inference

- `svtrv2 predict`: PyTorch inference with AMP auto-selected by device
  (bf16 on Ampere+ CUDA, fp16 on pre-Ampere, off on CPU). Streams
  directories with bounded memory, batching per bin.
- `svtrv2 predict-onnx`: Serving against an exported `release.json`
  directory. One ORT session per bin; execution providers auto-picked
  (TensorRT → CUDA → CoreML → CPU).

## Checkpoint schema

Schema v2 carries everything needed for bit-exact resume:

| field | content |
|---|---|
| `model_name`, `model_config` | Variant, dims, depths, bins, pad_mode |
| `model_state`, `ema_state`, `ema_decay`, `ema_updates` | Live weights and EMA |
| `optimizer_state`, `scheduler_state`, `scaler_state` | Trainer state (last.pth only) |
| `rng_state` | Python / NumPy / torch (CPU and every CUDA device) |
| `epoch`, `best`, `wait`, `history` | Progress bookkeeping |
| `config` | The full training recipe at save time |
| `metrics`, `val_acc` | Latest validation metrics |

Loads default to `weights_only=True`; opt into the pre-safety pickle via
`--trusted-legacy` and only for checkpoints you produced yourself.
