# Contributing

## Dev setup

```bash
pip install -e ".[dev,export]"
make test
```

## Conventions

- Tests stay **CPU-only and dataset-free** (synthetic fixtures) so CI is fast.
- Keep the model ONNX-exportable: no dynamic-output-size ops (e.g. adaptive
  pools), collapse height with `mean`, keep CTC decoding outside the graph.
- New features land behind config flags, defaulting off, so the baseline
  stays stable.
- One logical change per commit; conventional-commit prefixes (`feat:`,
  `fix:`, …).

## Layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map. In brief:

- `svtrv2.config` — charset, MSR bins, `TrainingConfig`
- `svtrv2.data` — manifest, splits, dataset, batching
- `svtrv2.imaging` — fit-pad, augmentations, MSR transform
- `svtrv2.models` — blocks, mixing, FRM, SGM, network, six variants
- `svtrv2.losses` — CTC (focal), alignment warmup, SGM
- `svtrv2.decoding` — codec, literal→reading postprocess
- `svtrv2.engine` — runtime, memory, optimizer, trainer, evaluator,
  predictor, exporter, ONNX reader, doctor
- `svtrv2.utils` — atomic writes, result types, checkpoint security
- `svtrv2.cli` — argparse + dispatch
