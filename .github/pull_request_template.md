<!--
Thanks for contributing. Keep the baseline stable: new behavior behind a
flag, defaulting off. Tests stay CPU-only and dataset-free.
-->

## What

<!-- One-line summary. -->

## Why

<!-- What problem does this solve? Link an issue if there is one. -->

## How

<!-- How did you solve it? Point at the files that matter. -->

## Checklist

- [ ] `make test` passes locally.
- [ ] `ruff check src tests` is clean.
- [ ] If a new config flag is added, it defaults to off and is
      documented in `docs/ARCHITECTURE.md` / the README where relevant.
- [ ] If the ONNX graph can change, `svtrv2 export --all` still passes
      the torch-vs-ORT parity assertion.
- [ ] If the checkpoint schema changes, `SCHEMA_VERSION` is bumped and
      a migration path is noted in `CHANGELOG.md`.
