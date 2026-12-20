# PerturbationSplit RC1 — release notes

Synthetic perturbation-signal audit bench: separates background
expression fit from true perturbation-effect recovery. Synthetic data
only; results say nothing about real biology or clinical validity.
See `docs/LIMITATIONS.md` for the full limits.

- Spec version: 1.0.0 (`PROJECT_BOOK.md` frozen contract)
- Package version: 1.0.0rc1
- Build date: 2026-12-20
- Source commit (git HEAD at build time): `3546ae02ce7a58fbe9192f272b50233f21d43dda`
- License: MIT (`LICENSE`)

## What's included

This zip contains the tracked source tree at the build commit:
`src/perturbationsplit/` (generator, metrics, audit, I/O, reports, UI
state/charts), `app.py` (Streamlit UI), the CLI
(`python -m perturbationsplit generate|evaluate|verify`), `tests/`,
`scripts/` (1000-case gate, reproducibility, benchmark, screenshot
capture, release build/verify), `schemas/`, `docs/` (methods,
limitations, prior art, screenshots), `artifacts/` (gate, repro and
benchmark results as JSON + Markdown), `fixtures/`, `README.md`,
`CHANGELOG.md`, `ENVIRONMENT.md`, `LICENSE`, `pyproject.toml`, and
`requirements-lock.txt`. `MANIFEST.json` at the zip root lists every
other entry with its SHA-256 and size.

## Install

Requires Python 3.11+ (3.12.3 used for the freeze; see
`ENVIRONMENT.md`). From the unzipped directory:

```bash
python3 -m venv ../venv
../venv/bin/python -m pip install -r requirements-lock.txt
../venv/bin/python -m pip install -e ".[dev]"
```

## Run

```bash
../venv/bin/python -m pytest -q
../venv/bin/streamlit run app.py
../venv/bin/python -m perturbationsplit generate \
  --preset background_dominant --seed 20261129 \
  --out runs/demo-background \
  --model-input-zip runs/demo-background/model_input.zip
../venv/bin/python -m perturbationsplit evaluate \
  --run runs/demo-background \
  --predictions runs/demo-background/predictions/predictions.csv \
  --out runs/demo-background/reports/report.json \
  --model-label my-model
../venv/bin/python -m perturbationsplit verify
```

## Verify this release

```bash
../venv/bin/python scripts/verify_release.py release/PERTURBATIONSPLIT_RC1.zip
```

(adjust the zip path to wherever you kept it). It checks zip/manifest
hashes, installs into a fresh venv, runs the full test suite, runs a
CLI generate/evaluate smoke with exact-oracle predictions, launches
the Streamlit UI headless, and checks documentation links and
screenshots. Add `--full-gate` to also re-run the 1000-case gate.

## Headline verification numbers (frozen artifacts in `artifacts/`)

- Test suite: 458 tests collected at the build commit
  (full suite passes; see `CHANGELOG.md`).
- 1000-case calibration gate: PASS
  (1000 cases = 840 core +
  160 edge; runtime 188.6 s).
  Exact-oracle max delta RMSE 5.896e-17 (threshold
  1e-10); near-oracle min signal F1 0.9877 (≥ 0.95),
  max background FPR 0.002174 (≤ 0.05), min OOD
  Pearson r 0.9978 (≥ 0.90); baseline-only min raw R²
  on `background_dominant` 0.9748;
  background-leaky min FPR 1.
- Reproducibility: R1 PASS, R2 PASS, R3 PASS, R4 PASS, R5 PASS, R6 PASS (cross-process, hash-seed and
  thread-count independence; max abs diff 0.0).
- Benchmark: budgets met;
  full 6-preset × 7-baseline grid median
  0.3013 s.

## Known limitations

`docs/LIMITATIONS.md` is authoritative. In short: synthetic-only
validity; interaction OOD is unidentifiable by construction and is
reported as `INTERACTION_UNIDENTIFIABLE`, not scored as failure;
sub-threshold systematic leakage raises no flag (BLR/RMSE expose it);
oracle isolation is file-level, not information-theoretic; the 1000
gate cases rest on 20 distinct run seeds; Windows is NOT_TESTED;
performance numbers are single-machine.
