# PerturbationSplit

PerturbationSplit is a synthetic perturbation-signal audit bench for
single-cell perturbation prediction research. It generates synthetic
expression matrices with known ground truth — background factors, sparse
perturbation effects, context interactions, and noise — and audits imported
model predictions separately for perturbation-signal recovery, background
leakage, effect direction, and held-out combination (OOD) generalization.
The point is to separate background-expression fit from true
perturbation-effect recovery, so a model cannot hide "never learned the
perturbation" behind "predicted the unchanged background well".

**Synthetic data only.** Results say nothing about real biology, real
CRISPR experiments, or clinical validity. This is not a medical device.
A "pass" means only that a set of predictions met the stated thresholds on
the stated synthetic scenarios.

The frozen product contract is `PROJECT_BOOK.md` spec 1.0.0 in the
establishment archive. Implementation decisions that fill gaps in that
contract are recorded as ADRs; the behavior described here is the behavior
at the current HEAD. Method details are in
[docs/METHODS.md](docs/METHODS.md), honest limits in
[docs/LIMITATIONS.md](docs/LIMITATIONS.md), and related work in
[docs/PRIOR_ART.md](docs/PRIOR_ART.md).

## Who it is for

- Single-cell perturbation prediction researchers who need to know whether
  a model's accuracy comes from perturbation effects or from unchanged
  background expression.
- CRISPR computational biologists comparing models, data splits, or model
  versions.
- Bioinformatics method developers working on perturbation representations
  or combination generalization.

PerturbationSplit does not train, fine-tune, or replace predictors such as
GEARS, CPA, or PerturbedVAE. It generates known-truth synthetic tasks and
audits the condition-mean predictions a model exports.

## Quickstart

Python 3.12 was used to build and verify this release; exact dependency
versions are locked in `requirements-lock.txt` (see `ENVIRONMENT.md` for the
probed build environment).

```bash
python3 -m venv ../venv
../venv/bin/python -m pip install -r requirements-lock.txt
../venv/bin/python -m pip install -e ".[dev]"
../venv/bin/python -m pytest -q
```

The test suite at this HEAD passes 458 tests.

### Local UI

```bash
../venv/bin/streamlit run app.py
```

The app runs locally (Streamlit prints its local URL on startup; use
`--server.address 127.0.0.1` to pin it to loopback), needs no GPU, LLM,
paid API, or external dataset at runtime, and makes no runtime network
requests of its own. In the UI you can select a
preset, generate a run, audit a built-in baseline, inspect the five views
(Overview, Signal split, Background leakage, OOD combinations, Failure
cases), and export artifacts.

### CLI

Generate a run and export the predictor-side blind bundle:

```bash
../venv/bin/python -m perturbationsplit generate \
  --preset background_dominant \
  --seed 20261129 \
  --out runs/demo-background \
  --model-input-zip runs/demo-background/model_input.zip
```

Audit a predictions file against that run (writes `report.json` and a
sibling `report.html`):

```bash
../venv/bin/python -m perturbationsplit evaluate \
  --run runs/demo-background \
  --predictions runs/demo-background/predictions/predictions.csv \
  --out runs/demo-background/reports/report.json \
  --model-label my-model
```

Run the 1000-case calibration gate (exit code 0 iff every criterion passes;
this takes a few minutes):

```bash
../venv/bin/python -m perturbationsplit verify
```

`--out <dir>` on `verify` chooses where `gate_1000_results.json` and
`gate_1000_summary.md` are written; the default is the repository
`artifacts/` directory.

## Audit workflow

1. **Generate a run.** Pick one of the six presets (or a custom
   configuration) and a seed. The generator writes a run directory with a
   manifest, training cells, prediction targets, and a private oracle truth
   file.
2. **Export the blind model input.** `model_input.zip` contains only the
   manifest, training cells, gene list, and prediction targets. It contains
   no oracle truth files. Isolation is file-level: the manifest carries the
   seed and full generator configuration, so the audit side can regenerate
   the truth; see [docs/LIMITATIONS.md](docs/LIMITATIONS.md).
3. **Predict externally.** In your own model environment, train or run any
   predictor on the training data and write condition-mean predictions for
   every target (including each context's `CTRL`) to `predictions.csv` in
   the long format `context_id,condition_id,gene_id,pred_mean`.
4. **Evaluate.** PerturbationSplit validates the CSV, computes each
   predicted perturbation delta against the same-context predicted `CTRL`
   mean, and compares those deltas with the hidden oracle truth.
5. **Read the report.** The JSON report (`perturbationsplit.report/v1`),
   metrics CSV, and HTML summary show signal recovery, background leakage,
   direction, and OOD results side by side — overall expression fit is never
   merged into a single score with perturbation recovery.

## Presets

All presets share the ADR-9 common parameters: 200 genes, 2 contexts, 4
single perturbations (`PERT_A`..`PERT_D`), 60 cells per
context-condition, 5 background factors, signal sparsity 0.05, effect
magnitude 1.2, noise sd 0.35, and context-effect scale 0.5. Held-out
two-way combinations of the singles are prediction targets in every preset;
training cells contain only `CTRL` and the singles.

| Preset | What it tests | Preset-defining numbers (ADR-9) |
|---|---|---|
| `sparse_signal` | Sparse, identifiable perturbation signal at moderate background. The reference case: can the predictor find the true support at all? | background_scale 1.0 |
| `background_dominant` | Background energy far above the perturbation signal. Exposes predictors that fit overall expression while missing the perturbation. | background_scale 3.0 |
| `context_confounded` | Sample background distribution correlated with the perturbation label (confounding leak `q`), while oracle truth stays defined by the same-background counterfactual. Tests whether a predictor mistakes composition shift for perturbation effect. | background_scale 1.5, confounding_strength (`q`) 0.8 |
| `additive_ood` | Singles seen in training, combinations held out, combination truth exactly additive. Tests compositional generalization. | background_scale 1.0 |
| `interaction_ood` | Held-out combinations carry a known sparse interaction term `Omega` that cannot be inferred from the singles. The audit marks these cells `INTERACTION_UNIDENTIFIABLE` instead of scoring them as ordinary OOD failures. | background_scale 1.0, interaction sparsity 0.03, Omega scale 1.0 |
| `sign_flip` | The true effect direction reverses across contexts. Tests whether a predictor wrongly applies one cross-context effect everywhere. | background_scale 1.0; Gamma makes the second context's delta exactly the negative of the first |

Note: under ADR-9, `sparse_signal` and `additive_ood` have identical
generator parameters, so at the same seed they produce numerically
identical arrays; they differ in name and intent, not in numbers. See
[docs/METHODS.md](docs/METHODS.md).

## Built-in baselines

The seven built-in baselines are audit-side calibration witnesses: each is
constructed from oracle truth by design, to prove the audit catches the
failure it names. They are not example submissions from the blind route. A
blind predictor would instead estimate control means from `X_train` and
predict from the training cells alone.

| Baseline | Construction | Failure it witnesses |
|---|---|---|
| `exact_oracle` | Oracle target means. | None — the calibration ceiling (RMSE 0, F1 1, FPR 0). |
| `near_oracle` | Oracle target means plus deterministic Gaussian noise (sd 0.05). | Small prediction error that should still pass every BOOK §8 threshold. |
| `baseline_only` | The control mean for every target; predicted delta is identically zero. | High overall expression R² with zero perturbation recovery (`BACKGROUND_DOMINATED`, `PERTURBATION_SIGNAL_MISSED`, and `OOD_FAIL` via the zero-variance rule). |
| `additive_composer` | Singles exact; combinations composed as control plus the sum of component single deltas. | Correct composition on additive OOD (r = 1); on `interaction_ood` it misses Omega by construction, which the audit reports as `INTERACTION_UNIDENTIFIABLE`, not failure. |
| `background_leaky` | Exact oracle plus a ±0.5 leak on every invariant gene of perturbed targets. | Background leakage: pooled FPR 1.0, far above the 0.05 cap (`BACKGROUND_LEAKAGE`). |
| `sign_flipped` | Control minus the true delta: support kept, direction reversed. | Direction reversal (`SIGN_FLIP`, `OOD_FAIL` with r = −1 on additive presets). |
| `context_blind` | The reference context's effect applied on top of every context's own control mean. | Cross-context direction error: exact where effects are context-independent, sign-flipped on the non-reference context of `sign_flip` (`SIGN_FLIP`). |

## Metrics

Predicted support is the set of genes with
|predicted delta| ≥ τ_pred = 0.25 standardized expression units, frozen in
the run manifest. Truth support `S` is the generator's injected signal
mask; the invariant set `I` is its complement.

| Metric | Plain meaning | Threshold / gate |
|---|---|---|
| Signal F1 | Overlap between predicted and true perturbation support (count-form `2TP/(2TP+FP+FN)`). 1 is perfect recovery. | Near-oracle calibration: ≥ 0.95. Exact oracle: 1. `PERTURBATION_SIGNAL_MISSED` at ≤ 0.05. |
| Background FPR | Fraction of invariant genes wrongly predicted as perturbed, `FP/(FP+TN)`. CTRL cells are excluded from the pooled FPR (ADR-21). | ≤ 0.05. `BACKGROUND_LEAKAGE` above 0.05. Exact oracle: 0. |
| Background Leakage Ratio (BLR) | Total predicted delta mass on invariant genes divided by predicted delta mass on true signal genes. Higher means more of the predicted effect sits on genes that should not move. | No flag threshold exists by spec; BLR is reported so sub-τ leakage stays visible (see Limitations). |
| Delta RMSE | Root-mean-square error between predicted and true perturbation deltas. CTRL cells are excluded from the pooled RMSE (ADR-21). | Exact-oracle calibration: ≤ 1e-10. |
| Sign accuracy | On true signal genes, the fraction whose predicted delta has the correct sign (a predicted delta of exactly 0 counts as wrong; no τ is applied). | No aggregate gate; the `SIGN_FLIP` flag uses supported sign accuracy < 0.5 (see below). |
| OOD Pearson r | Correlation between predicted and true deltas on held-out additive combinations, over the union of component signal supports (needs ≥ 5 genes and nonzero variance on both sides, else `UNDEFINED`). | ≥ 0.90. `OOD_FAIL` below 0.90, or on zero-variance predictions (ADR-22). |
| Raw expression R² | Overall fit of predicted perturbed means to oracle perturbed means. A background-fit comparison only — high R² is not evidence of perturbation learning. | `BACKGROUND_DOMINATED` witness: R² ≥ 0.90 together with F1 ≤ 0.05. |

Aggregate metrics are pooled (micro) over gene-cells as the primary basis,
with macro (per-cell mean) aggregates reported alongside. OOD r aggregates
as the mean of defined additive-combination correlations, with
`ood_defined_counts` reporting how many combinations were defined.
`UNDEFINED` is never serialized as 0 and never counts as a pass.

## Failure flags

| Flag | Trigger | Plain meaning |
|---|---|---|
| `BACKGROUND_DOMINATED` | Aggregate raw R² ≥ 0.90 and aggregate signal F1 ≤ 0.05. | Overall expression looks well predicted, but the perturbation signal was not recovered. |
| `PERTURBATION_SIGNAL_MISSED` | Aggregate signal F1 ≤ 0.05. | The predictor found essentially none of the true perturbation support. |
| `BACKGROUND_LEAKAGE` | Aggregate background FPR > 0.05. | Too many invariant genes are predicted to move: background is leaking into the predicted effect. |
| `SIGN_FLIP` | Some cell has ≥ 5 true-signal genes with supported predictions (\|pred delta\| ≥ τ_pred) and sign accuracy < 0.5 among those supported genes (ADR-12A). | The predictor moves the right genes in the wrong direction. An all-zero prediction has no direction and does not trigger this flag. |
| `OOD_FAIL` | Additive OOD r is defined and < 0.90; **or** an additive combination cell has union size ≥ 5, true-delta variance > 0, and predicted-delta variance exactly 0 (ADR-22). In the zero-variance case the r metric stays `UNDEFINED` and the flag evidence names the cells. | Held-out additive combinations are predicted badly — including predicting no combination effect at all. |

Cells on `interaction_ood` whose interaction is not learnable from training
information are marked `INTERACTION_UNIDENTIFIABLE` and excluded from
`OOD_FAIL`. That is a statement about identifiability, not a model failure.

## Report format

Reports use schema `perturbationsplit.report/v1`
(`schemas/perturbationsplit_report_v1.schema.json`). Each report carries
the run id, seed, model label, the SHA-256 of the predictions CSV bytes,
the frozen thresholds, a split summary, per-context/per-condition metrics,
pooled aggregate metrics, macro aggregates (`aggregate_metrics_macro`),
OOD defined counts (`ood_defined_counts`: `n_defined` of `n_total` additive
combinations), failure flags, warnings, and limitations. Every metric is a
`{value, status}` object: `value` is a finite number iff `status` is `OK`,
otherwise `null`, so `UNDEFINED` can never be read as 0. Statuses are
`OK`, `UNDEFINED`, `INTERACTION_UNIDENTIFIABLE`, and `INVALID_INPUT`.
Malformed prediction input produces an explicit `INVALID_INPUT` report
rather than silently filled zeros.

The predictions CSV contract is the long table
`context_id,condition_id,gene_id,pred_mean` covering every target and every
gene, with no duplicate rows and no NaN/Inf values. A complete row set in
any order is accepted and reordered; a UTF-8 BOM, blank lines, and
whitespace-padded numbers are tolerated (ADR-24). The header must match
exactly.

## Reproducibility and calibration

- **Seeds.** Each run is fully determined by its seed and generator
  configuration. The 1000-case gate derives its run seeds from
  `SeedSequence(20261129).spawn(1000)` (ADR-16); the manifest seed and the
  generator seed are forced equal.
- **1000-case gate (PASS, 188.6 s).** 840 core cases (20 seed slots × 6
  presets × 7 baselines) plus 160 edge cases (10 edge types × 16 slots).
  Worst cases against BOOK §8 thresholds: exact-oracle max delta RMSE
  5.9e-17 (limit 1e-10); near-oracle min signal F1 0.9877 (limit ≥ 0.95),
  max background FPR 0.002174 (limit ≤ 0.05), min OOD r 0.9978
  (limit ≥ 0.90); background-leaky min FPR 1.0 (must exceed 0.05);
  additive-composer OOD r deviation from 1 is 0.0. Full table:
  [artifacts/gate_1000_summary.md](artifacts/gate_1000_summary.md).
- **Reproducibility checks R1–R6 (all PASS).** Generator and report bytes
  are identical across processes; CSV/NPZ round-trips are byte-identical;
  results are independent of `PYTHONHASHSEED` and BLAS thread count
  (max abs diff 0.0). See
  [artifacts/repro_summary.md](artifacts/repro_summary.md).
- **Performance (single machine, medians).** Generating one preset takes
  at most 0.0094 s; evaluating one baseline at most 0.0047 s; the full
  6-preset × 7-baseline grid takes 0.3013 s. See
  [artifacts/benchmark_summary.md](artifacts/benchmark_summary.md). These
  are single-machine numbers (Linux, Python 3.12.3, 4 CPUs), not
  cross-platform guarantees; Windows is NOT_TESTED.

## Screenshots

All screenshots use seed 20261129 and were captured from the real app by
`scripts/capture_screenshots.py`; see
[docs/screenshots/README.md](docs/screenshots/README.md) for capture
details.

![Overview: baseline_only on background_dominant — raw R² 0.9842 with signal F1 0.0000 and flags BACKGROUND_DOMINATED, PERTURBATION_SIGNAL_MISSED, OOD_FAIL](docs/screenshots/01_overview_baseline_only.png)

*Shot 01 — `background_dominant` + `baseline_only`: high overall fit, zero
signal recovery, three failure flags. This is the trap the bench exists to
catch.*

![Exact oracle audit with no failure flags and clean aggregate metrics](docs/screenshots/02_exact_oracle.png)

*Shot 02 — `background_dominant` + `exact_oracle`: the calibration ceiling,
no failure flags.*

![Signal split tab: true-delta heatmap above a blank predicted-delta heatmap](docs/screenshots/03_signal_split.png)

*Shot 03 — Signal split tab for `baseline_only`: the true sparse delta
heatmap (top) against the predicted delta heatmap (bottom, blank) on the
same colour scale.*

![OOD combinations tab on interaction_ood with INTERACTION_UNIDENTIFIABLE cells and no OOD_FAIL](docs/screenshots/04_ood_interaction.png)

*Shot 04 — `interaction_ood` + `additive_composer`: combination cells are
`INTERACTION_UNIDENTIFIABLE` and no `OOD_FAIL` is raised.*

![Standalone HTML report rendered in the browser](docs/screenshots/05_html_report.png)

*Shot 05 — The standalone, self-contained HTML report for the
`baseline_only` audit.*

## Limitations and honesty

- Synthetic only: nothing here validates real biology, real CRISPR
  experiments, or any clinical claim.
- Interaction OOD is unidentifiable by construction in the default preset;
  the audit says so instead of scoring it as failure.
- Sub-τ systematic leakage (for example 0.24 on every invariant gene) can
  produce BLR 2.45 with no failure flag, because the spec defines no BLR
  flag threshold. BLR and RMSE still expose it in the metrics.
- Oracle isolation is file-level, not information-theoretic: the manifest
  in `model_input.zip` carries the seed and generator configuration, so
  truth is regenerable by anyone holding the bundle and this code.
- The 1000 gate cases rest on 20 distinct run seeds (120 runs × 7
  baselines + edges).

The full list, with the reasoning for each item, is in
[docs/LIMITATIONS.md](docs/LIMITATIONS.md).

## Prior art and differentiation

The problem — background or systematic variation inflating perturbation
prediction scores — is documented in prior work on real data, notably
Systema (Nature Biotechnology 2026) and AmbiModBench. PerturbationSplit
does not claim to be first to raise it. Among the works checked (see
[docs/PRIOR_ART.md](docs/PRIOR_ART.md)), none combines all six of:
synthetic known-support truth decomposition; file-level oracle isolation;
truth-referenced F1/FPR/BLR delta audit; an additive vs
interaction-unidentifiable OOD split; controlled adversarial witnesses; and
fixed-seed calibration. Predictors such as GEARS, CPA, and PerturbedVAE are
the objects this bench audits, not competitors to it.

## Repository layout

```text
app.py                     Streamlit entry point
src/perturbationsplit/
  core/                    generator, metrics, audit/flags, baselines, splits, types
  io/                      run store, CSV I/O, oracle store, model_input.zip export
  report/                  JSON and HTML report builders
  ui/                      Streamlit state and charts
  __main__.py              CLI: generate / evaluate / verify
schemas/                   perturbation_split/v1 and report/v1 JSON Schemas
scripts/                   1000-case gate, repro verification, benchmark, screenshots
artifacts/                 gate / repro / benchmark summaries and results
docs/                      METHODS.md, LIMITATIONS.md, PRIOR_ART.md, screenshots/
tests/                     pytest suite (458 tests at this HEAD)
fixtures/                  golden fixtures
```

## License

MIT — see [LICENSE](LICENSE). No code, weights, data, or images from GEARS,
CPA, scPerturBench, PerturbedVAE, or other prior work are included; all
preset data are generated by this project's own synthetic generator.
