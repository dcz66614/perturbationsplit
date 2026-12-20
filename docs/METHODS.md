# Methods

This note describes how PerturbationSplit generates synthetic truth, splits
training from held-out targets, computes audit metrics, isolates the oracle,
and calibrates its thresholds. Section references are to the frozen
`PROJECT_BOOK.md` spec 1.0.0; ADR numbers refer to the S0 decision record
(including the post-T013 amendments ADR-21 to ADR-24). Where the spec left
a definition open, the ADR choice below is the implemented behavior.

## Generator decomposition

For cell `i`, gene `g`, context `c`, and condition `p`, observed expression
on the standardized continuous log-expression scale
(`synthetic_log_expression`) is

```
x[i,c,p,g] = mu[g] + B[g] . z[i,c,p] + h[c,g] + Delta[p,g]
             + Gamma[c,p,g] + eps[i,c,p,g]
```

with `z[i,c,p] ~ N(m[c] + q[c,p], Sigma[c])`. The components are:

- `mu[g]` — per-gene baseline expression.
- `B` (`background_loadings`, `G x K`) — background factor loadings. Entries
  are drawn with sd `background_scale / sqrt(K)`, so `background_scale` is
  the background energy knob. ADR-9 sets `K = 5`.
- `z` — per-cell background latent factors, with context mean `m[c]` and
  context covariance `Sigma[c]`.
- `h[c,g]` (`context_effects`) — context main effect (scale 0.5).
- `Delta[p,g]` — sparse perturbation main effect. Each single perturbation
  gets exactly `round(signal_sparsity * G)` support genes (10 genes at the
  ADR-9 defaults `G = 200`, sparsity 0.05), with disjoint supports across
  singles. Magnitudes are drawn so that every signal gene satisfies
  `|true_delta| >= tau_pred` (see fail-closed rules below).
- `Gamma[c,p,g]` — context-dependent interaction. It is zero except in
  `sign_flip`, where `Gamma[0] = 0` and `Gamma[c >= 1] = -2 * Delta`, so
  the true delta flips sign exactly across contexts. Combination Gamma is
  the sum of component Gammas.
- `Omega[a,b,g]` — combination interaction term, present only in
  `interaction_ood`: `round(interaction_sparsity * G)` genes per
  combination (6 genes at sparsity 0.03), chosen disjoint from the
  component singles' union support, with scale 1.0.
- `q[c,p]` — optional confounding offset to the latent mean. It changes the
  observed background distribution of a condition's cells but is **not**
  part of the causal perturbation effect. `preset_config` sets
  `confounding_strength = 0.8` only for `context_confounded`.
- `eps` — Gaussian observation noise (sd 0.35 at ADR-9 defaults).

The oracle stores same-background counterfactual means:

```
mu0[c,g]   = mu[g] + B[g] . m[c] + h[c,g]
mu1[c,p,g] = mu0[c,g] + Delta[p,g] + Gamma[c,p,g] (+ Omega for combinations)
true_delta[c,p,g] = mu1 - mu0 = Delta + Gamma + Omega
```

Because `q` enters only through the sampling distribution of `z`, it leaks
into observed cell means but never into `true_delta`. All test truth is
saved directly by the generator (`oracle_truth.npz`, ADR-17 keys:
`control_mean`, `target_mean`, `true_delta`, `signal_mask`,
`invariant_mask`, `background_loadings`, `context_effects`,
`interaction_delta`, `omega_mask`, `gene_ids`, `context_ids`,
`target_context`, `target_condition`); nothing is reverse-engineered from
a model under audit. The oracle enforces
`signal_mask == (true_delta != 0)` on read (T014/F7).

Generator parameters are validated fail-closed: preset-defining mechanisms
must be switched on (for example `context_confounded` requires
`confounding_strength > 0`, `sign_flip` requires at least 2 contexts), and
generation refuses configurations where disjoint supports are impossible or
where `min|true_delta[signal_mask]| < tau_pred` (T014/F6). Custom
configurations outside the calibrated envelope therefore fail with an
error instead of silently producing runs whose exact-oracle F1 cannot be 1.

## Split semantics

Each run has 2 contexts and a condition catalog of `CTRL`, 4 singles
(`PERT_A`..`PERT_D`), and the 6 two-way combinations of those singles
(combination IDs join components with `+` in catalog order). Targets are
the 22 context x condition cells.

- **TRAIN** — conditions present in training cells: `CTRL` plus the 4
  singles, in every context (600 cells at ADR-9 defaults).
- **EVAL** — seen-single evaluation targets, including each context's
  `CTRL` target row, which is required as the matched-control baseline for
  predicted deltas.
- **OOD_ADDITIVE** — held-out combinations whose truth is exactly the sum
  of the component single deltas (BOOK §7.2). These have a learnable
  answer: a predictor that learned the singles can compose them.
- **OOD_INTERACTION** — held-out combinations carrying `Omega`. With the
  default `learnable_interaction = False` (ADR-13, persisted in the
  manifest since ADR-24), no training information identifies `Omega`, so
  these cells are marked `INTERACTION_UNIDENTIFIABLE` and excluded from
  OOD failure judgement. They still contribute to pooled signal metrics,
  so missing Omega remains visible in RMSE and F1.

The additive vs interaction distinction is the core OOD design: additive
combinations test compositional generalization, while interaction
combinations test whether the audit is honest about what cannot be known.
Scoring an unidentifiable interaction as an ordinary model failure would
be a category error, and the report never does so.

## Predicted deltas and metrics

A predictions file supplies a predicted mean `mu_hat[c,p,g]` for every
target cell and gene. The predicted perturbation delta is defined against
the same-context predicted control (BOOK §7.3):

```
delta_hat[c,p,g] = mu_hat[c,p,g] - mu_hat[c,CTRL,g]
```

Let `S = {g : signal_mask[c,p,g]}` be the truth support of a cell,
`I` its complement (invariant genes), and
`S_hat = {g : |delta_hat| >= tau_pred}` with `tau_pred = 0.25` frozen in
the manifest (Thresholds is the authoritative copy; the generator-config
copy is forced equal, ADR-8). Counts TP/FP/FN/TN are computed from `S` and
`S_hat` per cell.

- **Signal F1** uses the count form `2TP / (2TP + FP + FN)` (ADR-2). If
  `S` is nonempty and TP = 0, F1 is 0 even when precision is undefined.
  Precision is `UNDEFINED` when `S_hat` is empty; recall is `UNDEFINED`
  when `S` is empty; F1 is defined whenever `2TP + FP + FN > 0` and
  `UNDEFINED` only when that denominator is 0 (ADR-2).
- **Background FPR** is `FP / (FP + TN)` over invariant genes only, and is
  `UNDEFINED` when `I` is empty. Pooled FPR excludes CTRL cells (ADR-21):
  a CTRL cell's matched-control delta is identically zero, so including
  CTRL cells would only add true negatives and dilute real leakage (a
  uniform 5.44% perturbed-cell leakage rate pooled to 4.90% before this
  fix, below the BOOK §8 leakage threshold). Per-cell CTRL FPR is
  `UNDEFINED`.
- **Background Leakage Ratio** is
  `BLR = sum_I |delta_hat| / (sum_S |delta_hat| + 1e-12)` (BOOK §7.4).
  When `S` is empty, BLR is `UNDEFINED` rather than letting the 1e-12
  guard manufacture an explosive ratio (ADR-4). The pooled BLR is the
  micro ratio over all cells.
- **Delta RMSE** is `sqrt(mean((delta_hat - true_delta)^2))`. Pooled RMSE
  excludes CTRL cells (ADR-21) and per-cell CTRL RMSE is `UNDEFINED`, for
  the same dilution reason as FPR. RMSE is computed overflow-safely, so
  finite-but-extreme predictions (for example 1e200) yield defined,
  terrible metrics instead of a spurious `INVALID_INPUT` (T014/F5).
- **Sign accuracy** is the fraction of `S` genes whose predicted delta has
  the correct sign. A predicted delta of exactly 0 counts as wrong, and no
  tau threshold is applied: a tiny correct-sign delta earns sign credit
  even though it earns no F1 credit (ADR-3). `S` empty gives `UNDEFINED`.
- **Raw expression R²** is `1 - SS_res / SS_tot` of predicted target means
  against oracle target means, pooled over all target cells (ADR-6; CTRL
  cells are included here by design, because R² measures absolute
  expression fit). Oracle variance 0 gives `UNDEFINED`. R² is a
  background-fit comparison only; it is never evidence of perturbation
  learning on its own.
- **OOD Pearson r** is computed per additive combination cell over the
  union of the component singles' signal masks within the same context
  (ADR-7). The `>= 5` gene rule counts the union size before the variance
  check; if either side has zero variance on the union, r is `UNDEFINED`
  (BOOK §7.4) and never counts as a pass. The aggregate OOD r is the mean
  of defined additive-combination correlations (macro over combinations),
  reported with `ood_defined_counts` (`n_defined` of `n_total` additive
  combinations; ADR-23), and the report warns whenever
  `n_defined < n_total`.

### Aggregation

Cell metrics are computed per context x condition cell. The primary
aggregate basis is pooled/micro: F1 and FPR pool TP/FP/FN/TN counts over
all gene-cells, RMSE pools squared error, sign accuracy pools counts
(ADR-5, as amended by ADR-21 for the FPR/RMSE pools). Macro aggregates
(unweighted per-cell means) are reported alongside as
`aggregate_metrics_macro` (ADR-23). BOOK §8 thresholds are judged on the
pooled basis; the 1000-case gate applies them per preset x seed, which is
stricter.

### Failure flags

Flags are evaluated on aggregate metrics unless stated otherwise
(ADR-12, ADR-12A, ADR-22):

- `BACKGROUND_DOMINATED`: pooled raw R² >= 0.90 and pooled signal
  F1 <= 0.05 (BOOK §8 baseline-only witness).
- `PERTURBATION_SIGNAL_MISSED`: pooled signal F1 <= 0.05.
- `BACKGROUND_LEAKAGE`: pooled background FPR > 0.05 (BOOK §8).
- `SIGN_FLIP`: some cell has at least 5 true-signal genes with supported
  predictions (`|delta_hat| >= tau_pred`) and sign accuracy < 0.5 among
  those supported genes. The support requirement (ADR-12A) keeps an
  all-zero prediction — which has no direction — from being called a sign
  flip; the sign-accuracy metric itself is unchanged.
- `OOD_FAIL`: the aggregate additive OOD r is defined and < 0.90, **or**
  an additive combination cell has union size >= `ood_min_genes` (5),
  true-delta variance > 0 on the union, and predicted-delta variance
  exactly 0 (ADR-22). In the zero-variance case Pearson r stays
  `UNDEFINED`, the flag evidence names the zero-variance cells, and the
  report carries a warning explaining the failure mode. `OOD_FAIL` never
  fires on `INTERACTION_UNIDENTIFIABLE` cells, nor when true variance is
  also 0 or the union is below 5 genes (genuinely undefined).

Every metric is serialized as a `{value, status}` object with `value` a
finite number iff `status` is `OK`, otherwise `null` (ADR-15). Statuses
are `OK`, `UNDEFINED`, `INTERACTION_UNIDENTIFIABLE`, and `INVALID_INPUT`
(ADR-20). `UNDEFINED` is never written as 0.

## Oracle isolation design

A run directory separates predictor-facing files from audit-side truth:

```
runs/<run_id>/
  manifest.json
  model_input/   train_cells.npz, train_obs.csv, genes.csv, prediction_targets.csv
  oracle/        oracle_truth.npz
  predictions/   predictions.csv
  reports/       report.json (+ report.html, metrics.csv)
```

`model_input.zip` packages only `model_input/` plus a manifest
re-serialized from the parsed `Manifest` object (ADR-24), so smuggled
extra keys cannot ride into the bundle. It contains zero oracle truth
files (BOOK §8, FR-03). Reading a run with `with_oracle=False` never opens
the oracle file, and evaluating a blind run fails with a clear
"oracle truth required" error instead of crashing (T014/F8).

Isolation is **file-level, not information-theoretic**, and this is stated
plainly: BOOK §9.2 requires the manifest to carry the seed and the full
generator configuration, and those fields are in the zip. Anyone holding
the bundle and this code can regenerate the oracle truth exactly. The
contract the bundle satisfies is that no truth arrays, signal masks, or
hidden deltas are *shipped* to the predictor; it does not and cannot make
the truth unrecoverable from a deterministic generator whose parameters
are part of the frozen manifest format. Audits that need stronger
separation must treat the manifest seed as audit-side information
operationally (for example, generating runs whose seeds are not shared
with the prediction team until after predictions are frozen).

The seven built-in baselines are audit-side witnesses constructed from
oracle truth (for example, `baseline_only` *is* "predict the control
mean"). They exist to calibrate the audit, not to simulate blind
submissions. The blind route available to a real predictor is to estimate
control means from `X_train` and predict from training cells alone;
`additive_composer` shows the composition such a predictor could perform
from single-condition information.

## Calibration design

Thresholds are anchored to BOOK §8 and frozen in `Thresholds`:
`tau_pred = 0.25`, exact-oracle RMSE <= 1e-10 with F1 = 1 and FPR = 0,
near-oracle F1 >= 0.95, background FPR <= 0.05, additive OOD r >= 0.90,
and the baseline-only witness R² >= 0.90 with F1 <= 0.05. No threshold is
tuned after seeing test results; `tau_pred` is frozen into each run
manifest (BOOK §7.4).

The 1000-case calibration gate (`scripts/run_1000_gate.py`, also
`python -m perturbationsplit verify`) distributes cases as:

- **840 core cases**: 20 seed slots x 6 presets x 7 baselines. Runs are
  generated once per (preset, seed slot) and reused across baselines.
- **160 edge cases**: 10 edge types x 16 seed slots, covering input
  rejection, `UNDEFINED` semantics, zero-variance OOD behaviour,
  shuffled-CSV acceptance, and related boundaries.

Run seeds come from `SeedSequence(20261129).spawn(1000)` (ADR-16); the
full seed list is in the gate results JSON. Nine criteria (G1–G9) check
the BOOK §8 rows, witness behaviour, split/schema conformance, and edge
expectations. Measured worst cases at this HEAD: exact-oracle max delta
RMSE 5.9e-17 (limit 1e-10); near-oracle min F1 0.9877, max FPR 0.002174,
min OOD r 0.9978; background-leaky min FPR 1.0; additive-composer OOD r
deviation from 1 is 0.0. See
[../artifacts/gate_1000_summary.md](../artifacts/gate_1000_summary.md).

Disclosure (T013 finding F12): the 1000 cases rest on **20 distinct run
seeds** (120 generated runs, each audited under 7 baselines, plus edges).
The criteria are per-case deterministic properties with wide margins, but
"1000 cases" should not be read as 1000 independent seeds.

## Reproducibility

- Randomness flows from NumPy `SeedSequence`/`PCG64` streams spawned per
  component, so a (config, seed) pair fully determines every array.
- R1/R2 verify generator and report determinism across real subprocesses;
  R3 verifies byte-identical CSV/NPZ round-trips (NPZ zip entries carry
  fixed 1980 DOS timestamps and matching CRCs; no wall-clock strings are
  embedded in text outputs); R4 verifies seed sensitivity; R5 verifies
  `PYTHONHASHSEED` independence (0 vs 12345, max abs diff 0.0); R6
  verifies BLAS thread-count independence (OMP/OpenBLAS 1 vs 4 threads,
  report JSON byte-identical, max abs diff 0.0). All six pass; see
  [../artifacts/repro_summary.md](../artifacts/repro_summary.md).
- Performance medians on the verification machine (Linux, Python 3.12.3,
  NumPy 2.5.5, 4 CPUs): worst-preset generate 0.0094 s, worst-baseline
  evaluate 0.0047 s, full 6x7 grid 0.3013 s. See
  [../artifacts/benchmark_summary.md](../artifacts/benchmark_summary.md).
  These are single-machine numbers.

## Disclosure: `sparse_signal` and `additive_ood` are numerically identical

Under the ADR-9 preset table, `sparse_signal` and `additive_ood` differ
only in the preset enum: both use background_scale 1.0 and every other
parameter is shared. Split semantics are uniform across presets (ADR-10),
so at the same seed the two presets generate numerically identical arrays,
targets, and oracle truth. Nothing functional is lost — the additive OOD
structure (singles in training, combinations held out) is present in every
preset — but documentation and UI copy should not imply a numerical
difference between these two presets. The distinction is one of intent:
`sparse_signal` names the reference recovery case, `additive_ood` names
the compositional-generalization reading of the same numbers.
