# Changelog

All notable changes to PerturbationSplit are recorded here. The format
follows Keep a Changelog, and versions follow the frozen specification
(`PROJECT_BOOK.md` spec 1.0.0).

## [1.0.0] - 2026-12-20

First complete release: synthetic perturbation-signal audit bench with
generator, oracle-isolated evaluation, JSON/HTML reports, local Streamlit
UI, CLI, 1000-case calibration gate, and reproducibility/performance
verification. Test suite: 458 passed.

### Added

- **S0 — spec freeze and contracts.** Frozen `perturbation_split/v1` and
  `perturbationsplit.report/v1` JSON Schemas, core contract types, golden
  fixtures, dependency lock (NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1,
  Streamlit 1.68.0, Plotly 7.2.0, pytest 9.2.0, jsonschema 4.26.0), and
  ADR-1..20 plus ADR-12A decision record.
- **S1 — generator, oracle, metrics.** Deterministic synthetic generator
  (background factors `B`, sparse `Delta`, context interaction `Gamma`,
  combination interaction `Omega`, confounding leak `q`, noise) with six
  ADR-9 presets; independent oracle truth; metric suite (count-form F1,
  background FPR, BLR, delta RMSE, sign accuracy, raw R², OOD Pearson r)
  with `{value, status}` UNDEFINED semantics; seven audit-side baselines
  (exact/near oracle, baseline-only, additive composer, background-leaky,
  sign-flipped, context-blind); failure flags `BACKGROUND_DOMINATED`,
  `PERTURBATION_SIGNAL_MISSED`, `BACKGROUND_LEAKAGE`, `SIGN_FLIP`,
  `OOD_FAIL`, and `INTERACTION_UNIDENTIFIABLE` handling.
- **S2 — I/O and isolation.** Run-directory store, strict predictions-CSV
  reader/writer, oracle store validation, and `model_input.zip` export
  containing zero oracle truth files; blind reads never open the oracle.
- **S2 — reports.** Schema-validated JSON report plus self-contained HTML
  report and metrics CSV, with pooled primary aggregates, macro secondary
  aggregates, and OOD defined counts.
- **S3 — UI.** Local Streamlit app with five views (Overview, Signal
  split, Background leakage, OOD combinations, Failure cases), baseline
  auditing, CSV upload, and artifact export; end-to-end screenshot
  evidence under `docs/screenshots/`.
- **S3 — CLI.** `python -m perturbationsplit generate|evaluate|verify`
  subcommands per BOOK §10.
- **S4 — calibration.** 1000-case gate (840 core + 160 edge) PASS:
  exact-oracle max RMSE 5.9e-17, near-oracle min F1 0.9877 / max FPR
  0.002174 / min OOD r 0.9978, background-leaky min FPR 1.0.
- **S4 — reproducibility and performance.** R1–R6 reproducibility checks
  PASS (cross-process, hash-seed, and thread-count independence, max abs
  diff 0.0); benchmark PASS (full 6x7 grid 0.3013 s median).
- **Documentation.** README with quickstart, preset/baseline/metric/flag
  tables and screenshots; `docs/METHODS.md`, `docs/LIMITATIONS.md`, and
  `docs/PRIOR_ART.md`; refreshed UI screenshots.

### Fixed

Independent review T013 (PASS_WITH_FINDINGS, findings F1–F15) was
addressed in T014, including four ADR amendments:

- **ADR-21** — pooled FPR and RMSE exclude CTRL cells (per-cell CTRL
  values `UNDEFINED`), closing a dilution path that let 5.44% perturbed
  leakage pool below the leakage threshold.
- **ADR-22** — `OOD_FAIL` now fires on zero-variance additive-combination
  predictions (union >= 5, true variance > 0, predicted variance exactly
  0); the r metric stays `UNDEFINED` and the flag evidence names the
  cells. `baseline_only` therefore also carries `OOD_FAIL`.
- **ADR-23** — reports now carry `aggregate_metrics_macro` and
  `ood_defined_counts`, with a warning when OOD r rests on a subset of
  combinations; `split_summary` schema keys aligned to ADR-19.
- **ADR-24** — predictions CSV accepts complete row sets in any order,
  UTF-8 BOM, blank lines, and padded numbers; manifest parsing is strict
  (exact key sets) and `model_input.zip` re-serializes the manifest;
  `learnable_interaction` is persisted in the manifest.
- Overflow-safe RMSE/R²/BLR/Pearson computation (finite extreme
  predictions yield defined metrics, not `INVALID_INPUT`); generator
  fails closed outside the calibrated envelope; oracle
  `signal_mask == (true_delta != 0)` enforced; blind-run evaluation
  raises a clear "oracle truth required" error; reproducibility tests run
  real subprocesses; HTML fallback wording corrected.

### Known limitations

Documented in `docs/LIMITATIONS.md`: synthetic-only validity;
interaction OOD unidentifiable by construction; sub-tau systematic
leakage raises no flag (BLR/RMSE expose it); file-level (not
information-theoretic) oracle isolation; 20 distinct run seeds behind the
1000 gate cases; Windows NOT_TESTED; single-machine performance numbers.
