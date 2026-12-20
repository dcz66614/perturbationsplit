# P058-T010 — 1000-case calibration gate summary

**Gate verdict: PASS** (exit code 0); runtime 188.597 s (budget < 600 s).

## Distribution

- Core: 20 seed slots × 6 presets × 7 baselines = 840 cases.
- Edge: 10 edge types × 16 seed slots = 160 cases.
- Total: 1000 cases. Runs are generated once per (preset, seed slot) and reused across baselines.
- Seeds: ADR-16 `SeedSequence(20261129).spawn(1000)`; run seed for slot s is `int(child[s].generate_state(1, uint64)[0])` (full list in the results JSON).
- PLAN T010 fixes the 1000-case total and root seed 20261129 but no per-preset/per-baseline distribution (PLAN §10 covers model roles), so the T010 brief's fallback grid (20 × 6 × 7 + 160) is used.

## Per-criterion verdicts

| Criterion | Anchor | Verdict | Checked | Violations | Worst case vs threshold |
|---|---|---|---:|---:|---|
| G1 | BOOK §8 Exact Oracle row (RMSE ≤ 1e-10, F1 = 1, FPR = 0) | PASS | 120 | 0 | max_delta_rmse=5.895691955682626e-17; threshold=1e-10 |
| G2 | BOOK §8 near-Oracle F1 ≥ 0.95, FPR ≤ 0.05, additive OOD r ≥ 0.90; §7.4 UNDEFINED ≠ PASS | PASS | 120 | 0 | min_signal_f1=0.9876543209876543; f1_threshold=0.95; max_background_fpr=0.002173913043478261; fpr_threshold=0.05; min_ood_r=0.9978297158466302; ood_threshold=0.9 |
| G3 | BOOK §8 baseline-only witness (R² ≥ 0.90 ∧ F1 ≤ 0.05, background-dominant scope); ADR-12 triggers | PASS | 120 | 0 | min_raw_r2_on_background_dominant=0.9748461648157501; r2_threshold=0.9 |
| G4 | BOOK §8 built-in additive baseline OOD r; §7.2/ADR-13 INTERACTION_UNIDENTIFIABLE | PASS | 120 | 0 | max_abs_deviation_from_1=0.0; tolerance=1e-12 |
| G5 | BOOK §8 background-leaky witness (FPR > 0.05 ⇒ leakage warning); ADR-12 | PASS | 120 | 0 | min_background_fpr=1.0; threshold_exclusive=0.05 |
| G6 | ADR-12A SIGN_FLIP; ADR-12 OOD_FAIL (r < 0.90); ADR-13 interaction bound | PASS | 120 | 0 | max_ood_r_on_additive_presets=-1.0; ood_threshold=0.9 |
| G7 | BOOK §7.5.6 sign_flip preset; ADR-12A | PASS | 120 | 0 | — |
| G8 | BOOK §8 fixed-seed reproducibility + 100% schema conformance; FR-01 | PASS | 840 | 0 | determinism_checked_cases=42 |
| G9 | BOOK §9.3 input rejection; ADR-2/3/4 UNDEFINED semantics; BOOK §8 zero-noise exact oracle | PASS | 160 | 0 | edge_cases=160; expected_edge_cases=160 |

## Violations (if any)

- None.

## Spec-anchoring notes

- G3 encodes BACKGROUND_DOMINATED as present exactly when the ADR-12 witness condition (pooled raw R² ≥ 0.90 ∧ signal F1 ≤ 0.05, BOOK §8) holds, and requires it on `background_dominant` (the BOOK §8 scope). Measured baseline-only R² is ≥ 0.90 on every preset (the gene-baseline variance dominates the sparse delta energy), so the flag fires on all presets, including `context_confounded`.
- G6 requires OOD_FAIL wherever the additive OOD r is defined; on `interaction_ood` ADR-13 mandates INTERACTION_UNIDENTIFIABLE instead, so OOD_FAIL must be absent there. Requiring it there would contradict the frozen ADR-13/BOOK §7.2 rule.
- G2 applies the BOOK §8 thresholds per preset × seed (stricter than ADR-5's pooled-over-1000-cases reading); the pooled view is also satisfied whenever the per-case view is.
- The empty-support and full-support edge cases cannot be built via `preset_config` overrides (the generator enforces support_size ≥ 1 and, since T014/F6, rejects `signal_sparsity=1.0`), so both replace the oracle through `evaluate_run`'s mapping interface. The full-support pooled FPR is UNDEFINED under ADR-21 (CTRL excluded, no perturbed invariant cells).
- T014 refresh: pooled FPR/RMSE exclude CTRL cells (ADR-21); `combo_zero_ood_fail` / `constant_combo_ood_fail` edges assert the ADR-22 zero-variance OOD_FAIL trigger; the shuffled-CSV edge now asserts accept-and-reorder with an identical evaluation (ADR-24).
- Determinism (G8) rebuilds one case per preset × baseline from a freshly generated run and requires byte-identical report JSON plus a bit-exact predictions.csv round-trip.
