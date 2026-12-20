# P058-T012 — performance benchmark summary

**Verdict: PASS** (exit code 0); seed 20261129, median of 3 `perf_counter` timings per workload.

Machine: Linux-7.0.0-58-generic-x86_64-with-glibc2.39; Python 3.12.3; NumPy 2.5.5; SciPy 1.18.1; CPUs 4.

Budgets: BOOK §11 fixes a CPU-only, local-first stack with no numeric latency budgets; these are the T012 brief's interactivity budgets (generate <5s, evaluate/report/HTML/IO <2s, full 6x7 grid <60s), enforced fail-closed.

## Budget verdicts

| Budget | Limit | Observed median | Headroom | Verdict | Detail |
|---|---:|---:|---:|---|---|
| generate_single_preset | < 5.0 s | 0.0094 s | 529.6x | PASS | worst preset background_dominant; each of 6 presets must be < budget |
| evaluate_run_single | < 2.0 s | 0.0047 s | 427.0x | PASS | worst baseline near_oracle on background_dominant; each of 7 baselines must be < budget |
| report_build_serialize | < 2.0 s | 0.0713 s | 28.0x | PASS | build_report_dict + serialize_report_dict (background_dominant/baseline_only) |
| html_render | < 2.0 s | 0.0005 s | 4149.3x | PASS | render_html_report on the same report dict |
| io_roundtrip_run | < 2.0 s | 0.0108 s | 184.8x | PASS | write_run + read_run round-trip |
| io_roundtrip_csv | < 2.0 s | 0.0328 s | 61.0x | PASS | write_predictions_csv + read_predictions_csv round-trip |
| validate_split | < 2.0 s | 0.0013 s | 1497.4x | PASS | validate_split on background_dominant |
| full_grid_6x7 | < 60.0 s | 0.3013 s | 199.1x | PASS | 6 generates + 42 baseline constructions + 42 evaluate_run calls |

## Generate per preset (median)

| Preset | Median | Min | Max |
|---|---:|---:|---:|
| sparse_signal | 0.0089 s | 0.0081 s | 0.0192 s |
| background_dominant | 0.0094 s | 0.0067 s | 0.0357 s |
| context_confounded | 0.0066 s | 0.0064 s | 0.0066 s |
| additive_ood | 0.0066 s | 0.0063 s | 0.0067 s |
| interaction_ood | 0.0066 s | 0.0065 s | 0.0492 s |
| sign_flip | 0.0061 s | 0.0060 s | 0.0099 s |

## evaluate_run per baseline on background_dominant (median)

| Baseline | Median | Min | Max |
|---|---:|---:|---:|
| exact_oracle | 0.0045 s | 0.0040 s | 0.0055 s |
| near_oracle | 0.0047 s | 0.0039 s | 0.0385 s |
| baseline_only | 0.0034 s | 0.0034 s | 0.0036 s |
| additive_composer | 0.0023 s | 0.0022 s | 0.0024 s |
| background_leaky | 0.0022 s | 0.0022 s | 0.0023 s |
| sign_flipped | 0.0022 s | 0.0022 s | 0.0023 s |
| context_blind | 0.0027 s | 0.0022 s | 0.0048 s |

## Other workloads (median)

| Workload | Median |
|---|---:|
| build_report_dict + serialize | 0.0713 s |
| HTML render | 0.0005 s |
| write_run + read_run | 0.0108 s |
| CSV write + read | 0.0328 s |
| validate_split | 0.0013 s |
| full 6x7 grid | 0.3013 s |

## Scale probe

- `preset_config(..., n_genes=2000)` is supported; X_train shape [600, 2000]; generate median 0.2165 s; evaluate_run (baseline_only) median 0.0101 s. Informational: no budget is defined at n_genes=2000; ADR-9 default is n_genes=200.

Notes: evaluate_run timings exclude baseline construction; the grid timing includes generation, baseline construction and evaluation. Randomised baselines use fixed seed 20261129. Full timing arrays are in `benchmark_results.json`.
