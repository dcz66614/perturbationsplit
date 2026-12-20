# P058-T012 — reproducibility verification summary

**Verdict: PASS** (exit code 0); root seed 20261129 (ADR-16), sensitivity seed 20261130.

Anchors: BOOK §8 (fixed-seed reproducibility, 100% arrays/manifest), FR-01, §11.1 (SeedSequence/PCG64, CPU-only), ADR-14/ADR-16. Exact byte/float equality is the pass bar throughout; failures are reported with numbers and route to T014, never weakened here.

## Per-check verdicts

| Check | Anchor | Verdict | Key evidence |
|---|---|---|---|
| R1 generator determinism across processes | BOOK §8 fixed-seed reproducibility (100% arrays/manifest); FR-01; ADR-16 | PASS | sparse_signal combined=20de7e64caa2…; background_dominant combined=fdd99a168b0f…; context_confounded combined=845d3c9a43b7…; additive_ood combined=5f84e752efd7…; interaction_ood combined=1b2bd492a0dd…; sign_flip combined=98effc5e3667… |
| R2 report determinism across processes | BOOK §8/§9.4 report determinism; ADR-14 input hash | PASS | report_sha256=a1edf4d88e80f8c5… bytes=23578 |
| R3 CSV/IO determinism | BOOK §9.1 run layout; ADR-14/ADR-17 file contracts | PASS | csv_sha256=56a28f1ee11074b3… files=6 byte_identical=True |
| R4 seed sensitivity | BOOK §11.1 SeedSequence/PCG64 seed handling; ADR-16 | PASS | X differs=True, input_sha256 differs=True |
| R5 PYTHONHASHSEED independence | BOOK §8 reproducibility under hash randomization (dict/set order) | PASS | max_abs_diff=0.0 |
| R6 thread-count independence | BOOK §8/§11.1 CPU reproducibility under BLAS threading | PASS | max_abs_diff=0.0 |

## Findings

- R3: model_input/train_cells.npz: byte-identical across writes; zip entries carry fixed DOS timestamps [[1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0]] (identical in both writes), CRCs and array contents match.
- R3: oracle/oracle_truth.npz: byte-identical across writes; zip entries carry fixed DOS timestamps [[1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0], [1980, 1, 1, 0, 0, 0]] (identical in both writes), CRCs and array contents match.
- R3: No YYYY-MM-DD date strings in manifest.json or CSV outputs; no wall-clock timestamp is embedded in text files.
- R6: Report JSON byte-identical for OMP/OPENBLAS threads 1 vs 4; max abs diff over numeric leaves = 0.0.

## Method notes

- R1/R2 spawn two fresh `sys.executable` subprocesses running this script's worker modes and compare against in-process generation; hashes cover X_train bytes, oracle true_delta bytes, manifest JSON, and the full ADR-17 oracle.
- R3 compares every `write_run` file by SHA-256, excluding nothing; NPZ zip entries (names, DOS timestamps, CRCs) and per-array contents are inspected so any timestamp effect is named precisely.
- R5/R6 audit both `baseline_only` and `near_oracle` on `background_dominant`; R6 quantifies any float divergence as a max-abs-diff over all numeric report leaves.

Environment: Linux-7.0.0-58-generic-x86_64-with-glibc2.39; Python 3.12.3; NumPy 2.5.5; CPUs 4.
