# P058 PerturbationSplit — RC1 freeze record (T016)

Frozen 2026-12-20 for external final review. This record, the RC1 zip,
`MANIFEST.json`, and `RELEASE_NOTES.md` are committed together in the
freeze commit on top of the build commit below; the freeze commit adds
only `release/` files, so the product tree in the zip is exactly the
build commit's tree.

## Identity

| Item | Value |
|---|---|
| Spec version | 1.0.0 (`PROJECT_BOOK.md` frozen contract) |
| Package version | 1.0.0rc1 |
| Build commit (git HEAD at build time) | `3546ae02ce7a58fbe9192f272b50233f21d43dda` |
| Build date | 2026-12-20 |
| Zip | `release/PERTURBATIONSPLIT_RC1.zip` |
| Zip SHA-256 | `9663904abee9ee257350aa807ad43893ed5501d20b0f9fdf243dc9c0ebe010c6` |
| Zip size | 1,334,663 bytes |
| Zip entries | 70 (68 tracked payload files + `MANIFEST.json` + `RELEASE_NOTES.md`) |
| MANIFEST.json SHA-256 | `2c8322a9ac0af4f18c49b0428e0e36ff01bda96ccf24dac43957e3b9e007d6f2` |
| Manifest file entries | 69 (every zip entry except `MANIFEST.json` itself, which cannot contain its own hash) |
| Test count | 458 (collected on the frozen tree; 458 passed in the fresh-venv run) |
| ADR range | ADR-1..ADR-24 (including ADR-12A; ADR-21..24 added by T014) |
| License | MIT, "PerturbationSplit contributors" (`LICENSE`, pre-existing) |

Zip payload is the tracked tree at the build commit (`git ls-files`),
excluding `release/` (build outputs cannot contain themselves). There
is no `contracts/` directory in this repo; contracts live in
`schemas/` and `src/perturbationsplit/core/types.py`.

## Reproducing the zip byte-for-byte

```bash
git checkout 3546ae02ce7a58fbe9192f272b50233f21d43dda
python scripts/build_release.py
sha256sum release/PERTURBATIONSPLIT_RC1.zip
```

Verified during the freeze: a fresh clone checked out at the build
commit rebuilt the zip with the identical SHA-256 above (the build
script also asserts two in-memory builds are byte-identical: sorted
entries, 1980-01-01 timestamps, deflate level 9). Rebuilding at any
other commit changes `head_commit` in the manifest and therefore the
zip hash, by design.

## Build and verify evidence

Build (6.1 s):

```bash
python scripts/build_release.py
```

The build refuses a dirty source tree (build outputs under
`release/` excluded from that check); the refusal was exercised
before the scripts commit and exited 1 listing the dirty paths.

Verify (851.4 s total; pip download time dominates):

```bash
python scripts/verify_release.py release/PERTURBATIONSPLIT_RC1.zip
```

| Check | Verdict | Evidence |
|---|---|---|
| V1 zip + manifest | PASS (0.0 s) | CRC ok; 70 entries, manifest lists 69 + itself; all SHA-256/sizes match; timestamps fixed 1980-01-01; sibling `release/MANIFEST.json` identical to in-zip copy |
| V2 fresh venv install | PASS (511.8 s) | Install mode: pip index; 40 lock pins checked, 0 mismatches; imports ok (perturbationsplit 1.0.0rc1, numpy 2.5.5, python 3.12.3) |
| V3 test suite | PASS (305.2 s) | pytest exit 0; 458 passed in 293.43 s in the fresh venv |
| V4 CLI smoke | PASS (15.2 s) | `generate` background_dominant ok; `model_input.zip` 5 entries, 0 oracle entries; exact-oracle predictions (shape 22×200) evaluated: status OK, failure_flags [], signal F1 1.0, delta RMSE 4.03e-17, background FPR 0.0, OOD r 1.0; report schema-valid; `verify --help` exit 0 |
| V5 Streamlit | PASS (19.2 s) | Headless on 127.0.0.1 free port; health endpoint HTTP 200 (`ok`) after ~17.3 s; process stopped |
| V6 docs | PASS (0.0 s) | 17 README internal links, 0 broken in the unzipped tree; 5 screenshots, all > 20 KB (103,475–591,044 bytes) |

The full 1000-case gate was not re-run inside `verify_release.py`
(it is available via `--full-gate`); the gate verdict below is from
the frozen artifacts, which the gate script regenerates identically
per G8 determinism.

## Gate verdict (frozen artifacts, `artifacts/gate_1000_results.json`)

**PASS** — 1000 cases (840 core = 20 seed slots × 6 presets × 7
baselines; 160 edge = 10 edge types × 16 slots), runtime 188.597 s,
0 violations on every criterion.

| Criterion | Worst case vs threshold |
|---|---|
| G1 exact oracle | max delta RMSE 5.895691955682626e-17 (≤ 1e-10) |
| G2 near oracle | min signal F1 0.9876543209876543 (≥ 0.95); max background FPR 0.002173913043478261 (≤ 0.05); min OOD r 0.9978297158466302 (≥ 0.90) |
| G3 baseline-only witness | min raw R² on background_dominant 0.9748461648157501 (≥ 0.90 with F1 ≤ 0.05) |
| G4 additive composer | max abs deviation of OOD r from 1: 0.0 (tolerance 1e-12) |
| G5 background-leaky | min background FPR 1.0 (> 0.05) |
| G6 sign-flipped | max OOD r on additive presets −1.0 (< 0.90) |
| G7 context-blind / sign_flip preset | PASS, 120 checked, 0 violations |
| G8 determinism + schema | 840 checked, 42 determinism cases byte-identical |
| G9 edge cases | 160/160 |

## Reproducibility and benchmark (frozen artifacts)

- Reproducibility (`artifacts/repro_report.json`): **PASS** —
  R1 generator determinism across processes, R2 report determinism,
  R3 CSV/IO determinism, R4 seed sensitivity, R5 PYTHONHASHSEED
  independence (max abs diff 0.0), R6 thread-count independence
  (max abs diff 0.0).
- Benchmark (`artifacts/benchmark_results.json`): **PASS**, budgets
  met — full 6×7 grid median 0.3013 s (budget 60 s); generate worst
  preset median 0.0094 s; evaluate worst baseline median 0.0047 s;
  report build+serialize 0.0713 s.

## Independent review (T013) and fixes (T014)

T013 verdict: **PASS_WITH_FINDINGS** (findings F1–F15). T014 closed
them in four commits on top of the T012 tree:

- `176b188` F1/F2 flag semantics — ADR-21 (pooled FPR/RMSE exclude
  CTRL cells, closing a dilution path) and ADR-22 (`OOD_FAIL` fires
  on zero-variance additive-combination predictions).
- `696ded1` F3 — CLI `generate`/`evaluate`/`verify` subcommands
  (BOOK §10).
- `ca3dcf0` F4–F9/F13 robustness — ADR-23 (macro aggregates,
  `ood_defined_counts`), overflow-safe metrics, fail-closed
  generator/oracle/manifest handling, `learnable_interaction`
  persistence (ADR-24).
- `d8177ed` F10/F14/F15 — gate edge expansion to 10 edge types × 16
  slots (combo-zero / constant-combo OOD edges), regenerated
  gate/repro/benchmark artifacts.

Full per-finding detail is in `CHANGELOG.md` ("Fixed").

## Known limitations

Authoritative pointer: `docs/LIMITATIONS.md`. Headlines:
synthetic-only validity (no real-biology or clinical claims);
interaction OOD unidentifiable by construction
(`INTERACTION_UNIDENTIFIABLE`, not scored as failure);
sub-threshold systematic leakage raises no flag (BLR/RMSE expose
it); oracle isolation is file-level, not information-theoretic
(the manifest carries seed + config); the 1000 gate cases rest on
20 distinct run seeds; `sparse_signal` and `additive_ood` share
ADR-9 parameters and coincide numerically at equal seeds; Windows
NOT_TESTED; performance numbers are single-machine.

## Environment

| Item | Value |
|---|---|
| OS | Ubuntu 24.04.5 LTS; Linux-7.0.0-58-generic-x86_64-with-glibc2.39 |
| Python | 3.12.3 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| pandas / Streamlit / Plotly | 3.1.2 / 1.68.0 / 7.2.0 |
| pytest / jsonschema | 9.2.0 / 4.26.0 |
| CPUs | 4 visible |

Full probe record: `ENVIRONMENT.md`.

## Repository hygiene at freeze

- Absolute-path grep (`/home/`, `/Users/`, drive-letter paths,
  establishment-directory paths) over all tracked files: no hits.
  Two files carried build-machine `~/workspace/...` paths
  (`ENVIRONMENT.md`, `requirements-lock.txt` header comment); both
  were generalized to repo-relative forms in the T016 scripts
  commit.
- Secret-pattern grep (API keys, tokens-as-credentials, passwords,
  private-key blocks, bearer credentials) over all tracked files:
  no hits. The word "token" occurs only as a benign variable name
  (argv parsing, JSON-constant rejection, CSV token set).
- `print(` in `src/perturbationsplit/`: only in `__main__.py` (CLI
  output); no library prints.
- `.gitignore` covers `__pycache__/`, `*.egg-info/`, `.pytest_cache/`,
  venvs, `tmp/`, `runs/`, `dist/`, `build/`; the RC zip, manifest,
  release notes, and this record are intentionally tracked so a
  fresh clone can verify the freeze.
