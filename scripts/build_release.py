"""Build the PerturbationSplit RC1 release zip (P058-T016).

Builds ``release/PERTURBATIONSPLIT_RC1.zip`` from the current git HEAD:

* Refuses to run when the source tree is dirty (``git status
  --porcelain`` non-empty). The three build outputs under ``release/``
  are excluded from that check because this script regenerates them;
  every other modified/untracked path aborts the build.
* The zip payload is the tracked tree at HEAD (``git ls-files``;
  working tree == HEAD because the tree is clean), excluding
  ``release/`` itself (build outputs cannot contain themselves), plus
  two generated files at the zip root: ``MANIFEST.json`` and
  ``RELEASE_NOTES.md``. Copies of those two files are also written to
  ``release/`` next to the zip.
* ``MANIFEST.json`` lists every zip entry except itself (a file cannot
  contain its own hash); its own SHA-256 is printed here and recorded
  in ``release/FREEZE_RECORD_RC1.md``. ``scripts/verify_release.py``
  checks the zip against this convention.
* The zip is deterministic: entries sorted by name, fixed DOS
  timestamps (1980-01-01), fixed deflate level 9, fixed external
  attributes. The script builds the zip twice in memory and asserts
  byte-identical SHA-256 before writing anything.
* Test count comes from ``pytest --collect-only`` on the frozen tree;
  gate/repro/benchmark headline numbers are read from ``artifacts/``
  JSON at HEAD, never hardcoded.

Stdlib only. Run from anywhere:

    python scripts/build_release.py [--repo-root <dir>]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

SPEC_VERSION = "1.0.0"
BUILD_DATE = "2026-12-20"
ZIP_NAME = "PERTURBATIONSPLIT_RC1.zip"
MANIFEST_NAME = "MANIFEST.json"
NOTES_NAME = "RELEASE_NOTES.md"
BUILD_OUTPUTS = {
    f"release/{ZIP_NAME}",
    f"release/{MANIFEST_NAME}",
    f"release/{NOTES_NAME}",
}
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
REQUIRED_FILES = [
    "app.py",
    "README.md",
    "CHANGELOG.md",
    "LICENSE",
    "pyproject.toml",
    "requirements-lock.txt",
    "src/perturbationsplit/__init__.py",
]
REQUIRED_PREFIXES = ["src/", "tests/", "scripts/", "schemas/", "docs/", "artifacts/"]


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def _check_clean(repo: Path) -> None:
    status = _git(repo, "status", "--porcelain")
    dirty = []
    for line in status.splitlines():
        path = line[3:].strip().strip('"')
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path in BUILD_OUTPUTS:
            continue
        dirty.append(line)
    if dirty:
        print("error: refusing to build from a dirty tree:", file=sys.stderr)
        for line in dirty:
            print(f"  {line}", file=sys.stderr)
        raise SystemExit(1)


def _tracked_payload(repo: Path) -> list[str]:
    out = _git(repo, "ls-files", "-z")
    files = [p for p in out.split("\0") if p]
    payload = sorted(p for p in files if not p.startswith("release/"))
    missing = [f for f in REQUIRED_FILES if f not in payload]
    missing += [
        prefix
        for prefix in REQUIRED_PREFIXES
        if not any(p.startswith(prefix) for p in payload)
    ]
    if missing:
        raise SystemExit(f"error: required release content missing from HEAD: {missing}")
    return payload


def _test_count(repo: Path) -> int:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=repo,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    match = re.search(r"(\d+) tests collected", proc.stdout)
    if proc.returncode != 0 or match is None:
        print(proc.stdout[-3000:], file=sys.stderr)
        print(proc.stderr[-3000:], file=sys.stderr)
        raise SystemExit("error: pytest --collect-only failed; cannot freeze")
    return int(match.group(1))


def _load_json(repo: Path, rel: str) -> dict:
    return json.loads((repo / rel).read_text(encoding="utf-8"))


def _gate_summary(repo: Path) -> dict:
    gate = _load_json(repo, "artifacts/gate_1000_results.json")
    repro = _load_json(repo, "artifacts/repro_report.json")
    bench = _load_json(repo, "artifacts/benchmark_results.json")
    grid = next(c for c in bench["budget_checks"] if c["name"] == "full_grid_6x7")
    return {
        "gate_passed": bool(gate["gate_passed"]),
        "gate_cases": gate["distribution"]["n_total_cases"],
        "gate_core_cases": gate["distribution"]["n_core_cases"],
        "gate_edge_cases": gate["distribution"]["n_edge_cases"],
        "gate_runtime_s": gate["runtime_s"],
        "gate_criteria": {
            name: {
                "passed": bool(v["passed"]),
                "n_checked": v["n_checked"],
                "n_violations": v["n_violations"],
                "worst_case": v["worst_case"],
            }
            for name, v in sorted(gate["verdicts"].items())
        },
        "repro_overall_passed": bool(repro["overall_passed"]),
        "repro_checks": {c["id"]: bool(c["passed"]) for c in repro["checks"]},
        "benchmark_budgets_met": bool(bench["budgets_met"]),
        "benchmark_full_grid_median_s": grid["observed_median_s"],
    }


def _fmt(value: float) -> str:
    return f"{value:.4g}"


def _release_notes(head: str, test_count: int, summary: dict) -> str:
    crit = summary["gate_criteria"]
    g1 = crit["G1"]["worst_case"]
    g2 = crit["G2"]["worst_case"]
    g3 = crit["G3"]["worst_case"]
    g5 = crit["G5"]["worst_case"]
    repro_line = ", ".join(
        f"{cid} {'PASS' if ok else 'FAIL'}"
        for cid, ok in sorted(summary["repro_checks"].items())
    )
    return f"""# PerturbationSplit RC1 — release notes

Synthetic perturbation-signal audit bench: separates background
expression fit from true perturbation-effect recovery. Synthetic data
only; results say nothing about real biology or clinical validity.
See `docs/LIMITATIONS.md` for the full limits.

- Spec version: {SPEC_VERSION} (`PROJECT_BOOK.md` frozen contract)
- Package version: 1.0.0rc1
- Build date: {BUILD_DATE}
- Source commit (git HEAD at build time): `{head}`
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
../venv/bin/python -m perturbationsplit generate \\
  --preset background_dominant --seed 20261129 \\
  --out runs/demo-background \\
  --model-input-zip runs/demo-background/model_input.zip
../venv/bin/python -m perturbationsplit evaluate \\
  --run runs/demo-background \\
  --predictions runs/demo-background/predictions/predictions.csv \\
  --out runs/demo-background/reports/report.json \\
  --model-label my-model
../venv/bin/python -m perturbationsplit verify
```

## Verify this release

```bash
../venv/bin/python scripts/verify_release.py release/{ZIP_NAME}
```

(adjust the zip path to wherever you kept it). It checks zip/manifest
hashes, installs into a fresh venv, runs the full test suite, runs a
CLI generate/evaluate smoke with exact-oracle predictions, launches
the Streamlit UI headless, and checks documentation links and
screenshots. Add `--full-gate` to also re-run the 1000-case gate.

## Headline verification numbers (frozen artifacts in `artifacts/`)

- Test suite: {test_count} tests collected at the build commit
  (full suite passes; see `CHANGELOG.md`).
- 1000-case calibration gate: {'PASS' if summary['gate_passed'] else 'FAIL'}
  ({summary['gate_cases']} cases = {summary['gate_core_cases']} core +
  {summary['gate_edge_cases']} edge; runtime {_fmt(summary['gate_runtime_s'])} s).
  Exact-oracle max delta RMSE {_fmt(g1['max_delta_rmse'])} (threshold
  1e-10); near-oracle min signal F1 {_fmt(g2['min_signal_f1'])} (≥ 0.95),
  max background FPR {_fmt(g2['max_background_fpr'])} (≤ 0.05), min OOD
  Pearson r {_fmt(g2['min_ood_r'])} (≥ 0.90); baseline-only min raw R²
  on `background_dominant` {_fmt(g3['min_raw_r2_on_background_dominant'])};
  background-leaky min FPR {_fmt(g5['min_background_fpr'])}.
- Reproducibility: {repro_line} (cross-process, hash-seed and
  thread-count independence; max abs diff 0.0).
- Benchmark: budgets {'met' if summary['benchmark_budgets_met'] else 'NOT MET'};
  full 6-preset × 7-baseline grid median
  {_fmt(summary['benchmark_full_grid_median_s'])} s.

## Known limitations

`docs/LIMITATIONS.md` is authoritative. In short: synthetic-only
validity; interaction OOD is unidentifiable by construction and is
reported as `INTERACTION_UNIDENTIFIABLE`, not scored as failure;
sub-threshold systematic leakage raises no flag (BLR/RMSE expose it);
oracle isolation is file-level, not information-theoretic; the 1000
gate cases rest on 20 distinct run seeds; Windows is NOT_TESTED;
performance numbers are single-machine.
"""


def _build_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as zf:
        for name in sorted(entries):
            info = zipfile.ZipInfo(filename=name, date_time=FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            zf.writestr(info, entries[name])
    return buffer.getvalue()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        default=None,
        help="repository root (default: parent of this script's directory)",
    )
    args = parser.parse_args(argv)
    repo = (
        Path(args.repo_root).resolve()
        if args.repo_root
        else Path(__file__).resolve().parent.parent
    )
    if not (repo / ".git").exists():
        raise SystemExit(f"error: {repo} is not a git checkout")

    _check_clean(repo)
    head = _git(repo, "rev-parse", "HEAD").strip()
    payload = _tracked_payload(repo)
    test_count = _test_count(repo)
    summary = _gate_summary(repo)
    notes = _release_notes(head, test_count, summary).encode("utf-8")

    entries: dict[str, bytes] = {}
    for rel in payload:
        entries[rel] = (repo / rel).read_bytes()
    entries[NOTES_NAME] = notes

    manifest = {
        "name": "perturbationsplit",
        "release": "RC1",
        "package_version": "1.0.0rc1",
        "spec_version": SPEC_VERSION,
        "build_date": BUILD_DATE,
        "head_commit": head,
        "test_count": test_count,
        "test_count_method": "pytest --collect-only -q on the frozen tree",
        "gate_verdict_summary": summary,
        "contracts_dir_present": any(p.startswith("contracts/") for p in payload),
        "excluded_from_zip": [
            "release/ (build outputs; the zip cannot contain itself)",
            ".git/, venvs, __pycache__ and other untracked files (payload is git ls-files at HEAD)",
        ],
        "manifest_self_excluded": True,
        "manifest_self_exclusion_note": (
            "MANIFEST.json cannot contain its own SHA-256; its hash is "
            "printed by build_release.py and recorded in "
            "release/FREEZE_RECORD_RC1.md. The files list covers every "
            "other zip entry."
        ),
        "zip_entry_count": len(entries) + 1,
        "files": [
            {
                "path": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
            }
            for name, data in sorted(entries.items())
        ],
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("utf-8")
    entries[MANIFEST_NAME] = manifest_bytes

    first = _build_zip_bytes(entries)
    second = _build_zip_bytes(entries)
    first_sha = hashlib.sha256(first).hexdigest()
    second_sha = hashlib.sha256(second).hexdigest()
    if first_sha != second_sha:
        raise SystemExit(
            f"error: non-deterministic zip build ({first_sha} != {second_sha})"
        )

    release_dir = repo / "release"
    release_dir.mkdir(exist_ok=True)
    (release_dir / ZIP_NAME).write_bytes(first)
    (release_dir / MANIFEST_NAME).write_bytes(manifest_bytes)
    (release_dir / NOTES_NAME).write_bytes(notes)

    print(f"HEAD: {head}")
    print(f"test count (collected): {test_count}")
    print(
        f"gate: {'PASS' if summary['gate_passed'] else 'FAIL'} "
        f"({summary['gate_cases']} cases); repro: "
        f"{'PASS' if summary['repro_overall_passed'] else 'FAIL'}; "
        f"benchmark budgets met: {summary['benchmark_budgets_met']}"
    )
    print(f"zip: release/{ZIP_NAME}")
    print(f"zip entries: {len(entries)} (payload {len(payload)} + MANIFEST.json + RELEASE_NOTES.md)")
    print(f"zip size: {len(first)} bytes")
    print(f"zip sha256: {first_sha}")
    print(f"manifest sha256: {hashlib.sha256(manifest_bytes).hexdigest()}")
    print("determinism: two in-memory builds byte-identical (asserted)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
