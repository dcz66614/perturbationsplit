"""P058-T012: fast reproducibility/performance tests.

These tests import the T012 scripts' check functions on reduced
grids (in-process variants; the full subprocess matrix belongs to
``scripts/verify_repro.py``) and assert on the committed T012
artifacts plus one live timing smoke. They deliberately do not
rerun the full benchmark: medians and budget verdicts are asserted
from ``artifacts/benchmark_results.json``.

Anchors: BOOK section 8 (fixed-seed reproducibility), FR-01,
section 11.1 (SeedSequence/PCG64), ADR-14/ADR-16, PLAN T012.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from types import ModuleType

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> ModuleType:
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p058_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_repro = _load_script("verify_repro")
benchmark = _load_script("benchmark")


def test_r1_generator_determinism_subprocess_reduced() -> None:
    """R1 reduced: fresh subprocess generations hash identically."""
    name, ok, evidence = verify_repro.check_r1(
        presets=("sparse_signal", "background_dominant"),
        use_subprocess=True,
    )
    assert isinstance(name, str) and name
    assert ok is True
    assert evidence["use_subprocess"] is True
    assert evidence["all_equal"] is True
    for preset in ("sparse_signal", "background_dominant"):
        detail = evidence["per_preset"][preset]
        assert detail["equal"] is True
        assert len(detail["combined_sha256"]) == 64
        assert detail["combined_sha256"] == detail["subprocess1_combined_sha256"]
        assert detail["combined_sha256"] == detail["subprocess2_combined_sha256"]


def test_r2_report_determinism_subprocess() -> None:
    """R2: report JSON rebuilt in fresh subprocesses hashes identically."""
    name, ok, evidence = verify_repro.check_r2(use_subprocess=True)
    assert isinstance(name, str) and name
    assert ok is True
    assert evidence["use_subprocess"] is True
    assert evidence["report_sha256"] == evidence["subprocess1_report_sha256"]
    assert evidence["report_sha256"] == evidence["subprocess2_report_sha256"]
    assert evidence["report_bytes"] > 0


def test_r4_seed_sensitivity() -> None:
    """R4: seed 20261129 vs 20261130 changes data and input hash."""
    name, ok, evidence = verify_repro.check_r4()
    assert isinstance(name, str) and name
    assert ok is True
    assert evidence["x_train_differs"] is True
    assert evidence["input_sha256_differs"] is True
    assert evidence["x_train_sha256_a"] != evidence["x_train_sha256_b"]
    assert evidence["input_sha256_a"] != evidence["input_sha256_b"]


def test_r3_io_determinism() -> None:
    """R3: CSV bytes and run-directory files are write-stable."""
    name, ok, evidence = verify_repro.check_r3()
    assert isinstance(name, str) and name
    assert ok is True
    assert evidence["csv_equal"] is True
    assert evidence["file_sets_equal"] is True
    assert evidence["npz_contents_equal"] is True
    assert evidence["findings"], "R3 must document its NPZ/timestamp findings"


def test_benchmark_reduced_timing_smoke() -> None:
    """Live smoke: one generate+evaluate finishes well inside budget.

    Single (non-median) timing with the T012 brief's combined 10 s
    test bound; authoritative medians live in the benchmark
    artifact. Observed times are ~0.01 s, so this cannot flake
    under ordinary CI load.
    """
    t0 = time.perf_counter()
    timing = benchmark.quick_smoke_timing()
    elapsed = time.perf_counter() - t0
    assert timing["combined_s"] < 10.0
    assert elapsed < 10.0
    assert timing["generate_s"] < benchmark.BUDGETS["generate_single_preset_s"]
    assert timing["evaluate_s"] < benchmark.BUDGETS["evaluate_run_single_s"]


def test_repro_artifacts_all_pass() -> None:
    """Committed repro artifact exists, parses, and is all-pass."""
    path = _REPO_ROOT / "artifacts" / "repro_report.json"
    assert path.is_file(), "run scripts/verify_repro.py to produce repro artifacts"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["overall_passed"] is True
    checks = {c["id"]: c for c in payload["checks"]}
    assert set(checks) == {"R1", "R2", "R3", "R4", "R5", "R6"}
    for check_id, check in checks.items():
        assert check["passed"] is True, f"{check_id} failed in committed artifact"
        assert check["evidence"], f"{check_id} carries no evidence"
    assert checks["R6"]["evidence"]["max_abs_diff"] == 0.0
    summary = _REPO_ROOT / "artifacts" / "repro_summary.md"
    assert summary.is_file() and summary.stat().st_size > 0
    # Live re-derivation (T014/F14): rerun R4 now and require its
    # deterministic hashes to match the committed artifact, so a
    # stale artifact cannot keep passing after a regression.
    _name, live_ok, live_evidence = verify_repro.check_r4()
    assert live_ok is True
    artifact_r4 = checks["R4"]["evidence"]
    for key in ("x_train_sha256_a", "x_train_sha256_b",
                "input_sha256_a", "input_sha256_b"):
        assert live_evidence[key] == artifact_r4[key], key


def test_benchmark_artifacts_budgets_met() -> None:
    """Committed benchmark artifact exists, parses, budgets met."""
    path = _REPO_ROOT / "artifacts" / "benchmark_results.json"
    assert path.is_file(), "run scripts/benchmark.py to produce benchmark artifacts"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["budgets_met"] is True
    assert payload["per_item_budgets_ok"] is True
    for check in payload["budget_checks"]:
        assert check["passed"] is True, f"budget {check['name']} breached"
        assert check["observed_median_s"] < check["budget_s"]
    measurements = payload["measurements"]
    assert set(measurements["generate_by_preset"]) == set(benchmark.PRESETS)
    assert set(measurements["evaluate_by_baseline"]) == set(benchmark.BASELINES)
    for timing in measurements["generate_by_preset"].values():
        assert timing["median_s"] < benchmark.BUDGETS["generate_single_preset_s"]
    for timing in measurements["evaluate_by_baseline"].values():
        assert timing["median_s"] < benchmark.BUDGETS["evaluate_run_single_s"]
    assert measurements["scale_probe"]["supported"] is True
    assert measurements["scale_probe"]["n_genes"] == 2000
    machine = payload["machine"]
    for key in ("platform", "python_version", "numpy_version", "cpu_count"):
        assert machine[key], f"machine info missing {key}"
    # Live re-derivation (T014/F14): a fresh timing smoke must still
    # meet the same budgets the artifact claims.
    live = benchmark.quick_smoke_timing()
    assert live["generate_s"] < benchmark.BUDGETS["generate_single_preset_s"]
    assert live["evaluate_s"] < benchmark.BUDGETS["evaluate_run_single_s"]
    assert live["combined_s"] < 10.0
    summary = _REPO_ROOT / "artifacts" / "benchmark_summary.md"
    assert summary.is_file() and summary.stat().st_size > 0
