"""P058-T010 gate tests: fast subset of the 1000-case calibration gate.

Runs the gate logic on a reduced grid (2 seed slots x 6 presets x 7
baselines = 84 core cases + 20 edge cases: 10 edge types x 2 slots) through the script's
importable functions, asserts every criterion passes on real data,
and asserts the criteria fail closed on doctored records. Thresholds
are the frozen BOOK section 8 / ADR values the gate encodes; nothing
here redefines them.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / "scripts" / "run_1000_gate.py"


def _load_gate():
    spec = importlib.util.spec_from_file_location("run_1000_gate", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_1000_gate"] = module
    spec.loader.exec_module(module)
    return module


gate = _load_gate()


@pytest.fixture(scope="module")
def subset_result():
    return gate.run_gate(seed_slots=[0, 1])


def test_subset_grid_shape():
    grid = gate.build_case_grid([0, 1])
    assert len(grid["core_cases"]) == 84
    assert len(grid["edge_cases"]) == 20
    full = gate.build_case_grid()
    assert len(full["core_cases"]) == 840
    assert len(full["edge_cases"]) == 160
    assert len(full["core_cases"]) + len(full["edge_cases"]) == 1000


def test_subset_all_criteria_pass(subset_result):
    assert subset_result["distribution"]["n_total_cases"] == 104
    for name, verdict in subset_result["verdicts"].items():
        assert verdict["passed"], f"{name} failed: {verdict['violations']}"
    assert subset_result["gate_passed"] is True


def test_subset_edge_expectations(subset_result):
    edge = [r for r in subset_result["records"] if r["kind"] == "edge"]
    assert len(edge) == 20
    assert all(r["passed"] for r in edge)
    types = {r["edge_type"] for r in edge}
    assert types == set(gate.EDGE_TYPES)


def test_subset_determinism_checked(subset_result):
    checked = [
        r for r in subset_result["records"]
        if r["kind"] == "core" and r["determinism_checked"]
    ]
    # One rebuilt case per preset x baseline (first seed slot).
    assert len(checked) == 42
    assert all(r["deterministic_ok"] is True for r in checked)


def _doctored(subset_result, baseline, mutate):
    records = copy.deepcopy(subset_result["records"])
    target = next(
        r for r in records if r["kind"] == "core" and r["baseline"] == baseline
    )
    mutate(target)
    return gate.evaluate_criteria(records, expected_edge_count=20)


def test_criteria_fail_on_doctored_exact_oracle(subset_result):
    def break_f1(record):
        record["metrics"]["signal_f1"] = {"value": 0.5, "status": "OK"}

    verdicts = _doctored(subset_result, "exact_oracle", break_f1)
    assert verdicts["G1"]["passed"] is False
    assert verdicts["G1"]["n_violations"] >= 1


def test_criteria_fail_on_doctored_baseline_only(subset_result):
    def break_f1(record):
        record["metrics"]["signal_f1"] = {"value": 0.1, "status": "OK"}

    verdicts = _doctored(subset_result, "baseline_only", break_f1)
    assert verdicts["G3"]["passed"] is False


def test_criteria_fail_on_doctored_leaky_flag(subset_result):
    def drop_flag(record):
        record["failure_flags"] = [
            f for f in record["failure_flags"] if f != "BACKGROUND_LEAKAGE"
        ]

    verdicts = _doctored(subset_result, "background_leaky", drop_flag)
    assert verdicts["G5"]["passed"] is False


def test_criteria_fail_on_doctored_near_oracle(subset_result):
    def break_ood(record):
        record["metrics"]["ood_additive_pearson_r"] = {"value": None, "status": "UNDEFINED"}

    verdicts = _doctored(subset_result, "near_oracle", break_ood)
    assert verdicts["G2"]["passed"] is False


def test_criteria_fail_on_doctored_edge(subset_result):
    records = copy.deepcopy(subset_result["records"])
    edge = next(r for r in records if r["kind"] == "edge")
    edge["passed"] = False
    verdicts = gate.evaluate_criteria(records, expected_edge_count=20)
    assert verdicts["G9"]["passed"] is False


def test_criteria_fail_closed_on_empty_records():
    verdicts = gate.evaluate_criteria([], expected_edge_count=200)
    assert all(v["passed"] is False for v in verdicts.values())
