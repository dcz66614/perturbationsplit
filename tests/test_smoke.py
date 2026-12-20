"""T001 smoke tests + T014 CLI subcommand tests (BOOK section 10)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import perturbationsplit
from perturbationsplit import __main__ as cli
from perturbationsplit.core import baselines
from perturbationsplit.io.csv_io import write_predictions_csv
from perturbationsplit.io.run_store import read_run
from perturbationsplit.report.json_report import validate_report_dict


def test_package_imports_and_version() -> None:
    assert perturbationsplit.__version__ == "1.0.0rc1"


def test_subpackages_import() -> None:
    import perturbationsplit.core
    import perturbationsplit.io
    import perturbationsplit.reports
    import perturbationsplit.ui

    assert perturbationsplit.core is not None
    assert perturbationsplit.io is not None
    assert perturbationsplit.reports is not None
    assert perturbationsplit.ui is not None


def test_cli_version_and_help() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["verify", "--help"])
    assert excinfo.value.code == 0


def test_cli_generate_writes_loadable_run(tmp_path: Path) -> None:
    out = tmp_path / "demo-background"
    code = cli.main(
        ["generate", "--preset", "background_dominant", "--seed", "20261129",
         "--out", str(out)]
    )
    assert code == 0
    run = read_run(out, with_oracle=True)
    assert run.manifest.run_id == "demo-background"
    assert run.manifest.generator_config.preset.value == "background_dominant"
    assert run.oracle is not None


def _evaluate_via_cli(tmp_path: Path, pred_fn, label: str) -> tuple[int, dict]:
    run_dir = tmp_path / "run"
    assert cli.main(
        ["generate", "--preset", "background_dominant", "--seed", "20261129",
         "--out", str(run_dir)]
    ) == 0
    run = read_run(run_dir, with_oracle=True)
    csv_path = tmp_path / "predictions.csv"
    write_predictions_csv(csv_path, run, pred_fn(run), label)
    out = tmp_path / "reports" / "report.json"
    code = cli.main(
        ["evaluate", "--run", str(run_dir), "--predictions", str(csv_path),
         "--out", str(out), "--model-label", label]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    return code, report


def test_cli_evaluate_exact_oracle_no_flags(tmp_path: Path) -> None:
    code, report = _evaluate_via_cli(tmp_path, baselines.exact_oracle, "exact")
    assert code == 0
    validate_report_dict(report)  # schema-valid (BOOK 9.4)
    assert report["status"] == "OK"
    assert report["failure_flags"] == []
    assert report["aggregate_metrics"]["signal_f1"]["value"] == 1.0
    assert (tmp_path / "reports" / "report.html").is_file()


def test_cli_evaluate_baseline_only_witness_flags(tmp_path: Path) -> None:
    code, report = _evaluate_via_cli(tmp_path, baselines.baseline_only, "baseline")
    assert code == 0
    assert report["status"] == "OK"
    # BOOK 8 baseline-only witness flags (plus ADR-22 OOD_FAIL for
    # the constant zero combo deltas).
    assert "BACKGROUND_DOMINATED" in report["failure_flags"]
    assert "PERTURBATION_SIGNAL_MISSED" in report["failure_flags"]
    assert report["aggregate_metrics"]["signal_f1"]["value"] == 0.0


def test_cli_verify_invokes_gate_runner(tmp_path: Path) -> None:
    calls: list = []

    def stub_runner(seed_slots):
        calls.append(seed_slots)
        return {
            "gate_passed": True,
            "runtime_s": 0.1,
            "distribution": {"n_total_cases": 1000},
            "seed_derivation": {},
            "verdicts": {
                "G1": {"passed": True, "n_checked": 1, "n_violations": 0,
                       "worst_case": {}}
            },
            "records": [],
        }

    code = cli.main(["verify", "--out", str(tmp_path)], _gate_runner=stub_runner)
    assert code == 0
    assert calls == [None]
    payload = json.loads((tmp_path / "gate_1000_results.json").read_text(encoding="utf-8"))
    assert payload["gate_passed"] is True


def test_cli_errors_exit_nonzero_without_traceback(tmp_path: Path, capsys) -> None:
    # Missing run directory.
    code = cli.main(
        ["evaluate", "--run", str(tmp_path / "nope"),
         "--predictions", str(tmp_path / "p.csv"), "--out", str(tmp_path / "r.json")]
    )
    assert code != 0
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err
    # Malformed predictions CSV.
    run_dir = tmp_path / "run"
    assert cli.main(
        ["generate", "--preset", "sparse_signal", "--out", str(run_dir)]
    ) == 0
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("context_id,condition_id,gene_id,pred_mean\nCTX_A,CTRL,G0001,nan\n")
    code = cli.main(
        ["evaluate", "--run", str(run_dir), "--predictions", str(bad_csv),
         "--out", str(tmp_path / "r.json")]
    )
    assert code != 0
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err


def test_cli_bad_preset_rejected_by_argparse() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "perturbationsplit", "generate",
         "--preset", "not_a_preset", "--out", "nowhere"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
