"""T011 end-to-end tests through the real stack (no mocks of product code).

Covers the full success path generate -> write -> blind read -> predict
-> CSV round-trip -> oracle audit -> schema-valid JSON/HTML reports,
the Streamlit UI via AppTest, reproducibility, and consistency with
the committed T010 1000-case gate artifact. Runtime target < 180 s.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from perturbationsplit.core import baselines
from perturbationsplit.core.types import CONTROL_CONDITION_ID
from perturbationsplit.io.csv_io import read_predictions_csv, write_predictions_csv
from perturbationsplit.io.run_store import read_run, write_run
from perturbationsplit.report.html_report import write_html_report
from perturbationsplit.report.json_report import (
    build_report_dict,
    serialize_report_dict,
    validate_report_dict,
    write_json_report,
)
from perturbationsplit.ui import state as ui_state

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"
REPO_ROOT = Path(__file__).resolve().parent.parent
SEED = 20261129
EXPECTED_FLAGS = ["BACKGROUND_DOMINATED", "PERTURBATION_SIGNAL_MISSED", "OOD_FAIL"]  # ADR-22
ALL_BASELINES = [
    "baseline_only",
    "exact_oracle",
    "near_oracle",
    "additive_composer",
    "background_leaky",
    "sign_flipped",
    "context_blind",
]


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=60)


def _blind_baseline_only_pred(blind_run) -> np.ndarray:
    """Blind-safe baseline-only prediction from model-input data only.

    Uses only what a predictor handed ``model_input/`` can see: the
    per-context mean of the CTRL training cells, predicted for every
    target in that context (matched-control delta identically zero).
    This is the blind counterpart of ``baselines.baseline_only``,
    which reads the oracle control means and therefore cannot run on
    a blind run (see the blind-safety test below).
    """
    ctx_index = {c: i for i, c in enumerate(blind_run.manifest.context_ids)}
    cond_index = {c: i for i, c in enumerate(blind_run.condition_ids)}
    ctrl = cond_index[CONTROL_CONDITION_ID]
    pred = np.zeros((len(blind_run.targets), blind_run.X_train.shape[1]), dtype=np.float64)
    for t, target in enumerate(blind_run.targets):
        mask = (blind_run.cell_context == ctx_index[target.context_id]) & (
            blind_run.cell_condition == ctrl
        )
        assert mask.any(), f"no CTRL train cells for {target.context_id}"
        pred[t] = blind_run.X_train[mask].mean(axis=0)
    return pred


# --- 1. Full pipeline ---------------------------------------------------------


def test_full_pipeline_blind_predict_then_oracle_audit(tmp_path: Path) -> None:
    run = ui_state.make_run("background_dominant", SEED)
    run_dir = write_run(tmp_path / "run", run)

    # Blind view: oracle file is never loaded.
    blind = read_run(run_dir, with_oracle=False)
    assert blind.oracle is None

    # Blind-safe baseline-only prediction (train CTRL means only).
    pred = _blind_baseline_only_pred(blind)

    # CSV round-trip is bit-exact and the digest is the file hash.
    csv_path = tmp_path / "predictions.csv"
    sha = write_predictions_csv(csv_path, blind, pred, "baseline_only")
    assert sha == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    pred_back, _label, sha_back = read_predictions_csv(csv_path, blind)
    assert sha_back == sha
    assert pred_back.tobytes() == pred.tobytes()

    # Audit side: reload with oracle and build the report.
    oracle_run = read_run(run_dir, with_oracle=True)
    assert oracle_run.oracle is not None
    report = build_report_dict(oracle_run, pred_back, "baseline_only", sha_back)
    validate_report_dict(report)  # schema-valid (raises otherwise)
    assert report["failure_flags"] == EXPECTED_FLAGS
    assert report["aggregate_metrics"]["signal_f1"] == {"value": 0.0, "status": "OK"}
    assert report["aggregate_metrics"]["raw_expression_r2"]["value"] >= 0.90

    # JSON + HTML files exist, parse, validate, and stay self-contained.
    json_path = tmp_path / "report.json"
    returned = write_json_report(json_path, oracle_run, pred_back, "baseline_only", sha_back)
    assert returned == report
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    validate_report_dict(parsed)
    assert parsed["failure_flags"] == EXPECTED_FLAGS
    assert json_path.read_bytes() == serialize_report_dict(report).encode("utf-8")

    html_path = tmp_path / "report.html"
    html = write_html_report(html_path, report, preset="background_dominant")
    assert html_path.read_text(encoding="utf-8") == html
    assert "BACKGROUND_DOMINATED" in html
    assert "PERTURBATION_SIGNAL_MISSED" in html
    # No external resources: no scripts, no remote refs, no external assets.
    lowered = html.lower()
    assert "<script" not in lowered
    assert "http://" not in lowered and "https://" not in lowered
    assert not re.search(r"(src|href)\s*=", lowered)
    assert "@import" not in lowered and "url(" not in lowered


def test_blind_run_baseline_safety(tmp_path: Path) -> None:
    """Encode the observed blind behavior of the built-in baselines.

    Observed (2026-12-20, base 7cf5c8d): every built-in baseline
    builder in ``core.baselines`` requires ``run.oracle`` to be a
    mapping of truth arrays (``_extract`` raises ``ValueError``
    otherwise) — including ``baseline_only``, whose control means
    come from the oracle's ``control_mean``/``target_mean -
    true_delta``. So on a blind run (``oracle is None``) ALL seven
    builders fail closed; none is blind-safe as shipped. The
    blind-safe way to produce baseline-only predictions is to
    estimate control means from the training cells (see
    ``_blind_baseline_only_pred``), which the full-pipeline test
    above exercises. This is fail-closed behavior, not a leak: a
    blind predictor can never silently obtain truth components.
    """
    run = ui_state.make_run("background_dominant", SEED)
    run_dir = write_run(tmp_path / "run", run)
    blind = read_run(run_dir, with_oracle=False)
    assert blind.oracle is None
    for name in ALL_BASELINES:
        with pytest.raises(ValueError, match="oracle"):
            getattr(baselines, name)(blind)

    # The same builders succeed on the audit-side (oracle) run.
    oracle_run = read_run(run_dir, with_oracle=True)
    for name in ALL_BASELINES:
        pred = getattr(baselines, name)(oracle_run)
        assert pred.shape == (len(oracle_run.targets), len(oracle_run.manifest.gene_ids))
        assert np.all(np.isfinite(pred))


# --- 2. UI end-to-end via AppTest ----------------------------------------------


def test_ui_baseline_only_flags_then_exact_oracle_clean() -> None:
    at = _app().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    at.get_by_key("preset_select").set_value("background_dominant").run()
    at.get_by_key("generate_button").click().run()
    at.get_by_key("baseline_select").set_value("baseline_only").run()
    at.get_by_key("audit_baseline_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    report = at.session_state["report"]
    assert report["failure_flags"] == EXPECTED_FLAGS
    assert report["model_label"] == "baseline_only"

    # exact_oracle on the same run: no flags, perfect F1.
    at.get_by_key("baseline_select").set_value("exact_oracle").run()
    at.get_by_key("audit_baseline_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    report = at.session_state["report"]
    assert report["failure_flags"] == []
    assert report["aggregate_metrics"]["signal_f1"] == {"value": 1.0, "status": "OK"}
    assert report["aggregate_metrics"]["delta_rmse"]["value"] <= 1e-10
    rendered = "\n".join(str(m.value) for m in at.markdown)
    rendered += "\n" + "\n".join(str(s.value) for s in at.success)
    assert "No failure flags" in rendered or "no locked failure witness" in rendered


def test_ui_interaction_ood_additive_composer_unidentifiable() -> None:
    at = _app().run()
    assert not at.exception

    at.get_by_key("preset_select").set_value("interaction_ood").run()
    at.get_by_key("generate_button").click().run()
    assert not at.exception
    assert at.session_state["run_key"] == ("interaction_ood", SEED)

    at.get_by_key("baseline_select").set_value("additive_composer").run()
    at.get_by_key("audit_baseline_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]

    report = at.session_state["report"]
    # Interaction cells are INTERACTION_UNIDENTIFIABLE and never OOD_FAIL.
    assert "OOD_FAIL" not in report["failure_flags"]
    interaction_cells = [
        c for c in report["metrics_by_context_condition"] if "+" in c["condition_id"]
    ]
    assert interaction_cells, "interaction_ood must have combination targets"
    for cell in interaction_cells:
        assert cell["status"] == "INTERACTION_UNIDENTIFIABLE"
        assert cell["metrics"]["ood_pearson_r"] == {
            "value": None,
            "status": "INTERACTION_UNIDENTIFIABLE",
        }
    # The run summary also surfaces the unidentifiable targets.
    summary = ui_state.run_summary(at.session_state["run"])
    assert summary["interaction_unidentifiable_targets"]


def test_upload_and_download_artifacts_e2e(tmp_path: Path) -> None:
    # Upload path through the state function (AppTest file_uploader is
    # exercised below as well; AppTest supports set_value with
    # (name, bytes, mime), as in test_app_smoke.py).
    run = ui_state.make_run("background_dominant", SEED)
    pred, _report = ui_state.run_baseline_audit(run, "exact_oracle")
    csv_path = tmp_path / "predictions.csv"
    write_predictions_csv(csv_path, run, pred, "exact_oracle")

    up_pred, up_report = ui_state.audit_uploaded_predictions(run, csv_path.read_bytes())
    assert up_pred is not None
    assert up_pred.tobytes() == pred.tobytes()
    assert up_report["model_label"] == ui_state.UPLOADED_MODEL_NAME
    assert up_report["failure_flags"] == []
    assert up_report["input_sha256"] == hashlib.sha256(csv_path.read_bytes()).hexdigest()

    # Same upload through the real AppTest file_uploader widget.
    at = _app().run()
    assert not at.exception
    at.get_by_key("upload_input").set_value(
        ("predictions.csv", csv_path.read_bytes(), "text/csv")
    ).run()
    at.get_by_key("audit_upload_button").click().run()
    assert not at.exception, [str(e.value) for e in at.exception]
    assert at.session_state["report"]["model_label"] == ui_state.UPLOADED_MODEL_NAME
    assert at.session_state["report"]["failure_flags"] == []

    # Download artifacts: exactly five, with the isolation contract.
    artifacts = ui_state.export_artifacts(run, pred, "exact_oracle")
    assert list(artifacts) == [
        "predictions.csv",
        "report.json",
        "report.html",
        "model_input.zip",
        ui_state.ORACLE_BUNDLE_FILENAME,
    ]
    with zipfile.ZipFile(io.BytesIO(artifacts["model_input.zip"])) as zf:
        names = zf.namelist()
        assert not any("oracle" in n.lower() for n in names), names
        assert not any(n.endswith(".npz") and "train" not in n for n in names)
    with zipfile.ZipFile(io.BytesIO(artifacts[ui_state.ORACLE_BUNDLE_FILENAME])) as zf:
        names = zf.namelist()
        assert "ORACLE_WARNING.txt" in names
        assert any(n.endswith("oracle_truth.npz") for n in names)
        warning = zf.read("ORACLE_WARNING.txt").decode("utf-8")
        assert "AUDIT-SIDE ONLY" in warning
    # UI session artifacts match the state-level export.
    assert set(at.session_state["artifacts"]) == set(artifacts)


# --- 3. Reproducibility ---------------------------------------------------------


def test_reproducibility_same_seed_identical_different_seed_differs() -> None:
    def exact_oracle_report_bytes(seed: int) -> tuple[bytes, str]:
        run = ui_state.make_run("background_dominant", seed)
        _pred, report = ui_state.run_baseline_audit(run, "exact_oracle")
        return serialize_report_dict(report).encode("utf-8"), report["input_sha256"]

    bytes_a, sha_a = exact_oracle_report_bytes(SEED)
    bytes_b, sha_b = exact_oracle_report_bytes(SEED)
    assert bytes_a == bytes_b
    assert sha_a == sha_b

    _bytes_c, sha_c = exact_oracle_report_bytes(SEED + 1)
    assert sha_c != sha_a


# --- 4. Gate-artifact consistency (committed artifact, no rerun) -----------------


def test_gate_1000_artifact_consistency() -> None:
    path = REPO_ROOT / "artifacts" / "gate_1000_results.json"
    assert path.is_file(), "committed T010 gate artifact missing"
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["gate_passed"] is True
    assert len(data["records"]) == 1000
    assert data["distribution"]["n_total_cases"] == 1000
    g1 = data["verdicts"]["G1"]
    assert g1["passed"] is True
    assert g1["worst_case"]["max_delta_rmse"] <= 1e-10
    # Cross-check the worst case against the raw records.
    exact = [r for r in data["records"] if r.get("baseline") == "exact_oracle"]
    assert exact
    worst = max(r["metrics"]["delta_rmse"]["value"] for r in exact)
    assert worst <= 1e-10
    assert worst == pytest.approx(g1["worst_case"]["max_delta_rmse"])
