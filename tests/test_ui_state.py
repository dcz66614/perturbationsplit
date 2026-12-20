"""T009 UI workflow tests: ui.state + ui.charts without Streamlit.

Coverage (task contract): make_run determinism; baseline_only on
background_dominant reproduces the locked failure flags and a
schema-valid report; uploaded-CSV round-trip equals the direct audit;
malformed uploads fail closed as ``(None, error)``; export artifacts
keep oracle truth out of model_input.zip while the explicitly
labelled audit-side bundle contains it; UNDEFINED metrics are never
plotted as 0; oracle-using figures are labelled audit-side.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from perturbationsplit.core.types import FailureFlag, Preset
from perturbationsplit.io.csv_io import write_predictions_csv
from perturbationsplit.report.json_report import build_report_dict, validate_report_dict
from perturbationsplit.ui import charts, state

ROOT = Path(__file__).resolve().parent.parent
REPORT_SCHEMA = json.loads(
    (ROOT / "schemas" / "perturbationsplit_report_v1.schema.json").read_text(encoding="utf-8")
)
VALIDATOR = Draft202012Validator(REPORT_SCHEMA)
SEED = 20261129
EXPECTED_ARTIFACTS = {
    "predictions.csv",
    "report.json",
    "report.html",
    "model_input.zip",
    state.ORACLE_BUNDLE_FILENAME,
}
EXPECTED_MODEL_INPUT_MEMBERS = {
    "manifest.json",
    "model_input/train_cells.npz",
    "model_input/train_obs.csv",
    "model_input/genes.csv",
    "model_input/prediction_targets.csv",
}


@pytest.fixture(scope="module")
def run():
    return state.make_run("background_dominant", SEED)


@pytest.fixture(scope="module")
def baseline_audit(run):
    return state.run_baseline_audit(run, "baseline_only")


# --- make_run --------------------------------------------------------------------


def test_make_run_determinism(run) -> None:
    again = state.make_run("background_dominant", SEED)
    assert hashlib.sha256(again.X_train.tobytes()).hexdigest() == hashlib.sha256(
        run.X_train.tobytes()
    ).hexdigest()
    assert again.manifest.run_id == run.manifest.run_id
    other_seed = state.make_run("background_dominant", SEED + 1)
    assert not np.array_equal(other_seed.X_train, run.X_train)


def test_make_run_rejects_unknown_preset() -> None:
    with pytest.raises(ValueError):
        state.make_run("not_a_preset", SEED)


def test_descriptions_cover_locked_vocabularies() -> None:
    assert set(state.PRESET_DESCRIPTIONS) == {p.value for p in Preset}
    assert set(state.BASELINE_DESCRIPTIONS) == {
        "baseline_only",
        "exact_oracle",
        "near_oracle",
        "additive_composer",
        "background_leaky",
        "sign_flipped",
        "context_blind",
    }
    assert set(state.FLAG_EXPLANATIONS) == {f.value for f in FailureFlag}
    assert all(text.strip() for text in state.PRESET_DESCRIPTIONS.values())
    assert all(text.strip() for text in state.BASELINE_DESCRIPTIONS.values())
    assert all(text.strip() for text in state.FLAG_EXPLANATIONS.values())


# --- baseline audit ----------------------------------------------------------------


def test_baseline_only_background_dominant_flags_and_schema(baseline_audit) -> None:
    _pred, report = baseline_audit
    assert report["failure_flags"] == ["BACKGROUND_DOMINATED", "PERTURBATION_SIGNAL_MISSED", "OOD_FAIL"]  # ADR-22 zero-variance combos
    assert [e.message for e in VALIDATOR.iter_errors(report)] == []
    validate_report_dict(report)  # production validation agrees
    aggregate = report["aggregate_metrics"]
    assert aggregate["raw_expression_r2"]["value"] >= 0.90
    assert aggregate["signal_f1"] == {"value": 0.0, "status": "OK"}
    # UNDEFINED is encoded as null + status, never as 0 (ADR-2).
    assert aggregate["ood_additive_pearson_r"] == {"value": None, "status": "UNDEFINED"}


def test_baseline_audit_is_deterministic(run, baseline_audit) -> None:
    pred, report = baseline_audit
    pred2, report2 = state.run_baseline_audit(run, "baseline_only")
    assert np.array_equal(pred, pred2)
    assert report == report2


def test_baseline_audit_rejects_unknown_baseline(run) -> None:
    with pytest.raises(ValueError, match="unknown baseline"):
        state.run_baseline_audit(run, "not_a_baseline")


def test_every_baseline_audits_to_a_valid_report(run) -> None:
    for name in state.BASELINE_DESCRIPTIONS:
        _pred, report = state.run_baseline_audit(run, name)
        assert [e.message for e in VALIDATOR.iter_errors(report)] == [], name
        assert report["model_label"] == name


# --- uploaded predictions ------------------------------------------------------------


def test_uploaded_predictions_round_trip(run, baseline_audit, tmp_path) -> None:
    pred_direct, report_direct = baseline_audit
    csv_path = tmp_path / "predictions.csv"
    sha = write_predictions_csv(csv_path, run, pred_direct, "baseline_only")
    csv_bytes = csv_path.read_bytes()
    assert sha == hashlib.sha256(csv_bytes).hexdigest()

    pred, report = state.audit_uploaded_predictions(run, csv_bytes)
    assert pred is not None
    assert np.array_equal(pred, pred_direct)
    # Identical to building the report directly from the same bytes.
    assert report == build_report_dict(run, pred_direct, state.UPLOADED_MODEL_NAME, sha)
    assert report["input_sha256"] == sha
    assert report["aggregate_metrics"] == report_direct["aggregate_metrics"]
    assert report["failure_flags"] == report_direct["failure_flags"]


@pytest.mark.parametrize(
    "csv_bytes",
    [
        b"garbage",
        b"",
        b"context_id,condition_id,gene_id,pred_mean\nCTX_A,CTRL,G0001,not-a-number\n",
    ],
)
def test_uploaded_predictions_malformed_fails_closed(run, csv_bytes) -> None:
    pred, error = state.audit_uploaded_predictions(run, csv_bytes)
    assert pred is None
    assert isinstance(error, str) and error.strip()


def test_uploaded_predictions_truncated_fails_closed(run, baseline_audit, tmp_path) -> None:
    pred_direct, _report = baseline_audit
    csv_path = tmp_path / "predictions.csv"
    write_predictions_csv(csv_path, run, pred_direct, "baseline_only")
    lines = csv_path.read_bytes().splitlines(keepends=True)
    pred, error = state.audit_uploaded_predictions(run, b"".join(lines[:-1]))
    assert pred is None
    assert "row count" in error


# --- export artifacts ------------------------------------------------------------------


def test_export_artifacts_contents_and_isolation(run, baseline_audit, tmp_path) -> None:
    pred, report = baseline_audit
    artifacts = state.export_artifacts(run, pred, "baseline_only")
    assert set(artifacts) == EXPECTED_ARTIFACTS

    # predictions.csv is byte-identical to the locked writer's output,
    # and the report hash matches it (ADR-14).
    csv_path = tmp_path / "predictions.csv"
    sha = write_predictions_csv(csv_path, run, pred, "baseline_only")
    assert artifacts["predictions.csv"] == csv_path.read_bytes()
    exported_report = json.loads(artifacts["report.json"].decode("utf-8"))
    assert exported_report == report
    assert exported_report["input_sha256"] == sha
    assert [e.message for e in VALIDATOR.iter_errors(exported_report)] == []

    html = artifacts["report.html"]
    assert b"http://" not in html
    assert b"https://" not in html
    assert b"<script" not in html

    # The blind export: exact member set, no oracle name anywhere, and
    # no oracle bytes smuggled inside any member.
    with zipfile.ZipFile(io.BytesIO(artifacts["model_input.zip"])) as archive:
        names = archive.namelist()
        assert set(names) == EXPECTED_MODEL_INPUT_MEMBERS
        assert all("oracle" not in name.lower() for name in names)
        model_members = {name: archive.read(name) for name in names}

    with zipfile.ZipFile(io.BytesIO(artifacts[state.ORACLE_BUNDLE_FILENAME])) as archive:
        bundle_names = archive.namelist()
        assert "oracle/oracle_truth.npz" in bundle_names
        assert "predictions/predictions.csv" in bundle_names
        assert "reports/report.json" in bundle_names
        warning = archive.read("ORACLE_WARNING.txt").decode("utf-8")
        assert "AUDIT-SIDE ONLY" in warning
        oracle_bytes = archive.read("oracle/oracle_truth.npz")

    assert oracle_bytes not in artifacts["model_input.zip"]
    assert all(member != oracle_bytes for member in model_members.values())
    # No oracle array payload either: the blind zip must not contain the
    # oracle file's stored true_delta bytes.
    with zipfile.ZipFile(io.BytesIO(oracle_bytes)) as npz:
        true_delta_bytes = npz.read("true_delta.npy")
    assert true_delta_bytes not in artifacts["model_input.zip"]
    assert all(true_delta_bytes not in member for member in model_members.values())


def test_export_artifacts_is_deterministic(run, baseline_audit) -> None:
    pred, _report = baseline_audit
    first = state.export_artifacts(run, pred, "baseline_only")
    second = state.export_artifacts(run, pred, "baseline_only")
    assert first == second


# --- charts ------------------------------------------------------------------------------


def test_metric_bar_figure_never_plots_undefined_as_zero(baseline_audit) -> None:
    _pred, report = baseline_audit
    fig = charts.metric_bar_figure(report)
    (trace,) = fig.data
    bars = dict(zip(trace.x, trace.y, strict=True))
    # The UNDEFINED OOD metric (and precision) are gaps, not 0 bars.
    assert bars["OOD Pearson r"] is None
    assert bars["Precision"] is None
    # A genuine 0.0 stays a real zero bar, so the cases stay distinct.
    assert bars["Signal F1"] == 0.0
    assert bars["Raw R²"] == pytest.approx(
        report["aggregate_metrics"]["raw_expression_r2"]["value"]
    )
    annotation_texts = [a.text for a in fig.layout.annotations]
    assert "UNDEFINED" in annotation_texts


def test_metric_bar_figure_exact_oracle_has_no_gaps(run) -> None:
    _pred, report = state.run_baseline_audit(run, "exact_oracle")
    fig = charts.metric_bar_figure(report)
    (trace,) = fig.data
    assert all(value is not None for value in trace.y)
    assert dict(zip(trace.x, trace.y, strict=True))["OOD Pearson r"] == pytest.approx(1.0)


def test_per_condition_figure(run, baseline_audit) -> None:
    _pred, report = baseline_audit
    fig = charts.per_condition_figure(report)
    assert [t.name for t in fig.data] == ["Signal F1", "Background FPR"]
    for trace in fig.data:
        assert len(trace.y) == len(run.targets)
    empty = charts.per_condition_figure({"metrics_by_context_condition": []})
    assert len(empty.data) == 0


def test_delta_scatter_figure_is_labelled_audit_side(run, baseline_audit) -> None:
    pred, _report = baseline_audit
    fig = charts.delta_scatter_figure(run, pred)
    title = fig.layout.title.text.lower()
    assert "audit-side" in title
    assert "oracle" in title
    traces = {t.name: t for t in fig.data}
    assert len(traces["Held-out OOD targets"].x) > 0
    assert len(traces["Seen (EVAL) targets"].x) > 0
    assert "Perfect agreement (y = x)" in traces
    # baseline_only predicts zero delta everywhere on signal genes.
    assert all(y == 0.0 for y in traces["Seen (EVAL) targets"].y)


def test_delta_heatmaps_share_one_colour_scale(run, baseline_audit) -> None:
    pred, _report = baseline_audit
    true_fig, pred_fig = charts.delta_heatmap_figures(run, pred)
    assert true_fig.data[0].zmin == pred_fig.data[0].zmin
    assert true_fig.data[0].zmax == pred_fig.data[0].zmax
    assert true_fig.data[0].zmin == -true_fig.data[0].zmax
    assert "audit-side" in true_fig.layout.title.text.lower()


def test_leakage_histogram_figure(run) -> None:
    pred, _report = state.run_baseline_audit(run, "background_leaky")
    fig = charts.leakage_histogram_figure(run, pred)
    assert "audit-side" in fig.layout.title.text.lower()
    values = np.asarray(fig.data[0].x, dtype=float)
    assert values.size > 0
    # The leaky baseline puts invariant-gene deltas beyond tau = 0.25.
    assert np.any(np.abs(values) >= 0.25)


# --- display helpers ---------------------------------------------------------------------


def test_display_rows_show_undefined_not_zero(baseline_audit) -> None:
    _pred, report = baseline_audit
    rows = {row["Metric"]: row for row in state.aggregate_rows(report)}
    assert rows["Additive OOD Pearson r"]["Value"] == "UNDEFINED"
    assert rows["Signal F1"]["Value"] == "0.0000"
    per_condition = state.per_condition_rows(report)
    assert len(per_condition) == len(report["metrics_by_context_condition"])
    assert per_condition[0]["Context"] == "CTX_A"
    assert state.format_metric({"value": None, "status": "UNDEFINED"}) == "UNDEFINED"
    assert state.format_metric({"value": 0.0, "status": "OK"}) == "0.0000"


def test_run_summary_reports_split_validation(run) -> None:
    summary = state.run_summary(run)
    assert summary["split_ok"] is True
    assert summary["split_failed_checks"] == []
    assert summary["preset"] == "background_dominant"
    assert summary["seed"] == SEED
    assert summary["split_summary"]["n_targets"] == len(run.targets)
    assert summary["tau_pred"] == 0.25
