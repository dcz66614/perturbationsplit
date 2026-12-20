"""T008 report serialization tests: JSON schema conformance + HTML safety.

Coverage (task contract): the report dict validates against the
locked ``schemas/perturbationsplit_report_v1.schema.json`` for all
6 presets x {baseline_only, exact_oracle, background_leaky,
sign_flipped} (24 combos); UNDEFINED serializes as
``{value: null, status: UNDEFINED}`` and never as 0; JSON bytes are
identical across repeat builds; ``input_sha256`` matches the
``io.csv_io.read_predictions_csv`` hash on the CSV path; the HTML
is self-contained (no external-resource markers), shows every
failure flag and UNDEFINED, escapes hostile model names, and is
deterministic; schema validation rejects corrupted dicts.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from perturbationsplit.core import baselines
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.types import Preset
from perturbationsplit.io.csv_io import read_predictions_csv, write_predictions_csv
from perturbationsplit.report import (
    build_report_dict,
    render_html_report,
    serialize_report_dict,
    validate_report_dict,
    write_html_report,
    write_json_report,
)

ROOT = Path(__file__).resolve().parent.parent
REPORT_SCHEMA = json.loads(
    (ROOT / "schemas" / "perturbationsplit_report_v1.schema.json").read_text(encoding="utf-8")
)
VALIDATOR = Draft202012Validator(REPORT_SCHEMA)

BASELINE_NAMES = ("baseline_only", "exact_oracle", "background_leaky", "sign_flipped")
PLACEHOLDER_SHA = "0" * 64


def _schema_errors(report: dict) -> list[str]:
    return [e.message for e in VALIDATOR.iter_errors(report)]


@pytest.fixture(scope="module")
def runs() -> dict[Preset, object]:
    return {preset: generate(preset_config(preset)) for preset in Preset}


def _pred(run: object, baseline_name: str) -> np.ndarray:
    return getattr(baselines, baseline_name)(run)


# --- JSON schema conformance over the full preset x baseline grid -----------------


@pytest.mark.parametrize("preset", list(Preset), ids=lambda p: p.value)
@pytest.mark.parametrize("baseline_name", BASELINE_NAMES)
def test_report_validates_for_all_preset_baseline_combos(runs, preset, baseline_name) -> None:
    run = runs[preset]
    report = build_report_dict(
        run, _pred(run, baseline_name), f"{preset.value}-{baseline_name}", PLACEHOLDER_SHA
    )
    assert _schema_errors(report) == []
    validate_report_dict(report)  # production validation agrees
    assert report["schema_version"] == "perturbationsplit.report/v1"
    assert report["run_id"] == run.manifest.run_id
    assert report["seed"] == run.manifest.seed
    assert report["model_label"] == f"{preset.value}-{baseline_name}"
    assert report["status"] == "OK"
    assert report["split_summary"]["n_targets"] == len(run.targets)
    assert len(report["metrics_by_context_condition"]) == len(run.targets)
    assert len(report["limitations"]) >= 1


# --- UNDEFINED encoding (ADR-2/15) --------------------------------------------------


def test_undefined_metrics_serialize_as_null_with_status(runs) -> None:
    run = runs[Preset.ADDITIVE_OOD]
    report = build_report_dict(run, baselines.baseline_only(run), "baseline-only", PLACEHOLDER_SHA)
    # Baseline-only predictions are constant per context, so the OOD
    # Pearson r has zero predicted variance: UNDEFINED (BOOK 7.4),
    # serialized as null + status, never as 0.0.
    assert report["aggregate_metrics"]["ood_additive_pearson_r"] == {
        "value": None,
        "status": "UNDEFINED",
    }
    # Empty predicted support: precision UNDEFINED (ADR-2) while the
    # count-form F1 is a genuine, defined 0.0.
    assert report["aggregate_metrics"]["signal_precision"] == {
        "value": None,
        "status": "UNDEFINED",
    }
    assert report["aggregate_metrics"]["signal_f1"] == {"value": 0.0, "status": "OK"}
    text = serialize_report_dict(report)
    assert '"status": "UNDEFINED"' in text
    def _reject_constant(token: str) -> None:
        raise AssertionError(f"non-finite JSON constant emitted: {token}")

    parsed = json.loads(text, parse_constant=_reject_constant)
    assert parsed["aggregate_metrics"]["ood_additive_pearson_r"]["value"] is None


# --- Determinism ----------------------------------------------------------------------


def test_json_bytes_identical_on_repeat_build(runs, tmp_path) -> None:
    run = runs[Preset.BACKGROUND_DOMINANT]
    pred = baselines.background_leaky(run)
    first = write_json_report(tmp_path / "a" / "report.json", run, pred, "leaky", PLACEHOLDER_SHA)
    second = write_json_report(tmp_path / "b" / "report.json", run, pred, "leaky", PLACEHOLDER_SHA)
    assert first == second
    bytes_a = (tmp_path / "a" / "report.json").read_bytes()
    bytes_b = (tmp_path / "b" / "report.json").read_bytes()
    assert bytes_a == bytes_b
    assert json.loads(bytes_a.decode("utf-8")) == first
    assert serialize_report_dict(first).encode("utf-8") == bytes_a


# --- input_sha256 via the CSV path (ADR-14) -------------------------------------------


def test_input_sha256_matches_read_predictions_csv(runs, tmp_path) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    csv_path = tmp_path / "predictions.csv"
    write_sha = write_predictions_csv(csv_path, run, baselines.exact_oracle(run), "exact")
    pred, _model_name, read_sha = read_predictions_csv(csv_path, run)
    assert read_sha == write_sha
    assert read_sha == hashlib.sha256(csv_path.read_bytes()).hexdigest()
    report = build_report_dict(run, pred, "exact", read_sha)
    assert report["input_sha256"] == read_sha


# --- Fail-closed validation --------------------------------------------------------------


def test_validate_report_dict_rejects_corrupted_dicts(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    report = build_report_dict(run, baselines.exact_oracle(run), "exact", PLACEHOLDER_SHA)

    missing = copy.deepcopy(report)
    del missing["aggregate_metrics"]
    with pytest.raises(ValueError):
        validate_report_dict(missing)

    wrong_schema = copy.deepcopy(report)
    wrong_schema["schema_version"] = "perturbationsplit.report/v2"
    with pytest.raises(ValueError):
        validate_report_dict(wrong_schema)

    nan_metric = copy.deepcopy(report)
    nan_metric["aggregate_metrics"]["signal_f1"] = {"value": float("nan"), "status": "OK"}
    with pytest.raises(ValueError):
        validate_report_dict(nan_metric)

    undefined_as_zero = copy.deepcopy(report)
    undefined_as_zero["aggregate_metrics"]["signal_f1"] = {"value": 0.0, "status": "UNDEFINED"}
    with pytest.raises(ValueError):
        validate_report_dict(undefined_as_zero)

    with pytest.raises(ValueError):
        validate_report_dict("not a dict")


def test_build_report_dict_rejects_malformed_identity_inputs(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    pred = baselines.exact_oracle(run)
    with pytest.raises(ValueError):
        build_report_dict(run, pred, "", PLACEHOLDER_SHA)
    with pytest.raises(ValueError):
        build_report_dict(run, pred, "exact", "not-a-sha")
    with pytest.raises(ValueError):
        build_report_dict(run, pred, "exact", "AB" * 32)  # uppercase hex is not ADR-14 form


def test_nonfinite_predictions_map_to_invalid_input_report(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    pred = baselines.baseline_only(run)
    pred[0, 0] = np.nan
    report = build_report_dict(run, pred, "broken", PLACEHOLDER_SHA)
    assert report["status"] == "INVALID_INPUT"
    assert len(report["warnings"]) >= 1
    assert report["metrics_by_context_condition"] == []
    assert report["aggregate_metrics"]["signal_f1"] == {"value": None, "status": "UNDEFINED"}
    assert _schema_errors(report) == []
    # No NaN/Infinity JSON constants (the word may appear inside the
    # human-readable rejection warning, which is fine).
    def _reject_constant(token: str) -> None:
        raise AssertionError(f"non-finite JSON constant emitted: {token}")

    json.loads(serialize_report_dict(report), parse_constant=_reject_constant)


# --- HTML rendering ------------------------------------------------------------------------


def test_html_is_self_contained_and_shows_flags_and_undefined(runs) -> None:
    run = runs[Preset.BACKGROUND_DOMINANT]
    report = build_report_dict(run, baselines.baseline_only(run), "baseline-only", PLACEHOLDER_SHA)
    assert report["failure_flags"], "baseline-only witness must raise flags"
    html_text = render_html_report(report, preset=Preset.BACKGROUND_DOMINANT.value)
    for marker in ("http://", "https://", "<script", "src="):
        assert marker not in html_text
    for flag in report["failure_flags"]:
        assert flag in html_text
    assert "UNDEFINED" in html_text
    # Full input hash present (not only a truncated display).
    assert PLACEHOLDER_SHA in html_text
    assert report["run_id"] in html_text
    assert str(report["seed"]) in html_text
    assert "background_dominant" in html_text
    assert "1.0.0" in html_text  # spec version display
    # Per-cell table carries context/condition IDs from the dict.
    first_cell = report["metrics_by_context_condition"][0]
    assert first_cell["context_id"] in html_text
    assert first_cell["condition_id"] in html_text
    assert "How to read this report" in html_text


def test_html_escapes_hostile_model_name(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    hostile = "<script>alert(1)</script>"
    report = build_report_dict(run, baselines.exact_oracle(run), hostile, PLACEHOLDER_SHA)
    html_text = render_html_report(report)
    assert hostile not in html_text
    assert "<script" not in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text


def test_html_deterministic_and_write_matches_render(runs, tmp_path) -> None:
    run = runs[Preset.SIGN_FLIP]
    report = build_report_dict(run, baselines.sign_flipped(run), "flipped", PLACEHOLDER_SHA)
    first = render_html_report(report, preset=Preset.SIGN_FLIP.value)
    second = render_html_report(report, preset=Preset.SIGN_FLIP.value)
    assert first == second
    out = tmp_path / "reports" / "report.html"
    written = write_html_report(out, report, preset=Preset.SIGN_FLIP.value)
    assert written == first
    assert out.read_text(encoding="utf-8") == first


def test_html_renders_invalid_input_report(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    pred = baselines.baseline_only(run)
    pred[0, 0] = np.inf
    report = build_report_dict(run, pred, "broken", PLACEHOLDER_SHA)
    html_text = render_html_report(report)
    assert "INVALID_INPUT" in html_text
    assert "UNDEFINED" in html_text
    assert "http://" not in html_text and "<script" not in html_text


# --- ADR-23 macro aggregates + OOD defined-counts (T014/F4) ---------------------------


def test_report_carries_macro_and_ood_defined_counts(runs) -> None:
    run = runs[Preset.SPARSE_SIGNAL]
    report = build_report_dict(run, baselines.exact_oracle(run), "exact", PLACEHOLDER_SHA)
    assert _schema_errors(report) == []
    macro = report["aggregate_metrics_macro"]
    assert macro["signal_f1"] == {"value": 1.0, "status": "OK"}
    assert macro["background_fpr"]["value"] == 0.0
    assert report["ood_defined_counts"] == {"n_defined": 12, "n_total": 12}
    assert not any("rests on" in w for w in report["warnings"])


def test_report_partial_ood_defined_warns(runs) -> None:
    run = runs[Preset.ADDITIVE_OOD]
    pred = np.array(run.oracle["target_mean"], copy=True)
    # Zero the deltas of one combination in both contexts: its r is
    # UNDEFINED, the other 10 combinations stay defined.
    for i, target in enumerate(run.targets):
        if target.condition_id == "PERT_A+PERT_B":
            ctx_idx = run.manifest.context_ids.index(target.context_id)
            pred[i] = run.oracle["control_mean"][ctx_idx]
    report = build_report_dict(run, pred, "partial-ood", PLACEHOLDER_SHA)
    assert _schema_errors(report) == []
    assert report["ood_defined_counts"] == {"n_defined": 10, "n_total": 12}
    assert any("OOD r rests on 10/12 defined combinations" in w for w in report["warnings"])


def test_report_interaction_ood_counts_exclude_unidentifiable(runs) -> None:
    run = runs[Preset.INTERACTION_OOD]
    report = build_report_dict(run, baselines.additive_composer(run), "composer", PLACEHOLDER_SHA)
    assert report["ood_defined_counts"] == {"n_defined": 0, "n_total": 0}
    assert not any("rests on" in w for w in report["warnings"])
