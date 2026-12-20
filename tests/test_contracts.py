"""T002 contract tests: schemas, golden fixtures, and frozen type defaults.

Authority: PROJECT_BOOK.md sections 7-9. Schemas are validated with
jsonschema (Draft 2020-12); types defaults are checked against the
BOOK thresholds so a silent threshold drift fails here.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from perturbationsplit.core.types import (
    AGGREGATE_METRIC_NAMES,
    CELL_METRIC_NAMES,
    EXPRESSION_SCALE,
    AggregateMetrics,
    FailureFlag,
    GeneratorConfig,
    Manifest,
    MetricResult,
    MetricStatus,
    Preset,
    Report,
    SplitKind,
    Thresholds,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = json.loads((ROOT / "schemas/perturbation_split_v1.schema.json").read_text())
REPORT_SCHEMA = json.loads((ROOT / "schemas/perturbationsplit_report_v1.schema.json").read_text())
GOLDEN_MANIFEST = json.loads((ROOT / "fixtures/manifest.json").read_text())
GOLDEN_REPORT = json.loads((ROOT / "fixtures/report.json").read_text())
PREDICTIONS_CSV = ROOT / "fixtures/predictions.csv"


def _errors(schema: dict, instance: dict) -> list:
    return sorted(Draft202012Validator(schema).iter_errors(instance), key=lambda e: list(e.path))


# --- Schemas load and are valid Draft 2020-12 ------------------------------------


def test_schemas_are_valid_draft202012() -> None:
    for schema in (MANIFEST_SCHEMA, REPORT_SCHEMA):
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        Draft202012Validator.check_schema(schema)


# --- Golden fixtures validate -----------------------------------------------------


def test_golden_manifest_validates() -> None:
    assert _errors(MANIFEST_SCHEMA, GOLDEN_MANIFEST) == []


def test_golden_report_validates() -> None:
    assert _errors(REPORT_SCHEMA, GOLDEN_REPORT) == []


def test_golden_predictions_csv_contract() -> None:
    # BOOK 9.3: long format, CTRL per context, full gene coverage,
    # no duplicate keys, no NaN/Inf, no silent zero-fill.
    with PREDICTIONS_CSV.open(newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["context_id", "condition_id", "gene_id", "pred_mean"]
        rows = list(reader)

    genes = GOLDEN_MANIFEST["gene_ids"]
    contexts = GOLDEN_MANIFEST["context_ids"]
    conditions = [c["condition_id"] for c in GOLDEN_MANIFEST["condition_catalog"]]
    assert len(rows) == len(contexts) * len(conditions) * len(genes)

    keys = [(r["context_id"], r["condition_id"], r["gene_id"]) for r in rows]
    assert len(set(keys)) == len(keys), "duplicate (context, condition, gene) keys"

    covered = {(r["context_id"], r["condition_id"]) for r in rows}
    for ctx in contexts:
        assert (ctx, "CTRL") in covered
        for cond in conditions:
            cell_genes = {r["gene_id"] for r in rows
                          if r["context_id"] == ctx and r["condition_id"] == cond}
            assert cell_genes == set(genes)

    for row in rows:
        value = float(row["pred_mean"])
        assert math.isfinite(value)


def test_report_input_hash_matches_predictions_bytes() -> None:
    # S0 encoding: input_sha256 is the SHA-256 of predictions.csv bytes.
    digest = hashlib.sha256(PREDICTIONS_CSV.read_bytes()).hexdigest()
    assert GOLDEN_REPORT["input_sha256"] == digest
    assert GOLDEN_REPORT["run_id"] == GOLDEN_MANIFEST["run_id"]
    assert GOLDEN_REPORT["seed"] == GOLDEN_MANIFEST["seed"]


# --- Types defaults match BOOK thresholds -----------------------------------------


def test_types_defaults_match_book_thresholds() -> None:
    thresholds = Thresholds()
    assert thresholds.tau_pred == 0.25  # BOOK 7.4
    assert thresholds.blr_epsilon == 1e-12  # BOOK 7.4
    assert thresholds.ood_min_genes == 5  # BOOK 7.4
    assert thresholds.exact_oracle_rmse_max == 1e-10  # BOOK 8
    assert thresholds.exact_oracle_f1 == 1.0  # BOOK 8
    assert thresholds.exact_oracle_fpr == 0.0  # BOOK 8
    assert thresholds.near_oracle_f1_min == 0.95  # BOOK 8
    assert thresholds.background_fpr_max == 0.05  # BOOK 8
    assert thresholds.ood_pearson_r_min == 0.90  # BOOK 8
    assert thresholds.baseline_only_r2_min == 0.90  # BOOK 8
    assert thresholds.baseline_only_f1_max == 0.05  # BOOK 8

    config = GeneratorConfig()
    assert config.tau_pred == 0.25  # BOOK 7.4
    assert config.expression_scale == "synthetic_log_expression"  # BOOK 7.1
    assert config.expression_scale == EXPRESSION_SCALE
    assert config.seed == 20261129  # BOOK 10.1 / Plan T003

    # BOOK 7.5 fixed scenarios, in BOOK order.
    assert [p.value for p in Preset] == [
        "sparse_signal",
        "background_dominant",
        "context_confounded",
        "additive_ood",
        "interaction_ood",
        "sign_flip",
    ]
    assert {f.value for f in FailureFlag} == {
        "BACKGROUND_DOMINATED",
        "PERTURBATION_SIGNAL_MISSED",
        "BACKGROUND_LEAKAGE",
        "SIGN_FLIP",
        "OOD_FAIL",
    }
    # BOOK 7.4 UNDEFINED, 7.2 INTERACTION_UNIDENTIFIABLE, 9.3 INVALID_INPUT.
    assert {s.value for s in MetricStatus} == {
        "OK",
        "UNDEFINED",
        "INTERACTION_UNIDENTIFIABLE",
        "INVALID_INPUT",
    }


def test_schema_enums_match_types() -> None:
    preset_enum = MANIFEST_SCHEMA["$defs"]["generator_config"]["properties"]["preset"]["enum"]
    assert preset_enum == [p.value for p in Preset]

    split_enum = MANIFEST_SCHEMA["$defs"]["target"]["properties"]["split"]["enum"]
    assert split_enum == [s.value for s in SplitKind]

    flag_enum = REPORT_SCHEMA["properties"]["failure_flags"]["items"]["enum"]
    assert set(flag_enum) == {f.value for f in FailureFlag}

    status_enum = REPORT_SCHEMA["$defs"]["status"]["enum"]
    assert set(status_enum) == {s.value for s in MetricStatus}

    for schema in (MANIFEST_SCHEMA, REPORT_SCHEMA):
        required_thresholds = set(schema["$defs"]["thresholds"]["required"])
        assert required_thresholds == set(Thresholds().to_dict())

    aggregate_required = set(REPORT_SCHEMA["$defs"]["aggregate_metrics"]["required"])
    assert aggregate_required == set(AGGREGATE_METRIC_NAMES)
    cell_required = set(REPORT_SCHEMA["$defs"]["cell_metrics"]["required"])
    assert cell_required == set(CELL_METRIC_NAMES)


def test_types_round_trip_through_schemas() -> None:
    manifest = Manifest.from_dict(copy.deepcopy(GOLDEN_MANIFEST))
    assert manifest.to_dict() == GOLDEN_MANIFEST
    assert _errors(MANIFEST_SCHEMA, manifest.to_dict()) == []

    report = Report.from_dict(copy.deepcopy(GOLDEN_REPORT))
    assert report.to_dict() == GOLDEN_REPORT
    assert _errors(REPORT_SCHEMA, report.to_dict()) == []


def test_undefined_never_serializes_as_zero() -> None:
    # BOOK 7.4: UNDEFINED must not be recorded as a numeric PASS/0.
    ood = GOLDEN_REPORT["aggregate_metrics"]["ood_additive_pearson_r"]
    assert ood == {"value": None, "status": "UNDEFINED"}
    defaults = AggregateMetrics().to_dict()
    assert all(v == {"value": None, "status": "UNDEFINED"} for v in defaults.values())


# --- Invalid fixtures are rejected -------------------------------------------------


def _mutated(base: dict, mutate) -> dict:
    instance = copy.deepcopy(base)
    mutate(instance)
    return instance


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("seed"),
    lambda d: d.update(schema_version="perturbation_split/v2"),
    lambda d: d["generator_config"].update(preset="unknown_preset"),
    lambda d: d["thresholds"].update(tau_pred=-0.1),
    lambda d: d.update(expression_scale="raw_counts"),
    lambda d: d.update(unexpected_field=1),
    lambda d: d.update(condition_catalog=[c for c in d["condition_catalog"]
                                          if c["condition_id"] != "CTRL"]),
    lambda d: d["split_definition"].update(targets=[]),
    lambda d: d.update(gene_ids=[]),
    lambda d: d["thresholds"].update(ood_min_genes=0),
])
def test_invalid_manifests_rejected(mutate) -> None:
    assert _errors(MANIFEST_SCHEMA, _mutated(GOLDEN_MANIFEST, mutate)) != []


@pytest.mark.parametrize("mutate", [
    lambda d: d["aggregate_metrics"]["signal_f1"].update(value=None),  # OK without value
    lambda d: d["aggregate_metrics"]["ood_additive_pearson_r"].update(value=0.0),  # UNDEFINED as 0
    lambda d: d.update(failure_flags=["NOT_A_FLAG"]),
    lambda d: d.update(input_sha256="not-a-hash"),
    lambda d: d.update(status="INVALID_INPUT", warnings=[]),  # rejection must be explained
    lambda d: d.update(limitations=[]),
    lambda d: d["aggregate_metrics"].pop("ood_additive_pearson_r"),
    lambda d: d.update(schema_version="perturbationsplit.report/v2"),
    lambda d: d.update(metrics_by_context_condition=[]),  # OK report needs >= 1 cell
    lambda d: d["metrics_by_context_condition"][0]["metrics"].pop("signal_f1"),
])
def test_invalid_reports_rejected(mutate) -> None:
    assert _errors(REPORT_SCHEMA, _mutated(GOLDEN_REPORT, mutate)) != []


def test_invalid_types_rejected() -> None:
    with pytest.raises(ValueError):
        GeneratorConfig(tau_pred=0.0)
    with pytest.raises(ValueError):
        GeneratorConfig(seed=-1)
    with pytest.raises(ValueError):
        GeneratorConfig(expression_scale="raw_counts")
    with pytest.raises(ValueError):
        MetricResult.ok(float("nan"))
    with pytest.raises(ValueError):
        MetricResult(status=MetricStatus.OK, value=None)
    with pytest.raises(ValueError):
        MetricResult(status=MetricStatus.UNDEFINED, value=0.0)
    with pytest.raises(ValueError):
        Thresholds(ood_min_genes=0)

    bad_manifest = copy.deepcopy(GOLDEN_MANIFEST)
    bad_manifest["seed"] = bad_manifest["seed"] + 1  # manifest/generator seed mismatch
    with pytest.raises(ValueError):
        Manifest.from_dict(bad_manifest)

    bad_report = copy.deepcopy(GOLDEN_REPORT)
    bad_report["input_sha256"] = "XYZ"
    with pytest.raises(ValueError):
        Report.from_dict(bad_report)
