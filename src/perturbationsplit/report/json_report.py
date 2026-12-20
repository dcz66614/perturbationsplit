"""JSON audit-report serialization (P058-T008).

Builds the ``perturbationsplit.report/v1`` report dict (PROJECT_BOOK
section 9.4) from a generated run plus predicted means, validates it
against the locked schema ``schemas/perturbationsplit_report_v1.schema.json``
with jsonschema, and writes it as deterministic JSON bytes.

Contract notes (authority: ADR > PLAN > BOOK; the locked schema is
the machine-checkable form of BOOK 9.4):

* The schema sets ``additionalProperties: false`` at the top level,
  so the report dict carries exactly the schema fields:
  ``schema_version`` (the const ``perturbationsplit.report/v1``),
  ``run_id``, ``seed``, ``model_label``, ``input_sha256``,
  ``status``, ``thresholds``, ``split_summary``,
  ``metrics_by_context_condition``, ``aggregate_metrics``,
  ``failure_flags``, ``warnings`` and ``limitations``. There is no
  ``preset`` / ``spec_version`` / ``model_name`` key in schema v1:
  the model name is serialized as ``model_label``, the document
  spec version is ``types.SPEC_VERSION`` ("1.0.0", shown by the
  HTML renderer), and the preset lives only in the run manifest.
* Every metric uses the canonical ``{value, status}`` encoding
  (ADR-15): a finite number iff ``status`` is ``OK``, else
  ``value`` is ``null``. ``UNDEFINED`` is never serialized as 0.
* ``aggregate_metrics`` is the pooled/micro primary basis
  (ADR-5/6); ``split_summary`` carries the ADR-19 keys produced by
  ``core.audit.evaluate_run``.
* ``input_sha256`` is the SHA-256 of the predictions.csv bytes
  (ADR-14); callers obtain it from
  ``io.csv_io.read_predictions_csv`` / ``write_predictions_csv``.
* Structural prediction failures raised by ``evaluate_run`` as
  ``ValueError`` are mapped to a schema-valid ``INVALID_INPUT``
  report (BOOK 9.3 fail-closed; the mapping is the report layer's
  job per the T005/T007 contracts). A run without a usable
  manifest cannot be reported at all and raises ``ValueError``.
* Serialization is byte-deterministic: ``json.dumps`` with
  ``sort_keys=True``, ``indent=2``, ``ensure_ascii=True`` and
  ``allow_nan=False``, plus one trailing newline. Floats keep
  full ``repr`` precision; NaN/Infinity can never appear because
  non-finite metric values are rejected before serialization and
  ``allow_nan=False`` fails closed as a backstop.

Validation is fail-closed: :func:`validate_report_dict` raises
``ValueError`` for any schema violation or non-finite number, and
:func:`build_report_dict` validates its own output before
returning it.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from perturbationsplit.core.audit import evaluate_run
from perturbationsplit.core.types import (
    AGGREGATE_METRIC_NAMES,
    SCHEMA_VERSION_REPORT,
    AggregateMetrics,
    FailureFlag,
    Manifest,
    MetricStatus,
    SplitKind,
)

__all__ = [
    "LIMITATIONS",
    "build_report_dict",
    "serialize_report_dict",
    "validate_report_dict",
    "write_json_report",
]

_SCHEMA_FILENAME = "perturbationsplit_report_v1.schema.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Deterministic report limitations (BOOK 9.4 requires >= 1; BOOK 13
# synthetic-only scope). Kept as constants so identical inputs give
# byte-identical reports.
LIMITATIONS: tuple[str, ...] = (
    "Synthetic-data-only audit: results do not establish real biological validity (BOOK 13).",
    "Metrics are computed against the synthetic oracle truth of this run's generator "
    "configuration only; they do not measure performance on real perturbation data.",
)

_schema_cache: dict[str, Any] | None = None


def _load_schema() -> dict[str, Any]:
    """Load the locked report schema, searching up from this file.

    Fails closed with ``ValueError`` when the schema file cannot be
    found: an unvalidated report must never be emitted silently.
    """
    global _schema_cache
    if _schema_cache is not None:
        return _schema_cache
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "schemas" / _SCHEMA_FILENAME
        if candidate.is_file():
            _schema_cache = json.loads(candidate.read_text(encoding="utf-8"))
            return _schema_cache
    raise ValueError(
        f"report schema {_SCHEMA_FILENAME} not found above {here}; "
        "cannot validate report (fail-closed)"
    )


def _check_finite_numbers(node: Any, path: str) -> None:
    """Reject NaN/Infinity anywhere in the report structure.

    JSON Schema ``type: number`` accepts NaN in Python, so this
    explicit scan is what guarantees a finite-required field is
    never non-finite (BOOK 9.3/9.4 status expression instead).
    """
    if isinstance(node, bool) or node is None or isinstance(node, (str, int)):
        return
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ValueError(f"report field {path} is non-finite: {node!r}")
        return
    if isinstance(node, Mapping):
        for key, value in node.items():
            _check_finite_numbers(value, f"{path}.{key}")
        return
    if isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            _check_finite_numbers(value, f"{path}[{i}]")
        return
    raise ValueError(f"report field {path} has non-JSON type {type(node).__name__}")


def validate_report_dict(report: Any) -> None:
    """Validate ``report`` against the locked report schema.

    Raises ``ValueError`` (fail-closed) when the value is not a
    mapping, contains a non-finite number, or violates
    ``schemas/perturbationsplit_report_v1.schema.json``. Returns
    ``None`` when the report is valid.
    """
    if not isinstance(report, Mapping):
        raise ValueError(f"report must be a mapping, got {type(report).__name__}")
    _check_finite_numbers(report, "report")
    validator = Draft202012Validator(_load_schema())
    errors = sorted(
        validator.iter_errors(report),
        key=lambda e: (list(e.absolute_path), e.message),
    )
    if errors:
        details = "; ".join(
            f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}"
            for e in errors[:5]
        )
        raise ValueError(f"report fails schema validation: {details}")


# --- Run extraction --------------------------------------------------------------


def _get(run: Any, name: str, default: Any = None) -> Any:
    if isinstance(run, Mapping):
        return run.get(name, default)
    return getattr(run, name, default)


def _manifest_of(run: Any) -> Manifest:
    manifest = _get(run, "manifest")
    if manifest is None:
        raise ValueError(
            "run.manifest is required to build a report "
            "(run_id/seed/thresholds come from the manifest)"
        )
    if isinstance(manifest, Manifest):
        return manifest
    if isinstance(manifest, Mapping):
        return Manifest.from_dict(dict(manifest))
    raise ValueError("run.manifest must be a Manifest or a manifest mapping")


def _targets_of(run: Any, manifest: Manifest) -> Sequence[Any]:
    targets = _get(run, "targets")
    if targets is None:
        targets = manifest.split_definition.targets
    return targets


def _split_label(target: Any) -> SplitKind:
    raw = target.get("split") if isinstance(target, Mapping) else getattr(target, "split", None)
    if isinstance(raw, SplitKind):
        return raw
    try:
        return SplitKind(str(raw))
    except ValueError as exc:
        raise ValueError(f"unknown target split: {raw!r}") from exc


def _split_summary(targets: Sequence[Any], manifest: Manifest) -> dict[str, int]:
    """ADR-19 split summary, counted exactly as ``core.audit`` counts it."""
    splits = [_split_label(t) for t in targets]
    return {
        "n_targets": len(splits),
        "n_train_conditions": len(manifest.split_definition.train_condition_ids),
        "n_eval_targets": sum(1 for s in splits if s in (SplitKind.TRAIN, SplitKind.EVAL)),
        "n_ood_additive": sum(1 for s in splits if s is SplitKind.OOD_ADDITIVE),
        "n_ood_interaction": sum(1 for s in splits if s is SplitKind.OOD_INTERACTION),
    }


# --- Report building ---------------------------------------------------------------


def _ok_warnings(result: Any) -> list[str]:
    """Deterministic explanatory warnings for a successful evaluation."""
    warnings: list[str] = []
    iu_cells = [
        c for c in result.cell_metrics if c.status is MetricStatus.INTERACTION_UNIDENTIFIABLE
    ]
    if iu_cells:
        warnings.append(
            f"{len(iu_cells)} interaction combination cell(s) are "
            "INTERACTION_UNIDENTIFIABLE and were excluded from OOD judgement (ADR-13)."
        )
    ood = result.aggregate.pooled.ood_additive_pearson_r
    if result.split_summary.get("n_ood_additive", 0) > 0 and ood.status is not MetricStatus.OK:
        warnings.append(
            "Additive OOD Pearson r is UNDEFINED (no defined additive combination); "
            "UNDEFINED is not a pass."
        )
    # ADR-22 (T014/F2): explain the zero-variance OOD failure mode
    # whenever it fired OOD_FAIL.
    # ADR-23 (T014/F4): disclose when the OOD macro mean rests on a
    # subset of the additive combinations.
    n_defined = result.aggregate.ood_n_defined
    n_total = result.aggregate.ood_n_additive_total
    if n_total > 0 and n_defined < n_total:
        warnings.append(
            f"OOD r rests on {n_defined}/{n_total} defined combinations; "
            "undefined combinations are excluded from the macro mean."
        )
    ood_evidence = result.failure_evidence.get(FailureFlag.OOD_FAIL, {})
    zero_variance_cells = ood_evidence.get("zero_variance_cells") or []
    if zero_variance_cells:
        warnings.append(
            f"{len(zero_variance_cells)} additive combination cell(s) have constant "
            "(zero-variance) predicted deltas on the component-support union while "
            "the true delta varies there, so their OOD Pearson r is UNDEFINED; "
            "OOD_FAIL records this zero-variance failure mode (ADR-22)."
        )
    return warnings


def build_report_dict(
    run: Any, pred: Any, model_name: str, input_sha256: str
) -> dict[str, Any]:
    """Build (and validate) the report dict for one evaluated run.

    ``run`` is a ``GeneratedRun`` / ``RunArtifacts`` (or mapping
    with ``manifest`` / ``targets`` / ``oracle``) as accepted by
    ``core.audit.evaluate_run``; ``pred`` is the predicted-means
    mapping or ``[T, G]`` array aligned to ``run.targets``;
    ``model_name`` becomes the schema's ``model_label``;
    ``input_sha256`` is the ADR-14 predictions.csv byte hash.

    Returns a dict that validates against
    ``schemas/perturbationsplit_report_v1.schema.json``. Prediction
    structural failures produce a schema-valid ``INVALID_INPUT``
    report whose warnings name the rejection (BOOK 9.3). Raises
    ``ValueError`` when the run carries no usable manifest, when
    ``model_name`` / ``input_sha256`` are malformed, or if the
    assembled report somehow fails validation (fail-closed).
    """
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model_name must be a non-empty string")
    if not isinstance(input_sha256, str) or not _SHA256_RE.match(input_sha256):
        raise ValueError("input_sha256 must be 64 lowercase hex chars (ADR-14)")
    manifest = _manifest_of(run)
    # T014/F8: a missing oracle is a usage error, not an
    # INVALID_INPUT prediction failure -- propagate ValueError
    # instead of letting the INVALID_INPUT catch below mask it.
    if not (isinstance(run, Mapping) and "true_delta" in run) and _get(run, "oracle") is None:
        raise ValueError(
            "oracle truth required: build_report_dict cannot audit a "
            "blind run (oracle is None); load the run with its oracle "
            "(read_run(..., with_oracle=True)) first"
        )

    base: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_REPORT,
        "run_id": manifest.run_id,
        "seed": manifest.seed,
        "model_label": model_name,
        "input_sha256": input_sha256,
        "limitations": list(LIMITATIONS),
    }

    try:
        result = evaluate_run(run, pred)
    except ValueError as exc:
        split_summary = _split_summary(_targets_of(run, manifest), manifest)
        report = {
            **base,
            "status": MetricStatus.INVALID_INPUT.value,
            "thresholds": manifest.thresholds.to_dict(),
            "split_summary": split_summary,
            "metrics_by_context_condition": [],
            "aggregate_metrics": AggregateMetrics().to_dict(),
            "aggregate_metrics_macro": AggregateMetrics().to_dict(),
            "ood_defined_counts": {
                "n_defined": 0,
                "n_total": split_summary.get("n_ood_additive", 0),
            },
            "failure_flags": [],
            "warnings": [f"Prediction input rejected: {exc}"],
        }
        validate_report_dict(report)
        return report

    report = {
        **base,
        "status": MetricStatus.OK.value,
        "thresholds": result.thresholds.to_dict(),
        "split_summary": dict(result.split_summary),
        "metrics_by_context_condition": [c.to_dict() for c in result.cell_metrics],
        "aggregate_metrics": result.aggregate.pooled.to_dict(),
        # ADR-5/ADR-23: macro aggregates and OOD defined-counts are
        # part of the report, not just internal audit state.
        "aggregate_metrics_macro": {
            name: result.aggregate.macro[name].to_dict()
            for name in AGGREGATE_METRIC_NAMES
        },
        "ood_defined_counts": {
            "n_defined": result.aggregate.ood_n_defined,
            "n_total": result.aggregate.ood_n_additive_total,
        },
        "failure_flags": [flag.value for flag in result.failure_flags],
        "warnings": _ok_warnings(result),
    }
    validate_report_dict(report)
    return report


def serialize_report_dict(report: Mapping[str, Any]) -> str:
    """Serialize a report dict to deterministic JSON text.

    Validates first (fail-closed), then dumps with sorted keys,
    two-space indent, ASCII escaping and ``allow_nan=False``;
    floats keep full ``repr`` precision. Identical input produces
    byte-identical output. The text ends with one newline.
    """
    validate_report_dict(report)
    text = json.dumps(
        report,
        sort_keys=True,
        indent=2,
        ensure_ascii=True,
        allow_nan=False,
    )
    return text + "\n"


def write_json_report(
    path: str | Path, run: Any, pred: Any, model_name: str, input_sha256: str
) -> dict[str, Any]:
    """Build the report for ``run``/``pred`` and write it as JSON.

    Writes the deterministic bytes of :func:`serialize_report_dict`
    (UTF-8, parent directories created as needed) and returns the
    report dict so callers can feed the same dict to the HTML
    renderer without re-reading the file.
    """
    report = build_report_dict(run, pred, model_name, input_sha256)
    text = serialize_report_dict(report)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    return report
