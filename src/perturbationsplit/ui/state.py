"""Pure workflow functions behind the Streamlit UI (T009).

This module deliberately imports no Streamlit: every function is a
deterministic mapping from plain inputs (preset name, seed, prediction
arrays, CSV bytes) to plain outputs (runs, report dicts, artifact
bytes), so the whole UI workflow is unit-testable without a browser.

All audit math goes through the locked core/report/io APIs
(``core.generator``, ``core.baselines``, ``report.json_report``,
``io.csv_io``, ``io.run_store``); nothing here re-implements a metric,
a threshold, or a split rule (IMPLEMENTATION_PLAN.md: "UI must not
copy or rewrite core algorithms").

Isolation contract (BOOK sections 9.1 and 12): ``model_input.zip`` is
produced by ``io.run_store.export_model_input_zip`` and never contains
oracle truth. The full run bundle does contain ``oracle_truth.npz``
and is therefore only ever exposed under the explicit audit-side-only
filename :data:`ORACLE_BUNDLE_FILENAME`, with a warning file inside
the archive.
"""

from __future__ import annotations

import io as _io
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core import baselines
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.splits import validate_split
from perturbationsplit.core.types import DEFAULT_SEED, Preset
from perturbationsplit.io.csv_io import read_predictions_csv, write_predictions_csv
from perturbationsplit.io.run_store import export_model_input_zip, write_run
from perturbationsplit.report.html_report import render_html_report
from perturbationsplit.report.json_report import build_report_dict, serialize_report_dict

__all__ = [
    "BASELINE_DESCRIPTIONS",
    "FLAG_EXPLANATIONS",
    "METRIC_LABELS",
    "ORACLE_BUNDLE_FILENAME",
    "PRESET_DESCRIPTIONS",
    "UPLOADED_MODEL_NAME",
    "aggregate_rows",
    "audit_uploaded_predictions",
    "export_artifacts",
    "format_metric",
    "make_run",
    "per_condition_rows",
    "run_baseline_audit",
    "run_summary",
]

# Model label recorded in reports built from an uploaded CSV. The locked
# predictions.csv format carries no model column (io.csv_io), so the UI
# supplies this fixed label; it is part of the report's model_label.
UPLOADED_MODEL_NAME = "uploaded_predictions"

# The only artifact that may contain oracle truth. The filename itself
# is the warning: audit-side only, never hand it to a model/predictor.
ORACLE_BUNDLE_FILENAME = "run_with_oracle_audit_side_only.zip"

_ORACLE_WARNING_TEXT = (
    "AUDIT-SIDE ONLY — CONTAINS ORACLE TRUTH\n"
    "\n"
    "This run bundle contains oracle/oracle_truth.npz: the hidden true\n"
    "deltas and signal masks used to audit predictions. It exists so an\n"
    "auditor can reproduce the report. Never give this bundle (or the\n"
    "oracle file inside it) to a model or predictor being audited; the\n"
    "blind predictor-side export is model_input.zip.\n"
)

# One-line plain-language descriptions for the sidebar (BOOK section 7.5
# preset order). Keys are the locked Preset values.
PRESET_DESCRIPTIONS: dict[str, str] = {
    Preset.SPARSE_SIGNAL.value: (
        "A sparse but clearly detectable perturbation signal on a moderate background."
    ),
    Preset.BACKGROUND_DOMINANT.value: (
        "Background expression is much stronger than the perturbation signal, so "
        "overall fit can look good while the signal is missed entirely."
    ),
    Preset.CONTEXT_CONFOUNDED.value: (
        "Sample background is correlated with the perturbation label, which can "
        "fool a model into crediting background for the effect."
    ),
    Preset.ADDITIVE_OOD.value: (
        "Held-out combinations whose true effect is the sum of the single "
        "effects seen in training."
    ),
    Preset.INTERACTION_OOD.value: (
        "Held-out combinations with an extra interaction term that cannot be "
        "inferred from the training data."
    ),
    Preset.SIGN_FLIP.value: (
        "The same perturbation pushes genes in opposite directions in the two "
        "contexts."
    ),
}

# The seven locked baseline builders (core.baselines), in display order.
_BASELINE_BUILDERS = {
    "baseline_only": baselines.baseline_only,
    "exact_oracle": baselines.exact_oracle,
    "near_oracle": baselines.near_oracle,
    "additive_composer": baselines.additive_composer,
    "background_leaky": baselines.background_leaky,
    "sign_flipped": baselines.sign_flipped,
    "context_blind": baselines.context_blind,
}

BASELINE_DESCRIPTIONS: dict[str, str] = {
    "baseline_only": (
        "Predicts the control (background) mean for every condition — no "
        "perturbation effect at all."
    ),
    "exact_oracle": (
        "Predicts the true means exactly — the ceiling every audit should "
        "score as perfect."
    ),
    "near_oracle": "The true means plus small noise — a strong but imperfect model.",
    "additive_composer": (
        "Composes held-out combinations by adding the single-perturbation "
        "effects it could have learned."
    ),
    "background_leaky": (
        "The true means plus background-like variation on unchanged genes, "
        "leaking background into the predicted effects."
    ),
    "sign_flipped": "Predicts every perturbation effect with the wrong sign.",
    "context_blind": (
        "Uses one context's effects for every context, ignoring context "
        "differences."
    ),
}

# One-line explanations of the locked failure flags (ADR-12 / ADR-12A).
FLAG_EXPLANATIONS: dict[str, str] = {
    "BACKGROUND_DOMINATED": (
        "Overall expression fit is high (raw R² ≥ 0.90) while signal F1 is "
        "≤ 0.05: the predictions explain the background, not the perturbation."
    ),
    "PERTURBATION_SIGNAL_MISSED": (
        "Signal F1 ≤ 0.05: the predictions recover almost none of the genes "
        "the perturbation actually changes."
    ),
    "BACKGROUND_LEAKAGE": (
        "Background FPR > 0.05: too many unchanged genes are falsely "
        "predicted to change — background is leaking into the effects."
    ),
    "SIGN_FLIP": (
        "In at least one condition, most confidently predicted signal genes "
        "have the wrong direction of effect."
    ),
    "OOD_FAIL": (
        "Additive held-out combinations correlate with the truth at "
        "Pearson r < 0.90: seen single effects are not being composed."
    ),
}

# Display labels for the locked aggregate metric names (report schema).
METRIC_LABELS: dict[str, str] = {
    "raw_expression_r2": "Raw expression R²",
    "signal_precision": "Signal precision",
    "signal_recall": "Signal recall",
    "signal_f1": "Signal F1",
    "background_fpr": "Background FPR",
    "background_leakage_ratio": "Background leakage ratio (BLR)",
    "delta_rmse": "Delta RMSE",
    "sign_accuracy": "Sign accuracy",
    "ood_additive_pearson_r": "Additive OOD Pearson r",
    "ood_pearson_r": "OOD Pearson r",
}

# Canonical aggregate display order (pooled primary aggregation, ADR-5).
METRIC_ORDER: tuple[str, ...] = (
    "raw_expression_r2",
    "signal_precision",
    "signal_recall",
    "signal_f1",
    "background_fpr",
    "background_leakage_ratio",
    "delta_rmse",
    "sign_accuracy",
    "ood_additive_pearson_r",
)


def make_run(preset_name: str, seed: int = DEFAULT_SEED) -> Any:
    """Generate one synthetic run for ``preset_name`` at ``seed``.

    Deterministic: the same ``(preset_name, seed)`` always produces
    bit-identical arrays (BOOK FR-01). Raises ``ValueError`` for an
    unknown preset name or an out-of-range seed, via the locked
    generator contract.
    """
    preset = Preset(preset_name)
    return generate(preset_config(preset, seed))


def _report_for(run: Any, pred: Any, model_name: str) -> dict[str, Any]:
    """Build the locked report dict for ``pred``.

    The report's ``input_sha256`` is, per ADR-14, the SHA-256 of the
    predictions.csv bytes for exactly this prediction array, so the
    array is serialized through ``io.csv_io`` first and the returned
    digest is used. This keeps the in-UI report identical to the
    report for the downloadable predictions.csv.
    """
    with tempfile.TemporaryDirectory(prefix="perturbationsplit-ui-") as tmp:
        sha256 = write_predictions_csv(Path(tmp) / "predictions.csv", run, pred, model_name)
    return build_report_dict(run, pred, model_name, sha256)


def run_baseline_audit(run: Any, baseline_name: str) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Audit one built-in baseline on ``run``.

    Returns ``(pred, report_dict)`` where ``pred`` is the baseline's
    ``[T, G]`` predicted-means array and ``report_dict`` validates
    against ``perturbationsplit.report/v1``. Baseline builders use
    their locked default seeds, so the result is deterministic.
    Raises ``ValueError`` for an unknown baseline name.
    """
    builder = _BASELINE_BUILDERS.get(baseline_name)
    if builder is None:
        known = ", ".join(sorted(_BASELINE_BUILDERS))
        raise ValueError(f"unknown baseline {baseline_name!r}; expected one of: {known}")
    pred = builder(run)
    return pred, _report_for(run, pred, baseline_name)


def audit_uploaded_predictions(
    run: Any, csv_bytes: bytes
) -> tuple[NDArray[np.float64], dict[str, Any]] | tuple[None, str]:
    """Audit an uploaded predictions.csv (raw bytes) against ``run``.

    Fail-closed: any rejection by the locked CSV reader (wrong header,
    missing/duplicate/unknown rows, non-finite values, ...) returns
    ``(None, error_message)`` with the reader's message instead of
    raising, so the UI can show it verbatim and keep running. On
    success returns ``(pred, report_dict)`` with the report's
    ``input_sha256`` equal to the SHA-256 of ``csv_bytes`` (ADR-14).
    """
    if csv_bytes is None:
        return None, "No predictions file was provided."
    if not isinstance(csv_bytes, (bytes, bytearray)):
        return None, "Uploaded predictions must be CSV file bytes."
    if len(csv_bytes) == 0:
        return None, "The uploaded predictions file is empty."
    with tempfile.TemporaryDirectory(prefix="perturbationsplit-ui-") as tmp:
        path = Path(tmp) / "predictions.csv"
        path.write_bytes(bytes(csv_bytes))
        try:
            pred, _model_name, sha256 = read_predictions_csv(path, run)
        except ValueError as exc:
            return None, str(exc)
    report = build_report_dict(run, pred, UPLOADED_MODEL_NAME, sha256)
    return pred, report


def _preset_value(run: Any) -> str | None:
    """The run's preset value string, or None if not recoverable."""
    manifest = getattr(run, "manifest", None)
    config = getattr(manifest, "generator_config", None)
    preset = getattr(config, "preset", None)
    if preset is None:
        return None
    return str(getattr(preset, "value", preset))


def _zip_bytes(members: Mapping[str, bytes]) -> bytes:
    """Deterministic ZIP bytes: fixed timestamps, given member order."""
    buffer = _io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arcname, data in members.items():
            info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def export_artifacts(run: Any, pred: Any, model_name: str) -> dict[str, bytes]:
    """Build every downloadable artifact for one audited prediction.

    Returns ``{filename: bytes}`` with, in order:

    * ``predictions.csv`` — the locked long-format predictions;
    * ``report.json`` — the ``perturbationsplit.report/v1`` report
      (``input_sha256`` matches the predictions.csv bytes, ADR-14);
    * ``report.html`` — the self-contained HTML rendering (no external
      resources, no scripts);
    * ``model_input.zip`` — the blind predictor-side export from
      ``io.run_store.export_model_input_zip``; contains no oracle file
      or oracle bytes (BOOK FR-03);
    * :data:`ORACLE_BUNDLE_FILENAME` — the full run bundle including
      ``oracle/oracle_truth.npz``, explicitly labeled audit-side only
      in the filename and in an ``ORACLE_WARNING.txt`` member.

    Deterministic given ``(run, pred, model_name)``.
    """
    with tempfile.TemporaryDirectory(prefix="perturbationsplit-ui-") as tmp:
        root = Path(tmp)
        pred_path = root / "predictions.csv"
        sha256 = write_predictions_csv(pred_path, run, pred, model_name)
        predictions_csv = pred_path.read_bytes()

        report = build_report_dict(run, pred, model_name, sha256)
        report_json = serialize_report_dict(report).encode("utf-8")
        report_html = render_html_report(report, preset=_preset_value(run)).encode("utf-8")

        run_dir = write_run(root / "run", run)
        model_zip_path = export_model_input_zip(run_dir, root / "model_input.zip")
        model_input_zip = model_zip_path.read_bytes()

        bundle_members: dict[str, bytes] = {}
        for path in sorted(run_dir.rglob("*")):
            if path.is_file():
                bundle_members[path.relative_to(run_dir).as_posix()] = path.read_bytes()
        bundle_members["predictions/predictions.csv"] = predictions_csv
        bundle_members["reports/report.json"] = report_json
        bundle_members["reports/report.html"] = report_html
        bundle_members["ORACLE_WARNING.txt"] = _ORACLE_WARNING_TEXT.encode("utf-8")
        bundle_zip = _zip_bytes(dict(sorted(bundle_members.items())))

    return {
        "predictions.csv": predictions_csv,
        "report.json": report_json,
        "report.html": report_html,
        "model_input.zip": model_input_zip,
        ORACLE_BUNDLE_FILENAME: bundle_zip,
    }


def format_metric(metric: Any) -> str:
    """Format one ``{value, status}`` metric for display.

    A non-OK status (UNDEFINED, INTERACTION_UNIDENTIFIABLE,
    INVALID_INPUT) is shown as the status word itself — never as 0
    (ADR-2). OK values use four decimal places.
    """
    if not isinstance(metric, Mapping):
        return str(metric)
    status = str(metric.get("status", ""))
    value = metric.get("value")
    if status != "OK" or value is None:
        return status or "UNDEFINED"
    return f"{float(value):.4f}"


def aggregate_rows(report: Mapping[str, Any]) -> list[dict[str, str]]:
    """Display rows for the aggregate (pooled) metrics table."""
    aggregate = report.get("aggregate_metrics") or {}
    names = [n for n in METRIC_ORDER if n in aggregate]
    names += [n for n in aggregate if n not in names]
    rows: list[dict[str, str]] = []
    for name in names:
        metric = aggregate[name]
        rows.append(
            {
                "Metric": METRIC_LABELS.get(name, name),
                "Value": format_metric(metric),
                "Status": str(metric.get("status", "")) if isinstance(metric, Mapping) else "",
            }
        )
    return rows


def per_condition_rows(report: Mapping[str, Any]) -> list[dict[str, str]]:
    """Display rows for the per-context/condition metrics table."""
    cells = report.get("metrics_by_context_condition") or []
    metric_names: list[str] = []
    for cell in cells:
        for name in (cell.get("metrics") or {}):
            if name not in metric_names:
                metric_names.append(name)
    ordered = [n for n in (*METRIC_ORDER, "ood_pearson_r") if n in metric_names]
    ordered += [n for n in metric_names if n not in ordered]
    rows: list[dict[str, str]] = []
    for cell in cells:
        metrics = cell.get("metrics") or {}
        row = {
            "Context": str(cell.get("context_id", "")),
            "Condition": str(cell.get("condition_id", "")),
            "Status": str(cell.get("status", "")),
        }
        for name in ordered:
            row[METRIC_LABELS.get(name, name)] = (
                format_metric(metrics[name]) if name in metrics else "—"
            )
        rows.append(row)
    return rows


def run_summary(run: Any) -> dict[str, Any]:
    """Plain summary of a generated run for the UI header/sidebar.

    Includes the locked split validation outcome (``core.splits``):
    ``split_ok`` plus the names/details of any failed checks.
    """
    manifest = run.manifest
    validation = validate_split(run)
    failed = [
        f"{check.name}: {check.detail}" for check in validation.checks if not check.passed
    ]
    return {
        "run_id": manifest.run_id,
        "preset": _preset_value(run),
        "seed": manifest.seed,
        "expression_scale": manifest.expression_scale,
        "n_genes": len(manifest.gene_ids),
        "n_contexts": len(manifest.context_ids),
        "n_targets": len(run.targets),
        "n_train_cells": int(np.asarray(run.X_train).shape[0]),
        "tau_pred": manifest.thresholds.tau_pred,
        "split_summary": dict(validation.summary),
        "split_ok": bool(validation.ok),
        "split_failed_checks": failed,
        "interaction_unidentifiable_targets": [
            f"{ctx} / {cond}" for ctx, cond in validation.interaction_unidentifiable_targets
        ],
    }
