"""Self-contained HTML audit-report rendering (P058-T008).

Renders a ``perturbationsplit.report/v1`` dict (see
:mod:`perturbationsplit.report.json_report`) as a single HTML file
with inline CSS only: no external URLs, no scripts, no external
fonts or images (IMPLEMENTATION_PLAN offline/local-first contract,
BOOK sections 11-12). Every interpolated string is HTML-escaped,
``UNDEFINED`` metrics are shown as ``UNDEFINED`` (never 0), and
identical input produces byte-identical output (fixed section and
row orders, no timestamps).

The report schema v1 has no ``preset`` field (the preset lives in
the run manifest), so the preset is displayed when the caller
passes ``preset=...`` (or when a future dict carries a ``preset``
key); otherwise the header states it is not recorded in the
report. The document spec version shown is ``types.SPEC_VERSION``.
"""

from __future__ import annotations

import html
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from perturbationsplit.core.types import (
    AGGREGATE_METRIC_NAMES,
    CELL_METRIC_NAMES,
    CELL_OPTIONAL_METRIC_NAMES,
    SPEC_VERSION,
    Thresholds,
)

__all__ = [
    "FLAG_EXPLANATIONS",
    "METRIC_GLOSSES",
    "render_html_report",
    "write_html_report",
]

# One-line plain-language meanings for the failure flags
# (triggers: BOOK section 8 witnesses, ADR-12/12A).
FLAG_EXPLANATIONS: dict[str, str] = {
    "BACKGROUND_DOMINATED": (
        "Overall expression fit looks strong, but perturbation-signal recovery is at "
        "floor level: the model is mostly predicting background, not perturbation effects."
    ),
    "PERTURBATION_SIGNAL_MISSED": (
        "The model recovers almost none of the true perturbation signal "
        "(signal F1 at or below the floor threshold)."
    ),
    "BACKGROUND_LEAKAGE": (
        "The model predicts perturbation effects on genes that should not change "
        "(background false-positive rate above the allowed limit)."
    ),
    "SIGN_FLIP": (
        "In at least one context, most supported predicted effects point in the "
        "wrong direction."
    ),
    "OOD_FAIL": (
        "Held-out additive combinations are predicted poorly "
        "(OOD correlation below the required threshold, or constant "
        "predictions on combinations whose true effects vary)."
    ),
}

# Short glosses for the metrics (definitions: BOOK section 7.4).
METRIC_GLOSSES: dict[str, str] = {
    "raw_expression_r2": "Overall expression fit against oracle means; high values can come from background alone.",
    "signal_precision": "Share of predicted perturbation genes that truly carry signal.",
    "signal_recall": "Share of true perturbation genes the model detects.",
    "signal_f1": "Harmonic summary of signal precision and recall (count form).",
    "background_fpr": "Share of unchanged genes wrongly predicted to change.",
    "background_leakage_ratio": "Predicted change on unchanged genes relative to predicted change on signal genes.",
    "delta_rmse": "Root-mean-square error of predicted perturbation effects.",
    "sign_accuracy": "Share of true signal genes whose predicted effect has the correct direction.",
    "ood_additive_pearson_r": "Correlation of predicted vs true effects on held-out additive combinations.",
    "ood_pearson_r": "Per-combination correlation of predicted vs true effects on the component-support union.",
}

_CSS = """
body { font-family: sans-serif; margin: 2em auto; max-width: 64em; padding: 0 1em; color: #1a1a1a; }
h1 { font-size: 1.5em; }
h2 { font-size: 1.15em; margin-top: 1.6em; border-bottom: 1px solid #ccc; padding-bottom: 0.2em; }
table { border-collapse: collapse; margin: 0.6em 0; }
th, td { border: 1px solid #ccc; padding: 0.3em 0.6em; text-align: left; font-size: 0.92em; }
th { background: #f0f0f0; }
code { font-family: monospace; word-break: break-all; }
.flag { font-weight: bold; color: #8b0000; }
.undefined { font-style: italic; color: #555; }
""".strip()


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_number(value: Any) -> str:
    if isinstance(value, bool):
        return _esc(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    return _esc(value)


def _fmt_metric(metric: Any) -> str:
    """Display a {value, status} metric: value, or its status word.

    Non-OK metrics (UNDEFINED / INTERACTION_UNIDENTIFIABLE /
    INVALID_INPUT) show the status itself, never 0.
    """
    if not isinstance(metric, Mapping):
        return '<span class="undefined">not recorded</span>'
    status = metric.get("status")
    value = metric.get("value")
    if status == "OK" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return _esc(repr(float(value)))
    if isinstance(status, str) and status:
        return f'<span class="undefined">{_esc(status)}</span>'
    return '<span class="undefined">not recorded</span>'


def _metric_status(metric: Any) -> str:
    if isinstance(metric, Mapping) and isinstance(metric.get("status"), str):
        return _esc(metric["status"])
    return "not recorded"


def _ordered_keys(mapping: Mapping[str, Any], preferred: tuple[str, ...]) -> list[str]:
    keys = [k for k in preferred if k in mapping]
    keys.extend(sorted(k for k in mapping if k not in preferred))
    return keys


def _header_section(report: Mapping[str, Any], preset: str | None) -> str:
    preset_value = preset if preset else report.get("preset")
    preset_display = (
        _esc(preset_value)
        if isinstance(preset_value, str) and preset_value
        else "not recorded in report (schema v1; see run manifest)"
    )
    rows = [
        ("Run ID", _esc(report.get("run_id", "not recorded"))),
        ("Preset", preset_display),
        ("Seed", _fmt_number(report.get("seed", "not recorded"))),
        ("Model", _esc(report.get("model_label", "not recorded"))),
        ("Spec version", _esc(SPEC_VERSION)),
        ("Report schema", _esc(report.get("schema_version", "not recorded"))),
        ("Status", _esc(report.get("status", "not recorded"))),
        ("Input SHA-256", f"<code>{_esc(report.get('input_sha256', 'not recorded'))}</code>"),
    ]
    body = "\n".join(f"<tr><th>{name}</th><td>{value}</td></tr>" for name, value in rows)
    return f"<h2>Run</h2>\n<table>\n{body}\n</table>"


def _aggregate_section(report: Mapping[str, Any]) -> str:
    aggregate = report.get("aggregate_metrics")
    if not isinstance(aggregate, Mapping) or not aggregate:
        return "<h2>Aggregate metrics</h2>\n<p>Not recorded.</p>"
    rows = []
    for name in _ordered_keys(aggregate, AGGREGATE_METRIC_NAMES):
        metric = aggregate[name]
        gloss = METRIC_GLOSSES.get(name, "")
        rows.append(
            f"<tr><td><code>{_esc(name)}</code></td><td>{_fmt_metric(metric)}</td>"
            f"<td>{_metric_status(metric)}</td><td>{_esc(gloss)}</td></tr>"
        )
    body = "\n".join(rows)
    return (
        "<h2>Aggregate metrics</h2>\n"
        "<p>Pooled (micro) aggregates. Background FPR and delta RMSE pool over "
        "perturbed cells only (CTRL cells carry no perturbation signal and are "
        "UNDEFINED for those metrics); raw expression R2 pools over all target "
        "cells. Macro (per-cell mean) aggregates and OOD defined-counts are in "
        "the JSON report (aggregate_metrics_macro / ood_defined_counts). "
        "UNDEFINED means the metric is not defined for this input; it is never a pass.</p>\n"
        "<table>\n<tr><th>Metric</th><th>Value</th><th>Status</th><th>What it means</th></tr>\n"
        f"{body}\n</table>"
    )


def _flags_section(report: Mapping[str, Any]) -> str:
    flags = report.get("failure_flags")
    if not isinstance(flags, (list, tuple)) or not flags:
        return "<h2>Failure flags</h2>\n<p>No failure flags were triggered.</p>"
    rows = []
    for flag in flags:
        explanation = FLAG_EXPLANATIONS.get(
            str(flag),
            "See the aggregate and per-cell metrics in this report "
            "for the values behind this flag.",
        )
        rows.append(
            f'<tr><td class="flag">{_esc(flag)}</td><td>{_esc(explanation)}</td></tr>'
        )
    body = "\n".join(rows)
    return (
        "<h2>Failure flags</h2>\n"
        "<table>\n<tr><th>Flag</th><th>What it means</th></tr>\n"
        f"{body}\n</table>"
    )


def _split_section(report: Mapping[str, Any]) -> str:
    summary = report.get("split_summary")
    if not isinstance(summary, Mapping) or not summary:
        return "<h2>Split summary</h2>\n<p>Not recorded.</p>"
    rows = "\n".join(
        f"<tr><td><code>{_esc(key)}</code></td><td>{_fmt_number(summary[key])}</td></tr>"
        for key in sorted(summary)
    )
    return f"<h2>Split summary</h2>\n<table>\n{rows}\n</table>"


def _thresholds_section(report: Mapping[str, Any]) -> str:
    thresholds = report.get("thresholds")
    if not isinstance(thresholds, Mapping) or not thresholds:
        return "<h2>Frozen thresholds</h2>\n<p>Not recorded.</p>"
    preferred = tuple(Thresholds().to_dict())
    rows = "\n".join(
        f"<tr><td><code>{_esc(key)}</code></td><td>{_fmt_number(thresholds[key])}</td></tr>"
        for key in _ordered_keys(thresholds, preferred)
    )
    return (
        "<h2>Frozen thresholds</h2>\n"
        "<p>Thresholds frozen in the run manifest before results were seen.</p>\n"
        f"<table>\n{rows}\n</table>"
    )


def _cells_section(report: Mapping[str, Any]) -> str:
    cells = report.get("metrics_by_context_condition")
    if not isinstance(cells, (list, tuple)) or not cells:
        return (
            "<h2>Per-context / per-condition metrics</h2>\n"
            "<p>No evaluated cells (see warnings).</p>"
        )
    metric_names = list(CELL_METRIC_NAMES)
    if any(
        isinstance(c, Mapping)
        and isinstance(c.get("metrics"), Mapping)
        and any(name in c["metrics"] for name in CELL_OPTIONAL_METRIC_NAMES)
        for c in cells
    ):
        metric_names.extend(CELL_OPTIONAL_METRIC_NAMES)
    header = "".join(f"<th>{_esc(name)}</th>" for name in metric_names)
    rows = []
    for cell in cells:
        if not isinstance(cell, Mapping):
            continue
        metrics = cell.get("metrics") if isinstance(cell.get("metrics"), Mapping) else {}
        values = "".join(f"<td>{_fmt_metric(metrics.get(name))}</td>" for name in metric_names)
        rows.append(
            f"<tr><td>{_esc(cell.get('context_id', ''))}</td>"
            f"<td>{_esc(cell.get('condition_id', ''))}</td>"
            f"<td>{_esc(cell.get('status', ''))}</td>{values}</tr>"
        )
    body = "\n".join(rows)
    return (
        "<h2>Per-context / per-condition metrics</h2>\n"
        "<table>\n<tr><th>Context</th><th>Condition</th><th>Status</th>"
        f"{header}</tr>\n{body}\n</table>"
    )


def _list_section(title: str, items: Any, empty_text: str) -> str:
    if not isinstance(items, (list, tuple)) or not items:
        return f"<h2>{_esc(title)}</h2>\n<p>{_esc(empty_text)}</p>"
    lis = "\n".join(f"<li>{_esc(item)}</li>" for item in items)
    return f"<h2>{_esc(title)}</h2>\n<ul>\n{lis}\n</ul>"


_HOW_TO_READ = """<h2>How to read this report</h2>
<p>Read the overall expression fit (<code>raw_expression_r2</code>) and the
perturbation-signal metrics side by side, never as one score. A model can fit
overall expression well by predicting the unchanged background while recovering
none of the perturbation effect; that pattern shows up as a high
<code>raw_expression_r2</code> together with a near-zero <code>signal_f1</code>
and the BACKGROUND_DOMINATED / PERTURBATION_SIGNAL_MISSED flags.</p>
<p><code>signal_f1</code>, <code>signal_precision</code> and
<code>signal_recall</code> measure recovery of the true perturbation support;
<code>background_fpr</code> and <code>background_leakage_ratio</code> measure
spurious predicted effects on genes that should not change;
<code>sign_accuracy</code> checks effect direction; <code>delta_rmse</code>
measures effect-size error; <code>ood_additive_pearson_r</code> measures
generalization to held-out additive combinations.</p>
<p>UNDEFINED means a metric is not defined for this input (for example a
constant prediction gives no OOD correlation). UNDEFINED is never shown as 0
and never counts as a pass. INTERACTION_UNIDENTIFIABLE marks held-out
interactions that cannot be inferred from the training information; those
cells are not judged as ordinary OOD failures.</p>
<p>This audit uses synthetic data with known ground truth only. Passing or
failing here does not establish that a model is biologically correct on real
perturbation data.</p>"""


def render_html_report(report_dict: Mapping[str, Any], *, preset: str | None = None) -> str:
    """Render ``report_dict`` as a self-contained HTML string.

    ``preset`` optionally supplies the run preset for display (the
    report schema v1 does not carry it; pass
    ``run.manifest.generator_config.preset.value``). All
    interpolated strings are HTML-escaped. The output contains no
    external references and is byte-identical for identical input.
    Raises ``ValueError`` when ``report_dict`` is not a mapping or
    ``preset`` is not a string.
    """
    if not isinstance(report_dict, Mapping):
        raise ValueError(f"report_dict must be a mapping, got {type(report_dict).__name__}")
    if preset is not None and not isinstance(preset, str):
        raise ValueError("preset must be a string or None")
    run_id = report_dict.get("run_id", "")
    title = f"PerturbationSplit audit report — {run_id}" if run_id else "PerturbationSplit audit report"
    sections = [
        f"<h1>{_esc(title)}</h1>",
        _header_section(report_dict, preset),
        _aggregate_section(report_dict),
        _flags_section(report_dict),
        _split_section(report_dict),
        _cells_section(report_dict),
        _thresholds_section(report_dict),
        _list_section("Warnings", report_dict.get("warnings"), "None."),
        _list_section("Limitations", report_dict.get("limitations"), "Not recorded."),
        _HOW_TO_READ,
    ]
    body = "\n".join(sections)
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{_esc(title)}</title>\n<style>\n{_CSS}\n</style>\n</head>\n"
        f"<body>\n{body}\n</body>\n</html>\n"
    )


def write_html_report(
    path: str | Path, report_dict: Mapping[str, Any], *, preset: str | None = None
) -> str:
    """Render ``report_dict`` and write it to ``path`` as UTF-8 HTML.

    Parent directories are created as needed. Returns the rendered
    HTML string (identical to the file content).
    """
    text = render_html_report(report_dict, preset=preset)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    return text
