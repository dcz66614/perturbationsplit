"""Plotly figure builders for the Streamlit UI (T009).

Pure functions: each takes a report dict and/or a run plus prediction
array and returns a ``plotly.graph_objects.Figure``. No Streamlit
calls, no network resources — only Plotly's built-in templates and
colour scales, so the figures render fully offline (BOOK FR-11).

Encoding rules honoured everywhere:

* UNDEFINED metrics are drawn as gaps annotated with their status
  word, never as bars/points at 0 (ADR-2).
* Figures that use oracle truth (true deltas, signal/invariant masks)
  say "audit-side only" in their title; they are diagnostics for the
  auditor, not information a model may see.
* True and predicted delta heatmaps share one symmetric colour scale
  (BOOK section 6.3), so no visual rescaling can fake a difference.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import plotly.graph_objects as go

__all__ = [
    "delta_heatmap_figures",
    "delta_scatter_figure",
    "leakage_histogram_figure",
    "metric_bar_figure",
    "per_condition_figure",
]

_TEMPLATE = "plotly_white"
_BLUE = "#2f6f9f"
_ORANGE = "#d97c2b"
_RED = "#b03a2e"
_GREY = "#9e9e9e"

_METRIC_ORDER: tuple[str, ...] = (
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

_METRIC_LABELS: dict[str, str] = {
    "raw_expression_r2": "Raw R²",
    "signal_precision": "Precision",
    "signal_recall": "Recall",
    "signal_f1": "Signal F1",
    "background_fpr": "Background FPR",
    "background_leakage_ratio": "BLR",
    "delta_rmse": "Delta RMSE",
    "sign_accuracy": "Sign accuracy",
    "ood_additive_pearson_r": "OOD Pearson r",
    "ood_pearson_r": "OOD Pearson r",
}


def _metric_value(metric: Any) -> float | None:
    """Numeric value of a ``{value, status}`` metric, else None.

    Anything that is not a finite OK value (UNDEFINED,
    INTERACTION_UNIDENTIFIABLE, INVALID_INPUT, missing) maps to None
    so Plotly draws a gap instead of a misleading 0.
    """
    if not isinstance(metric, Mapping):
        return None
    if str(metric.get("status", "")) != "OK":
        return None
    value = metric.get("value")
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _metric_status(metric: Any) -> str:
    if isinstance(metric, Mapping):
        return str(metric.get("status", "UNDEFINED"))
    return "UNDEFINED"


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _empty_figure(title: str, note: str) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        template=_TEMPLATE,
        title=title,
        annotations=[
            {
                "text": note,
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
                "font": {"size": 13, "color": _GREY},
            }
        ],
    )
    return fig


def metric_bar_figure(report_dict: Mapping[str, Any]) -> go.Figure:
    """Bar chart of the pooled aggregate metrics.

    UNDEFINED (or otherwise non-OK) metrics get a missing bar (``y``
    is None) with the status word annotated at the axis; a genuine
    0.0 (e.g. signal F1 = 0 for baseline-only) stays a real zero bar,
    so the two cases can never be confused.
    """
    aggregate = report_dict.get("aggregate_metrics") or {}
    if not aggregate:
        return _empty_figure(
            "Aggregate metrics (pooled)",
            "No aggregate metrics in this report.",
        )
    names = [n for n in _METRIC_ORDER if n in aggregate]
    names += [n for n in aggregate if n not in names]

    labels: list[str] = []
    values: list[float | None] = []
    texts: list[str] = []
    colours: list[str] = []
    undefined: list[tuple[str, str]] = []
    for name in names:
        metric = aggregate[name]
        label = _METRIC_LABELS.get(name, name)
        value = _metric_value(metric)
        labels.append(label)
        values.append(value)
        if value is None:
            status = _metric_status(metric)
            texts.append(status)
            colours.append(_GREY)
            undefined.append((label, status))
        else:
            texts.append(_fmt(value))
            colours.append(_BLUE)

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            marker={"color": colours},
            hovertemplate="%{x}: %{text}<extra></extra>",
            name="Aggregate (pooled)",
        )
    )
    defined = [v for v in values if v is not None]
    top = max(defined) if defined else 1.0
    bottom = min([0.0, *defined]) if defined else 0.0
    span = top - bottom
    fig.update_layout(
        template=_TEMPLATE,
        title="Aggregate metrics (pooled)",
        yaxis_title="value",
        yaxis_range=[bottom - 0.05 * (span or 1.0), top + 0.25 * (span or 1.0)],
        height=440,
        margin={"t": 60, "b": 110},
        annotations=[
            {
                "text": (
                    "Metrics have different scales — read exact values in the "
                    "table. A missing bar labelled UNDEFINED means the metric "
                    "is not defined for these predictions; it is never plotted "
                    "as 0."
                ),
                "xref": "paper",
                "yref": "paper",
                "x": 0.0,
                "y": -0.28,
                "showarrow": False,
                "align": "left",
                "font": {"size": 11, "color": _GREY},
            }
        ],
    )
    fig.update_xaxes(tickangle=-30)
    for label, status in undefined:
        fig.add_annotation(
            x=label,
            y=0,
            text=status,
            showarrow=False,
            yshift=10,
            font={"size": 10, "color": _RED},
        )
    return fig


def per_condition_figure(report_dict: Mapping[str, Any]) -> go.Figure:
    """Grouped per-condition signal F1 and background FPR bars.

    Both metrics live on [0, 1], so they share an axis honestly.
    UNDEFINED cells are gaps. Returns an annotated empty figure when
    the report carries no per-condition data.
    """
    cells = report_dict.get("metrics_by_context_condition") or []
    if not cells:
        return _empty_figure(
            "Per-condition signal F1 and background FPR",
            "No per-condition metrics in this report.",
        )
    labels = [
        f"{cell.get('context_id', '')} · {cell.get('condition_id', '')}" for cell in cells
    ]

    def _series(metric_name: str) -> list[float | None]:
        return [
            _metric_value((cell.get("metrics") or {}).get(metric_name)) for cell in cells
        ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=_series("signal_f1"),
            name="Signal F1",
            marker={"color": _BLUE},
            hovertemplate="%{x}<br>Signal F1: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=_series("background_fpr"),
            name="Background FPR",
            marker={"color": _RED},
            hovertemplate="%{x}<br>Background FPR: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        template=_TEMPLATE,
        title="Per-condition signal F1 and background FPR (gaps = UNDEFINED)",
        yaxis_title="value",
        yaxis_range=[0, 1.05],
        barmode="group",
        height=460,
        margin={"t": 60, "b": 130},
        legend={"orientation": "h", "y": -0.32},
    )
    fig.update_xaxes(tickangle=-40)
    return fig


# --- Run/prediction helpers (audit-side) --------------------------------------


def _targets(run: Any) -> list[Any]:
    targets = getattr(run, "targets", None)
    if targets is None and isinstance(run, Mapping):
        targets = run.get("targets")
    if targets is None:
        raise ValueError("run.targets is required to build audit-side figures")
    return list(targets)


def _target_field(target: Any, name: str) -> str:
    if isinstance(target, Mapping):
        return str(target.get(name, ""))
    return str(getattr(target, name, ""))


def _split_value(target: Any) -> str:
    split = target.get("split") if isinstance(target, Mapping) else getattr(target, "split", "")
    return str(getattr(split, "value", split))


def _oracle_array(run: Any, key: str) -> np.ndarray:
    oracle = getattr(run, "oracle", None)
    if oracle is None and isinstance(run, Mapping):
        oracle = run.get("oracle")
    if oracle is None:
        raise ValueError(f"run carries no oracle truth; cannot read {key!r}")
    if isinstance(oracle, Mapping):
        if key not in oracle:
            raise ValueError(f"oracle truth is missing {key!r}")
        return np.asarray(oracle[key])
    value = getattr(oracle, key, None)
    if value is None:
        raise ValueError(f"oracle truth is missing {key!r}")
    return np.asarray(value)


def _gene_ids(run: Any, n_genes: int) -> list[str]:
    manifest = getattr(run, "manifest", None)
    gene_ids = getattr(manifest, "gene_ids", None)
    if gene_ids is not None and len(gene_ids) == n_genes:
        return [str(g) for g in gene_ids]
    return [f"G{i + 1:04d}" for i in range(n_genes)]


def _pred_delta(run: Any, pred: Any) -> tuple[np.ndarray, list[Any]]:
    """Matched-control predicted deltas (BOOK section 7.3)."""
    targets = _targets(run)
    arr = np.asarray(pred, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(targets):
        raise ValueError(
            f"pred must be a [T, G] array aligned to run.targets "
            f"({len(targets)} rows); got shape {arr.shape}"
        )
    ctrl_row: dict[str, int] = {}
    for i, target in enumerate(targets):
        if _target_field(target, "condition_id") == "CTRL":
            ctrl_row[_target_field(target, "context_id")] = i
    delta = np.array(arr, copy=True)
    for i, target in enumerate(targets):
        context = _target_field(target, "context_id")
        if context not in ctrl_row:
            raise ValueError(f"run has no CTRL target for context {context!r}")
        delta[i] = arr[i] - arr[ctrl_row[context]]
    return delta, targets


def delta_scatter_figure(run: Any, pred: Any) -> go.Figure:
    """True vs predicted delta on signal genes (audit-side only).

    One point per (target, signal gene); held-out OOD targets are
    highlighted in orange against seen EVAL targets in blue. The
    dashed diagonal is perfect agreement. Uses oracle truth, so the
    title carries the audit-side label.
    """
    pred_delta, targets = _pred_delta(run, pred)
    true_delta = np.asarray(_oracle_array(run, "true_delta"), dtype=np.float64)
    signal_mask = np.asarray(_oracle_array(run, "signal_mask"), dtype=bool)
    if true_delta.shape != pred_delta.shape or signal_mask.shape != pred_delta.shape:
        raise ValueError("oracle arrays do not match the prediction shape")
    gene_ids = _gene_ids(run, pred_delta.shape[1])

    fig = go.Figure()
    any_points = False
    for is_ood, name, colour, size in (
        (False, "Seen (EVAL) targets", _BLUE, 6),
        (True, "Held-out OOD targets", _ORANGE, 8),
    ):
        xs: list[float] = []
        ys: list[float] = []
        hover: list[str] = []
        for i, target in enumerate(targets):
            if _target_field(target, "condition_id") == "CTRL":
                continue
            if _split_value(target).startswith("OOD") is not is_ood:
                continue
            genes = np.flatnonzero(signal_mask[i])
            xs.extend(true_delta[i, genes].tolist())
            ys.extend(pred_delta[i, genes].tolist())
            hover.extend(
                f"{_target_field(target, 'context_id')} · "
                f"{_target_field(target, 'condition_id')} · {gene_ids[g]}"
                for g in genes
            )
        if xs:
            any_points = True
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="markers",
                    name=name,
                    marker={"color": colour, "size": size, "opacity": 0.75},
                    text=hover,
                    hovertemplate=(
                        "%{text}<br>true delta: %{x:.3f}<br>"
                        "predicted delta: %{y:.3f}<extra></extra>"
                    ),
                )
            )

    if any_points:
        lo = float(min(true_delta[signal_mask].min(), pred_delta[signal_mask].min(), 0.0))
        hi = float(max(true_delta[signal_mask].max(), pred_delta[signal_mask].max(), 0.0))
        pad = 0.05 * (hi - lo or 1.0)
        fig.add_trace(
            go.Scatter(
                x=[lo - pad, hi + pad],
                y=[lo - pad, hi + pad],
                mode="lines",
                name="Perfect agreement (y = x)",
                line={"color": _GREY, "dash": "dash", "width": 1},
                hoverinfo="skip",
            )
        )
        fig.update_xaxes(range=[lo - pad, hi + pad])
        fig.update_yaxes(range=[lo - pad, hi + pad], scaleanchor="x", scaleratio=1)
    else:
        fig.add_annotation(
            text="No signal-gene points to plot.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 13, "color": _GREY},
        )
    fig.update_layout(
        template=_TEMPLATE,
        title=(
            "True vs predicted perturbation delta (signal genes) — "
            "audit-side only: uses oracle truth"
        ),
        xaxis_title="true delta (oracle)",
        yaxis_title="predicted delta",
        height=520,
        legend={"orientation": "h", "y": -0.14},
    )
    return fig


def delta_heatmap_figures(run: Any, pred: Any) -> tuple[go.Figure, go.Figure]:
    """True and predicted delta heatmaps on one shared colour scale.

    Rows are non-CTRL targets, columns are genes. Both figures use
    the same symmetric ``[zmin, zmax]`` (BOOK section 6.3). The true
    heatmap is audit-side only (oracle truth).
    """
    pred_delta, targets = _pred_delta(run, pred)
    true_delta = np.asarray(_oracle_array(run, "true_delta"), dtype=np.float64)
    if true_delta.shape != pred_delta.shape:
        raise ValueError("oracle arrays do not match the prediction shape")
    gene_ids = _gene_ids(run, pred_delta.shape[1])
    rows = [
        i
        for i, target in enumerate(targets)
        if _target_field(target, "condition_id") != "CTRL"
    ]
    row_labels = [
        f"{_target_field(targets[i], 'context_id')} · "
        f"{_target_field(targets[i], 'condition_id')}"
        for i in rows
    ]
    zmax = float(max(np.abs(true_delta[rows]).max(), np.abs(pred_delta[rows]).max()))
    if not np.isfinite(zmax) or zmax == 0.0:
        zmax = 1.0
    tick_step = max(1, len(gene_ids) // 10)
    tickvals = list(range(0, len(gene_ids), tick_step))
    ticktext = [gene_ids[i] for i in tickvals]

    def _heatmap(z: np.ndarray, title: str) -> go.Figure:
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=list(range(len(gene_ids))),
                y=row_labels,
                zmin=-zmax,
                zmax=zmax,
                zmid=0.0,
                colorscale="RdBu",
                reversescale=True,
                colorbar={"title": "delta"},
                hovertemplate=(
                    "%{y}<br>gene index: %{x}<br>delta: %{z:.3f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            template=_TEMPLATE,
            title=title,
            xaxis_title="gene",
            height=480,
            margin={"t": 60, "l": 170},
        )
        fig.update_xaxes(tickvals=tickvals, ticktext=ticktext)
        return fig

    true_fig = _heatmap(
        true_delta[rows],
        "True perturbation delta by target × gene — audit-side only (oracle truth)",
    )
    pred_fig = _heatmap(
        pred_delta[rows],
        "Predicted perturbation delta by target × gene (same colour scale)",
    )
    return true_fig, pred_fig


def leakage_histogram_figure(run: Any, pred: Any) -> go.Figure:
    """Distribution of predicted deltas on invariant genes.

    Audit-side only (uses the oracle invariant mask). Vertical lines
    mark ±tau_pred: invariant-gene deltas beyond them count as
    background false positives (BOOK section 7.4).
    """
    pred_delta, targets = _pred_delta(run, pred)
    invariant_mask = np.asarray(_oracle_array(run, "invariant_mask"), dtype=bool)
    if invariant_mask.shape != pred_delta.shape:
        raise ValueError("oracle arrays do not match the prediction shape")
    manifest = getattr(run, "manifest", None)
    thresholds = getattr(manifest, "thresholds", None)
    tau = float(getattr(thresholds, "tau_pred", 0.25))

    values: list[float] = []
    for i, target in enumerate(targets):
        if _target_field(target, "condition_id") == "CTRL":
            continue
        values.extend(pred_delta[i, invariant_mask[i]].tolist())

    fig = go.Figure(
        go.Histogram(
            x=values,
            nbinsx=40,
            marker={"color": _RED, "opacity": 0.75},
            name="Invariant-gene predicted deltas",
            hovertemplate="predicted delta: %{x:.3f}<br>count: %{y}<extra></extra>",
        )
    )
    for x_value, label in ((-tau, f"−tau ({tau:g})"), (tau, f"+tau ({tau:g})")):
        fig.add_vline(
            x=x_value,
            line={"color": _GREY, "dash": "dash", "width": 1},
            annotation_text=label,
            annotation_position="top",
        )
    fig.update_layout(
        template=_TEMPLATE,
        title=(
            "Predicted delta on invariant (background) genes — "
            "audit-side only (oracle invariant mask)"
        ),
        xaxis_title="predicted delta",
        yaxis_title="gene-target count",
        height=420,
        margin={"t": 60},
        showlegend=False,
    )
    return fig
