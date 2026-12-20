"""PerturbationSplit Streamlit audit UI (T009).

Run locally with::

    streamlit run app.py

Single-page, local-only app: no external network resources beyond
Streamlit's own serving (no CDN links, no external images or fonts in
anything rendered here). All workflow logic lives in
``perturbationsplit.ui.state`` and all figures in
``perturbationsplit.ui.charts``; this file only wires widgets to
those pure functions and renders their outputs. Audit-side views
that use oracle truth are labelled as such wherever they appear.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Allow `streamlit run app.py` from a bare checkout (no install):
# prefer the src/ layout next to this file when it exists.
_SRC = Path(__file__).resolve().parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
import streamlit as st

from perturbationsplit.core.types import DEFAULT_SEED
from perturbationsplit.ui import charts
from perturbationsplit.ui import state as ui_state

_PRESETS = list(ui_state.PRESET_DESCRIPTIONS)
_BASELINES = list(ui_state.BASELINE_DESCRIPTIONS)

_MIME_TYPES = {
    ".csv": "text/csv",
    ".json": "application/json",
    ".html": "text/html",
    ".zip": "application/zip",
}

_SPLIT_LABELS = {
    "n_targets": "Prediction targets",
    "n_train_conditions": "Train conditions",
    "n_eval_targets": "EVAL targets (seen singles + CTRL)",
    "n_ood_additive": "Additive OOD targets",
    "n_ood_interaction": "Interaction OOD targets",
}


# --- Session-state workflow ----------------------------------------------------


def _get_run(preset: str, seed: int) -> Any:
    """Generated runs, cached in session state keyed by (preset, seed)."""
    cache: dict[tuple[str, int], Any] = st.session_state.setdefault("run_cache", {})
    key = (preset, int(seed))
    if key not in cache:
        cache[key] = ui_state.make_run(preset, int(seed))
    return cache[key]


def _activate_run(preset: str, seed: int) -> None:
    try:
        run = _get_run(preset, seed)
    except Exception as exc:  # e.g. an out-of-range seed: report, never crash
        st.error(f"Could not generate run: {exc}")
        if "run" not in st.session_state:
            st.session_state["run"] = _get_run("background_dominant", DEFAULT_SEED)
            st.session_state["run_key"] = ("background_dominant", DEFAULT_SEED)
        return
    st.session_state["run"] = run
    st.session_state["run_key"] = (preset, int(seed))
    # A new run invalidates any audit computed against the old one.
    for key in ("pred", "report", "artifacts", "model_name"):
        st.session_state.pop(key, None)


def _store_audit(pred: Any, report: dict[str, Any], model_name: str) -> None:
    run = st.session_state["run"]
    st.session_state["pred"] = pred
    st.session_state["report"] = report
    st.session_state["model_name"] = model_name
    st.session_state["artifacts"] = ui_state.export_artifacts(run, pred, model_name)


def _audit_baseline(baseline_name: str) -> None:
    try:
        pred, report = ui_state.run_baseline_audit(st.session_state["run"], baseline_name)
        _store_audit(pred, report, baseline_name)
    except Exception as exc:  # never crash the app on an audit failure
        st.error(f"Baseline audit failed: {exc}")


def _audit_upload(uploaded: Any) -> None:
    if uploaded is None:
        st.error("Choose a predictions.csv file first, then click "
                 "“Audit uploaded predictions”.")
        return
    pred, result = ui_state.audit_uploaded_predictions(
        st.session_state["run"], uploaded.getvalue()
    )
    if pred is None:
        # Fail closed: show the reader's message, keep prior results.
        st.error(f"Upload rejected: {result}")
        return
    try:
        _store_audit(pred, result, ui_state.UPLOADED_MODEL_NAME)
    except Exception as exc:  # never crash the app on an audit failure
        st.error(f"Upload audit failed: {exc}")
        return
    st.success("Uploaded predictions audited.")


# --- Rendering helpers -----------------------------------------------------------


def _metric_text(report: dict[str, Any], name: str) -> str:
    return ui_state.format_metric((report.get("aggregate_metrics") or {}).get(name))


def _render_run_summary(run: Any, sidebar_key: tuple[str, int]) -> None:
    summary = ui_state.run_summary(run)
    st.subheader("Run summary")
    cols = st.columns(4)
    cols[0].metric("Preset", str(summary["preset"]))
    cols[1].metric("Seed", str(summary["seed"]))
    cols[2].metric("Prediction targets", str(summary["n_targets"]))
    cols[3].metric("Train cells", str(summary["n_train_cells"]))
    st.caption(
        f"Run ID: {summary['run_id']} · {summary['n_genes']} genes · "
        f"{summary['n_contexts']} contexts · expression scale: "
        f"{summary['expression_scale']} · predicted-support threshold "
        f"tau_pred = {summary['tau_pred']:g} (frozen in the run manifest)."
    )
    split_rows = [
        {"Split": _SPLIT_LABELS.get(k, k), "Count": v}
        for k, v in summary["split_summary"].items()
    ]
    st.dataframe(pd.DataFrame(split_rows), hide_index=True)
    if summary["split_ok"]:
        st.success(
            "Split validation: OK — held-out combinations are absent from "
            "training and the split summary is internally consistent."
        )
    else:
        st.error("Split validation: FAILED — do not trust audits of this run.")
        for problem in summary["split_failed_checks"]:
            st.markdown(f"- {problem}")
    if summary["interaction_unidentifiable_targets"]:
        st.info(
            "Interaction targets marked INTERACTION_UNIDENTIFIABLE (their "
            "interaction term cannot be inferred from training data, so "
            "they are not counted as model failures): "
            + ", ".join(summary["interaction_unidentifiable_targets"])
        )
    if tuple(sidebar_key) != tuple(st.session_state["run_key"]):
        st.info(
            "The sidebar selection differs from the current run. Click "
            "“Generate run” to apply it; audits below use the current run."
        )


def _render_flags(report: dict[str, Any]) -> None:
    flags = report.get("failure_flags") or []
    if flags:
        st.markdown("Failure flags: " + ", ".join(str(f) for f in flags))
        for flag in flags:
            explanation = ui_state.FLAG_EXPLANATIONS.get(str(flag), "")
            st.warning(f"**{flag}** — {explanation}")
    else:
        st.success("No failure flags: no locked failure witness triggered.")
    for warning in report.get("warnings") or []:
        st.markdown(f"- Warning: {warning}")


def _ood_rows(run: Any, report: dict[str, Any]) -> list[dict[str, str]]:
    split_by_target = {
        (t.context_id, t.condition_id): str(getattr(t.split, "value", t.split))
        for t in run.targets
    }
    rows: list[dict[str, str]] = []
    for cell in report.get("metrics_by_context_condition") or []:
        key = (str(cell.get("context_id", "")), str(cell.get("condition_id", "")))
        split = split_by_target.get(key, "")
        metrics = cell.get("metrics") or {}
        if not split.startswith("OOD") and "ood_pearson_r" not in metrics:
            continue
        rows.append(
            {
                "Context": key[0],
                "Condition": key[1],
                "Split": split,
                "Cell status": str(cell.get("status", "")),
                "OOD Pearson r": (
                    ui_state.format_metric(metrics["ood_pearson_r"])
                    if "ood_pearson_r" in metrics
                    else "—"
                ),
                "Signal F1": ui_state.format_metric(metrics.get("signal_f1")),
                "Delta RMSE": ui_state.format_metric(metrics.get("delta_rmse")),
            }
        )
    return rows


def _failure_rows(report: dict[str, Any], limit: int = 10) -> list[dict[str, str]]:
    def _rmse(cell: dict[str, Any]) -> float:
        metric = (cell.get("metrics") or {}).get("delta_rmse") or {}
        value = metric.get("value")
        return float(value) if metric.get("status") == "OK" and value is not None else -1.0

    cells = sorted(
        report.get("metrics_by_context_condition") or [], key=_rmse, reverse=True
    )
    rows: list[dict[str, str]] = []
    for cell in cells[:limit]:
        metrics = cell.get("metrics") or {}
        rows.append(
            {
                "Context": str(cell.get("context_id", "")),
                "Condition": str(cell.get("condition_id", "")),
                "Delta RMSE": ui_state.format_metric(metrics.get("delta_rmse")),
                "Signal F1": ui_state.format_metric(metrics.get("signal_f1")),
                "Sign accuracy": ui_state.format_metric(metrics.get("sign_accuracy")),
                "Background FPR": ui_state.format_metric(metrics.get("background_fpr")),
            }
        )
    return rows


def _render_results(run: Any, report: dict[str, Any]) -> None:
    pred = st.session_state["pred"]
    st.subheader(f"Audit results — {report.get('model_label', '')}")
    st.caption(
        f"Report status: {report.get('status', '')} · input SHA-256: "
        f"{report.get('input_sha256', '')} · aggregate metrics are pooled "
        "(micro) over all gene-target cells."
    )
    kpis = st.columns(4)
    kpis[0].metric("Raw expression R²", _metric_text(report, "raw_expression_r2"))
    kpis[1].metric("Signal F1", _metric_text(report, "signal_f1"))
    kpis[2].metric("Background FPR", _metric_text(report, "background_fpr"))
    kpis[3].metric("Additive OOD Pearson r", _metric_text(report, "ood_additive_pearson_r"))
    _render_flags(report)

    overview, signal_tab, leakage_tab, ood_tab, failure_tab = st.tabs(
        ["Overview", "Signal split", "Background leakage", "OOD combinations", "Failure cases"]
    )
    with overview:
        st.dataframe(pd.DataFrame(ui_state.aggregate_rows(report)), hide_index=True)
        st.plotly_chart(charts.metric_bar_figure(report))
        with st.expander("Per-context / per-condition metrics"):
            st.dataframe(pd.DataFrame(ui_state.per_condition_rows(report)), hide_index=True)
    with signal_tab:
        st.markdown(
            "Each point is one truly-changed gene in one condition: the true "
            "effect (oracle) against the predicted effect. Points on the "
            "dashed diagonal are perfect; points on the horizontal axis are "
            "effects the model missed. This view uses oracle truth and is "
            "for the auditor only."
        )
        st.plotly_chart(charts.delta_scatter_figure(run, pred))
        true_fig, pred_fig = charts.delta_heatmap_figures(run, pred)
        st.plotly_chart(true_fig)
        st.plotly_chart(pred_fig)
    with leakage_tab:
        st.markdown(
            "Predicted effects on genes the perturbation does **not** change "
            "should be near zero. Mass beyond the ±tau lines is background "
            "leaking into the predicted effects; the background FPR counts "
            "exactly those genes, and the BLR compares their total predicted "
            "change with the change predicted on truly-changed genes."
        )
        st.plotly_chart(charts.leakage_histogram_figure(run, pred))
        st.plotly_chart(charts.per_condition_figure(report))
    with ood_tab:
        st.markdown(
            "**Additive OOD** combinations have a learnable answer: their "
            "true effect is the sum of the single effects seen in training, "
            "so a low Pearson r there is a real composition failure. "
            "**Interaction OOD** combinations carry an extra interaction "
            "term that no training information can reveal; they are marked "
            "INTERACTION_UNIDENTIFIABLE and are never counted as model "
            "failures."
        )
        rows = _ood_rows(run, report)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("This run has no held-out OOD targets.")
        st.markdown(
            "The Signal split scatter highlights held-out OOD targets in "
            "orange against seen targets in blue."
        )
    with failure_tab:
        st.markdown("Failure flags and what they mean:")
        _render_flags(report)
        st.markdown("Conditions with the largest delta error (worst first):")
        st.dataframe(pd.DataFrame(_failure_rows(report)), hide_index=True)


def _render_how_to_read() -> None:
    with st.expander("How to read this"):
        st.markdown(
            """
**Background vs signal.** Every synthetic cell's expression is built from a
*background* part (gene baselines plus cell-context structure that is present
whether or not a perturbation is applied) and a *signal* part (the change the
perturbation actually causes). A model's predicted effect for a condition is
its predicted mean minus its predicted control mean in the same context, so
the background cancels and only the claimed effect remains.

**Why raw R² can mislead.** Raw expression R² measures how well the predicted
expression levels match overall. Because the background is usually much larger
than the perturbation effect, a model that predicts "nothing changes" can
still score R² above 0.90. That is the baseline-only trap: high R² with
signal F1 near 0 means the model learned the background, not the perturbation.

**Signal F1.** Of the genes truly changed by a perturbation, how many does
the model call changed (predicted effect at least tau_pred = 0.25 in size),
and of the genes it calls changed, how many truly are? F1 balances the two;
1 is perfect, 0 means it found none of the real changes.

**Background FPR and BLR.** The false positive rate (FPR) is the share of
*unchanged* genes the model wrongly calls changed. The background leakage
ratio (BLR) compares the total predicted change on unchanged genes with the
total predicted change on truly changed genes; a BLR near or above 1 means
most of what the model calls "effect" is background noise.

**Delta RMSE and sign accuracy.** Delta RMSE is the typical size of the error
in the predicted effect. Sign accuracy is the share of truly changed genes
whose predicted effect points in the correct direction.

**Additive vs interaction OOD.** Held-out combinations come in two kinds.
Additive combinations have a true effect equal to the sum of the single
effects seen in training, so a good model can compose them; their Pearson r
is a fair test. Interaction combinations add an extra term that appears
nowhere in the training data, so no model could infer it; those cells are
labelled INTERACTION_UNIDENTIFIABLE and excluded from failure judgement.

**UNDEFINED is not zero.** Some metrics cannot be computed for some
predictions — for example, precision is undefined when a model predicts no
changes at all, and an OOD correlation needs at least 5 signal genes with
variation on both sides. UNDEFINED is shown as a missing bar labelled
UNDEFINED, never as 0, and it is never a pass.
"""
        )


def _render_limitations() -> None:
    st.subheader("Limitations")
    st.markdown(
        """
This is a **synthetic audit**: every run is generated from a known mathematical
model, and passing it only shows that predictions recover that model's
perturbation signal under these conditions. It does not establish real
biological validity, and the synthetic background/signal split is a modelling
assumption, not a measurement of real cells.

Interaction OOD targets are **unidentifiable by construction** in the
interaction preset: their interaction term is deliberately absent from all
training information, so the audit reports them as
INTERACTION_UNIDENTIFIABLE rather than scoring models on them.

The failure mode this bench isolates is not hypothetical: on real data,
shared background/systematic variation has been shown to inflate
perturbation-prediction scores — see Systema (Nature Biotechnology,
DOI 10.1038/s41587-025-02777-8) and AmbiModBench (arXiv:2609.32527).
Those studies motivate the audit; they do not validate this synthetic
generator, and synthetic results should not be quoted as real-data evidence.
"""
    )


def _render_downloads() -> None:
    st.divider()
    st.header("Downloads")
    artifacts: dict[str, bytes] | None = st.session_state.get("artifacts")
    if not artifacts:
        st.caption("Run an audit to enable downloads.")
        return
    for filename, data in artifacts.items():
        mime = _MIME_TYPES.get(Path(filename).suffix, "application/octet-stream")
        if filename == ui_state.ORACLE_BUNDLE_FILENAME:
            st.warning(
                "The run bundle below contains oracle truth "
                "(oracle_truth.npz). Audit-side only — never give it to a "
                "model being audited."
            )
            label = f"Download {filename} (audit-side only)"
        elif filename == "model_input.zip":
            label = "Download model_input.zip (blind, oracle-free)"
        else:
            label = f"Download {filename}"
        st.download_button(
            label,
            data=data,
            file_name=filename,
            mime=mime,
            key=f"download_{filename}",
        )


# --- App -------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(page_title="PerturbationSplit audit", layout="wide")
    st.title("PerturbationSplit — perturbation-signal audit")
    st.caption(
        "Synthetic-data audit bench: separates background expression fit from "
        "true perturbation-effect recovery. Views that use oracle truth are "
        "labelled audit-side only."
    )

    with st.sidebar:
        st.header("Experiment")
        preset = st.selectbox(
            "Synthetic scenario (preset)",
            options=_PRESETS,
            index=_PRESETS.index("background_dominant"),
            key="preset_select",
        )
        st.caption(ui_state.PRESET_DESCRIPTIONS[preset])
        seed = st.number_input(
            "Seed",
            min_value=0,
            value=DEFAULT_SEED,
            step=1,
            key="seed_input",
        )
        generate_clicked = st.button("Generate run", key="generate_button")

        st.divider()
        st.header("Audit a model")
        baseline = st.selectbox(
            "Built-in baseline",
            options=_BASELINES,
            index=_BASELINES.index("baseline_only"),
            key="baseline_select",
        )
        st.caption(ui_state.BASELINE_DESCRIPTIONS[baseline])
        audit_baseline_clicked = st.button("Audit baseline", key="audit_baseline_button")

        uploaded = st.file_uploader(
            "…or upload predictions.csv",
            type=["csv"],
            key="upload_input",
            help=(
                "Long format with columns context_id, condition_id, gene_id, "
                "pred_mean — every target and gene of the current run, "
                "including CTRL."
            ),
        )
        audit_upload_clicked = st.button(
            "Audit uploaded predictions", key="audit_upload_button"
        )

        if "run" not in st.session_state:
            _activate_run(preset, int(seed))
        if generate_clicked:
            _activate_run(preset, int(seed))
        if audit_baseline_clicked:
            _audit_baseline(baseline)
        if audit_upload_clicked:
            _audit_upload(uploaded)
        _render_downloads()

    run = st.session_state["run"]
    _render_run_summary(run, (preset, int(seed)))

    report = st.session_state.get("report")
    if report is None:
        st.info(
            "No audit yet. Audit a built-in baseline from the sidebar, or "
            "download model_input.zip after an audit, run your own model on "
            "it, and upload its predictions.csv. Start with baseline_only on "
            "background_dominant to see the trap this bench exists to catch: "
            "raw R² above 0.90 with signal F1 of 0."
        )
    else:
        _render_results(run, report)

    _render_how_to_read()
    _render_limitations()


if __name__ == "__main__":
    main()
