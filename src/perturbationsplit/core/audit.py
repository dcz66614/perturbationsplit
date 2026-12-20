"""Failure classification and whole-run evaluation (P058-T005).

Implements the ADR-12 failure triggers on top of the production
metrics in ``perturbationsplit.core.metrics``:

* ``BACKGROUND_DOMINATED``: aggregate raw R2 >= 0.90 and aggregate
  signal F1 <= 0.05 (BOOK 8 baseline-only witness);
* ``PERTURBATION_SIGNAL_MISSED``: aggregate signal F1 <= 0.05;
* ``BACKGROUND_LEAKAGE``: aggregate background FPR > 0.05 (BOOK 8);
* ``SIGN_FLIP``: any cell with >= 5 S genes whose predicted delta
  clears ``tau_pred`` and whose sign accuracy among those supported
  genes is < 0.5 (ADR-12A; an all-zero prediction has no direction
  and never fires it);
* ``OOD_FAIL``: additive OOD macro Pearson ``r`` defined and < 0.90.

Aggregate triggers read the pooled primary basis (ADR-5/6). A trigger
whose input metric is UNDEFINED never fires: UNDEFINED is not
evidence of failure or success. Interaction combinations with
``learnable_interaction=False`` are INTERACTION_UNIDENTIFIABLE and
excluded from OOD_FAIL (ADR-13); they never enter the OOD macro
mean, so an interaction-only run has an UNDEFINED OOD aggregate and
cannot raise OOD_FAIL.

``evaluate_run`` wires alignment, matched-control deltas (BOOK 7.3),
cell metrics, aggregation and classification into one structured
``EvaluationResult`` that the report layer (T008) can serialize via
``to_dict()``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from perturbationsplit.core.metrics import (
    AggregateResult,
    CellMetricBundle,
    _as_float_array,
    _as_mask_array,
    _check_same_shape,
    _delta_from_aligned,
    _target_keys,
    aggregate_cell_metrics,
    align_pred_means,
    compute_cell_metrics,
    support_union,
)
from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    AggregateMetrics,
    ContextConditionMetrics,
    FailureFlag,
    MetricStatus,
    SplitKind,
    Thresholds,
)

__all__ = [
    "SIGN_FLIP_MIN_SUPPORT",
    "SIGN_FLIP_SIGN_ACCURACY_MAX",
    "FailureClassification",
    "EvaluationResult",
    "classify_failures",
    "evaluate_run",
]

# ADR-12/12A literals without dedicated Thresholds fields.
SIGN_FLIP_MIN_SUPPORT = 5  # ADR-12A: supported S genes (|pred_delta| >= tau_pred) >= 5
SIGN_FLIP_SIGN_ACCURACY_MAX = 0.5  # ADR-12A: sign accuracy among supported genes < 0.5


@dataclass(frozen=True)
class FailureClassification:
    """Triggered failure flags with per-flag evidence (ADR-12).

    ``flags`` is in ``FailureFlag`` definition order. ``evidence``
    maps each triggered flag to a JSON-safe dict naming the values
    (and, for cell-level triggers, the cells) that fired it, so the
    report layer can explain every flag without recomputing.
    """

    flags: tuple[FailureFlag, ...]
    evidence: dict[FailureFlag, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_flags": [flag.value for flag in self.flags],
            "failure_evidence": {
                flag.value: evidence for flag, evidence in self.evidence.items()
            },
        }


def _defined_value(result: Any) -> float | None:
    return float(result.value) if result.status is MetricStatus.OK else None


def classify_failures(
    cell_metrics: Sequence[CellMetricBundle],
    aggregate: AggregateResult | AggregateMetrics,
    thresholds: Thresholds,
) -> FailureClassification:
    """Classify run failures per ADR-12 as revised by ADR-12A.

    ``cell_metrics`` are the per-cell bundles from
    ``metrics.compute_cell_metrics`` (their supported-prediction
    statistics drive the cell-level SIGN_FLIP trigger). ``aggregate`` is the pooled
    aggregate (``AggregateResult`` preferred; a bare
    ``AggregateMetrics`` is accepted, with OOD ``n_defined``
    evidence then reported as unknown). ``thresholds`` supplies the
    frozen BOOK 8 cutoffs. Returns the triggered flags plus
    per-flag evidence.
    """
    if not isinstance(thresholds, Thresholds):
        raise ValueError("thresholds must be a Thresholds instance")
    bundles = list(cell_metrics)
    for bundle in bundles:
        if not isinstance(bundle, CellMetricBundle):
            raise ValueError("cell_metrics must be CellMetricBundle values")
    if isinstance(aggregate, AggregateResult):
        pooled = aggregate.pooled
        ood_n_defined: int | None = aggregate.ood_n_defined
        ood_n_total: int | None = aggregate.ood_n_total
    elif isinstance(aggregate, AggregateMetrics):
        pooled = aggregate
        ood_n_defined = None
        ood_n_total = None
    else:
        raise ValueError("aggregate must be an AggregateResult or AggregateMetrics")

    r2 = _defined_value(pooled.raw_expression_r2)
    f1 = _defined_value(pooled.signal_f1)
    fpr = _defined_value(pooled.background_fpr)
    ood_r = _defined_value(pooled.ood_additive_pearson_r)

    evidence: dict[FailureFlag, dict[str, Any]] = {}

    # BACKGROUND_DOMINATED (ADR-12): high raw fit, no signal recovery.
    if (
        r2 is not None
        and f1 is not None
        and r2 >= thresholds.baseline_only_r2_min
        and f1 <= thresholds.baseline_only_f1_max
    ):
        evidence[FailureFlag.BACKGROUND_DOMINATED] = {
            "level": "aggregate",
            "raw_expression_r2": r2,
            "signal_f1": f1,
            "raw_expression_r2_min": thresholds.baseline_only_r2_min,
            "signal_f1_max": thresholds.baseline_only_f1_max,
        }

    # PERTURBATION_SIGNAL_MISSED (ADR-12): aggregate signal F1 at floor.
    if f1 is not None and f1 <= thresholds.baseline_only_f1_max:
        evidence[FailureFlag.PERTURBATION_SIGNAL_MISSED] = {
            "level": "aggregate",
            "signal_f1": f1,
            "signal_f1_max": thresholds.baseline_only_f1_max,
        }

    # BACKGROUND_LEAKAGE (ADR-12): aggregate FPR above the BOOK 8 cap.
    if fpr is not None and fpr > thresholds.background_fpr_max:
        leaking_cells = [
            {
                "context_id": bundle.context_id,
                "condition_id": bundle.condition_id,
                "background_fpr": float(bundle.metrics["background_fpr"].value),  # type: ignore[arg-type]
            }
            for bundle in bundles
            if bundle.metrics["background_fpr"].status is MetricStatus.OK
            and float(bundle.metrics["background_fpr"].value)  # type: ignore[arg-type]
            > thresholds.background_fpr_max
        ]
        evidence[FailureFlag.BACKGROUND_LEAKAGE] = {
            "level": "aggregate",
            "background_fpr": fpr,
            "background_fpr_max": thresholds.background_fpr_max,
            "cells_above_threshold": leaking_cells,
        }

    # SIGN_FLIP (ADR-12A): a cell flips only when at least
    # SIGN_FLIP_MIN_SUPPORT S genes carry a supported prediction
    # (|pred_delta| >= tau_pred) and the majority of those supported
    # predictions point the wrong way. Baseline-only predictions
    # (pred delta all zero) have no supported genes and never fire,
    # even though their sign_accuracy metric is 0 (ADR-3 unchanged).
    flip_cells: list[dict[str, Any]] = []
    for bundle in bundles:
        n_supported = bundle.n_supported_pred
        if n_supported < SIGN_FLIP_MIN_SUPPORT:
            continue
        supported_accuracy = bundle.supported_sign_correct / n_supported
        if supported_accuracy >= SIGN_FLIP_SIGN_ACCURACY_MAX:
            continue
        flip_cells.append(
            {
                "context_id": bundle.context_id,
                "condition_id": bundle.condition_id,
                "support_size": bundle.support_size,
                "n_supported_pred": n_supported,
                "sign_accuracy_supported": supported_accuracy,
                "sign_accuracy": _defined_value(bundle.metrics["sign_accuracy"]),
            }
        )
    if flip_cells:
        evidence[FailureFlag.SIGN_FLIP] = {
            "level": "cell",
            "min_support": SIGN_FLIP_MIN_SUPPORT,
            "min_supported_pred": SIGN_FLIP_MIN_SUPPORT,
            "tau_pred": thresholds.tau_pred,
            "sign_accuracy_max": SIGN_FLIP_SIGN_ACCURACY_MAX,
            "cells": flip_cells,
        }

    # OOD_FAIL (ADR-12 as amended by ADR-22, T014/F2): defined
    # additive macro r below the BOOK 8 gate, OR an additive
    # combination whose predicted delta is constant (zero variance)
    # on a >= ood_min_genes union while the true delta varies there.
    # In the zero-variance case Pearson r is UNDEFINED (BOOK 7.4),
    # but a constant prediction on a varying held-out combination is
    # a genuine OOD failure, not a pass: the metric stays UNDEFINED
    # and only the flag records the failure mode. The trigger does
    # not fire when the true delta is also constant on the union or
    # the union has fewer than ood_min_genes genes (genuinely
    # undefined), and INTERACTION_UNIDENTIFIABLE cells never fire it
    # (ADR-13; their metric status is not UNDEFINED).
    zero_variance_cells = [
        {
            "context_id": bundle.context_id,
            "condition_id": bundle.condition_id,
            "ood_union_size": bundle.ood_union_size,
            "ood_pearson_status": bundle.metrics["ood_pearson_r"].status.value,
        }
        for bundle in bundles
        if "ood_pearson_r" in bundle.metrics
        and bundle.metrics["ood_pearson_r"].status is MetricStatus.UNDEFINED
        and bundle.ood_union_size is not None
        and bundle.ood_union_size >= thresholds.ood_min_genes
        and bundle.ood_pred_zero_variance
        and not bundle.ood_true_zero_variance
    ]
    defined_below_gate = ood_r is not None and ood_r < thresholds.ood_pearson_r_min
    if defined_below_gate or zero_variance_cells:
        combo_cells = [
            {
                "context_id": bundle.context_id,
                "condition_id": bundle.condition_id,
                "ood_pearson_r": _defined_value(bundle.metrics["ood_pearson_r"]),
                "ood_pearson_status": bundle.metrics["ood_pearson_r"].status.value,
                "ood_union_size": bundle.ood_union_size,
            }
            for bundle in bundles
            if "ood_pearson_r" in bundle.metrics
        ]
        triggers = []
        if defined_below_gate:
            triggers.append("defined_r_below_threshold")
        if zero_variance_cells:
            triggers.append("zero_variance_predictions")
        evidence[FailureFlag.OOD_FAIL] = {
            "level": "aggregate",
            "ood_additive_pearson_r": ood_r,
            "ood_pearson_r_min": thresholds.ood_pearson_r_min,
            "ood_n_defined": ood_n_defined,
            "ood_n_total": ood_n_total,
            "triggers": triggers,
            "zero_variance_cells": zero_variance_cells,
            "combination_cells": combo_cells,
        }

    flags = tuple(flag for flag in FailureFlag if flag in evidence)
    return FailureClassification(flags=flags, evidence=evidence)


# --- Whole-run evaluation --------------------------------------------------------


@dataclass(frozen=True)
class EvaluationResult:
    """Structured result of evaluating one run's predictions.

    Carries report-shaped cell metrics, the detailed cell bundles,
    pooled+macro aggregates, failure flags with evidence, the frozen
    thresholds and an ADR-19 split summary. ``to_dict()`` produces a
    JSON-safe structure for the report layer (T008).
    """

    cell_metrics: tuple[ContextConditionMetrics, ...]
    cell_bundles: tuple[CellMetricBundle, ...]
    aggregate: AggregateResult
    failure_flags: tuple[FailureFlag, ...]
    failure_evidence: dict[FailureFlag, dict[str, Any]]
    thresholds: Thresholds
    split_summary: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "thresholds": self.thresholds.to_dict(),
            "split_summary": dict(self.split_summary),
            "metrics_by_context_condition": [c.to_dict() for c in self.cell_metrics],
            "aggregate_metrics": self.aggregate.pooled.to_dict(),
            "aggregate": self.aggregate.to_dict(),
            "failure_flags": [flag.value for flag in self.failure_flags],
            "failure_evidence": {
                flag.value: evidence for flag, evidence in self.failure_evidence.items()
            },
        }


def _split_of(target: Any, components: tuple[str, ...]) -> SplitKind:
    """Target split: explicit when carried, else inferred (combo -> OOD_ADDITIVE)."""
    raw = target.get("split") if isinstance(target, Mapping) else getattr(target, "split", None)
    if raw is None:
        return SplitKind.OOD_ADDITIVE if len(components) >= 2 else SplitKind.EVAL
    if isinstance(raw, SplitKind):
        return raw
    try:
        return SplitKind(str(raw))
    except ValueError as exc:
        raise ValueError(f"unknown target split: {raw!r}") from exc


def _catalog_components(catalog: Any) -> dict[str, tuple[str, ...]]:
    components: dict[str, tuple[str, ...]] = {}
    if catalog is None:
        return components
    for spec in catalog:
        if isinstance(spec, Mapping):
            condition_id = spec["condition_id"]
            raw_components = spec.get("components", ())
        else:
            condition_id = spec.condition_id
            raw_components = getattr(spec, "components", ())
        components[str(condition_id)] = tuple(str(c) for c in raw_components)
    return components


def _components_of(condition_id: str, catalog: Mapping[str, tuple[str, ...]]) -> tuple[str, ...]:
    if condition_id in catalog:
        return catalog[condition_id]
    if condition_id == CONTROL_CONDITION_ID:
        return ()
    # ADR-11: combination IDs join component IDs with '+'.
    return tuple(part for part in condition_id.split("+") if part)


def _run_parts(
    run: Any, targets_override: Sequence[Any] | None
) -> tuple[Mapping[str, Any], Sequence[Any], Any, bool | None, Thresholds | None, Any]:
    """Extract (oracle, targets, catalog, learnable, thresholds, manifest)."""
    if isinstance(run, Mapping) and "true_delta" in run:
        # Bare oracle dict: targets must be supplied separately.
        if targets_override is None:
            raise ValueError(
                "evaluate_run with a bare oracle dict requires targets=... "
                "so prediction rows can be aligned"
            )
        return run, targets_override, None, None, None, None
    if isinstance(run, Mapping):
        oracle = run.get("oracle")
        if oracle is None:
            raise ValueError(
                "oracle truth required: evaluate_run cannot audit a "
                "blind run (oracle is None); load the run with its "
                "oracle (read_run(..., with_oracle=True)) first"
            )
        targets = targets_override if targets_override is not None else run["targets"]
        manifest = run.get("manifest")
        catalog = run.get("condition_catalog")
        if catalog is None and manifest is not None:
            catalog = getattr(manifest, "condition_catalog", None)
        learnable = run.get("learnable_interaction")
        if learnable is None and manifest is not None:
            learnable = getattr(manifest, "learnable_interaction", None)
        thresholds = run.get("thresholds")
        if thresholds is None and manifest is not None:
            thresholds = getattr(manifest, "thresholds", None)
        return oracle, targets, catalog, learnable, thresholds, manifest
    # GeneratedRun-like object.
    oracle = getattr(run, "oracle", None)
    if oracle is None:
        raise ValueError(
            "oracle truth required: evaluate_run cannot audit a "
            "blind run (oracle is None); load the run with its "
            "oracle (read_run(..., with_oracle=True)) first"
        )
    targets = targets_override if targets_override is not None else run.targets
    manifest = getattr(run, "manifest", None)
    catalog = getattr(manifest, "condition_catalog", None) if manifest is not None else None
    if catalog is None:
        catalog = getattr(run, "condition_catalog", None)
    learnable = getattr(run, "learnable_interaction", None)
    if learnable is None and manifest is not None:
        learnable = getattr(manifest, "learnable_interaction", None)
    thresholds = getattr(manifest, "thresholds", None) if manifest is not None else None
    return oracle, targets, catalog, learnable, thresholds, manifest


def evaluate_run(
    run: Any,
    pred_means: Mapping[tuple[str, str], Any] | Any,
    thresholds: Thresholds | None = None,
    *,
    learnable_interaction: bool | None = None,
    targets: Sequence[Any] | None = None,
) -> EvaluationResult:
    """Evaluate predicted means against a generated run's oracle truth.

    ``run`` is a ``GeneratedRun`` (or GeneratedRun-like object with
    ``oracle`` / ``targets`` / ``manifest``), a mapping with
    ``oracle`` and ``targets`` keys, or a bare oracle dict together
    with ``targets=...``. ``pred_means`` accepts the mapping or
    aligned-array forms of ``metrics.align_pred_means``.

    ``thresholds`` defaults to the run manifest's frozen thresholds.
    ``learnable_interaction`` defaults to the run's flag (ADR-13:
    False for the interaction_ood preset). Interaction combinations
    with ``learnable_interaction=False`` are marked
    INTERACTION_UNIDENTIFIABLE and excluded from OOD_FAIL.

    Structural mismatches (missing CTRL, shape mismatch, non-finite
    values, combination components without target rows) raise
    ``ValueError``; mapping them to ``INVALID_INPUT`` reports is the
    import/report layer's job (BOOK 9.3).
    """
    oracle, run_targets, catalog_raw, run_learnable, run_thresholds, manifest = _run_parts(
        run, targets
    )
    if thresholds is None:
        thresholds = run_thresholds if run_thresholds is not None else Thresholds()
    if not isinstance(thresholds, Thresholds):
        raise ValueError("thresholds must be a Thresholds instance")
    if learnable_interaction is None:
        learnable_interaction = bool(run_learnable) if run_learnable is not None else False

    keys = _target_keys(run_targets)
    n_targets = len(keys)
    index = {key: i for i, key in enumerate(keys)}
    catalog = _catalog_components(catalog_raw)

    for required in ("true_delta", "signal_mask", "target_mean"):
        if required not in oracle:
            raise ValueError(f"oracle is missing required array {required!r}")
    true_delta = _as_float_array(oracle["true_delta"], "oracle['true_delta']", 2)
    signal_mask = _as_mask_array(oracle["signal_mask"], "oracle['signal_mask']", 2)
    target_mean = _as_float_array(oracle["target_mean"], "oracle['target_mean']", 2)
    _check_same_shape("oracle['true_delta']", true_delta, "oracle['signal_mask']", signal_mask)
    _check_same_shape("oracle['true_delta']", true_delta, "oracle['target_mean']", target_mean)
    if true_delta.shape[0] != n_targets:
        raise ValueError(
            f"shape mismatch: oracle arrays have {true_delta.shape[0]} rows "
            f"but there are {n_targets} targets"
        )

    pred_aligned = align_pred_means(pred_means, run_targets)
    if pred_aligned.shape != true_delta.shape:
        raise ValueError(
            f"shape mismatch: pred_means aligned shape {pred_aligned.shape} "
            f"does not match oracle shape {true_delta.shape}"
        )
    pred_delta = _delta_from_aligned(pred_aligned, keys)

    # Per-target OOD wiring: ADR-7 unions from same-context component
    # singles; ADR-13 unidentifiability for interaction combinations.
    unions: list[np.ndarray | None] = [None] * n_targets
    iu_flags = [False] * n_targets
    splits: list[SplitKind] = []
    for i, target in enumerate(run_targets):
        context_id, condition_id = keys[i]
        components = _components_of(condition_id, catalog)
        split = _split_of(target, components)
        splits.append(split)
        if split in (SplitKind.OOD_ADDITIVE, SplitKind.OOD_INTERACTION):
            if len(components) < 2:
                raise ValueError(
                    f"OOD target {context_id!r}/{condition_id!r} has fewer than "
                    f"2 components; cannot build the ADR-7 support union"
                )
            component_masks = []
            for component in components:
                component_key = (context_id, component)
                if component_key not in index:
                    raise ValueError(
                        f"combination {condition_id!r} component {component!r} "
                        f"has no target row in context {context_id!r}; "
                        f"cannot build the ADR-7 support union"
                    )
                component_masks.append(signal_mask[index[component_key]])
            unions[i] = support_union(*component_masks)
            if split is SplitKind.OOD_INTERACTION and not learnable_interaction:
                iu_flags[i] = True

    bundles = compute_cell_metrics(
        targets=run_targets,
        true_delta=true_delta,
        pred_delta=pred_delta,
        signal_mask=signal_mask,
        oracle_target_mean=target_mean,
        pred_target_mean=pred_aligned,
        thresholds=thresholds,
        ood_union_masks=unions,
        interaction_unidentifiable=iu_flags,
    )
    aggregate = aggregate_cell_metrics(
        bundles,
        oracle_target_mean=target_mean,
        pred_target_mean=pred_aligned,
        thresholds=thresholds,
    )
    classification = classify_failures(bundles, aggregate, thresholds)

    train_condition_ids: Sequence[str] = ()
    if manifest is not None:
        split_definition = getattr(manifest, "split_definition", None)
        if split_definition is not None:
            train_condition_ids = getattr(split_definition, "train_condition_ids", ())
    split_summary = {
        "n_targets": n_targets,
        "n_train_conditions": len(train_condition_ids),
        "n_eval_targets": sum(1 for s in splits if s in (SplitKind.TRAIN, SplitKind.EVAL)),
        "n_ood_additive": sum(1 for s in splits if s is SplitKind.OOD_ADDITIVE),
        "n_ood_interaction": sum(1 for s in splits if s is SplitKind.OOD_INTERACTION),
    }

    return EvaluationResult(
        cell_metrics=tuple(b.to_context_condition_metrics() for b in bundles),
        cell_bundles=bundles,
        aggregate=aggregate,
        failure_flags=classification.flags,
        failure_evidence=classification.evidence,
        thresholds=thresholds,
        split_summary=split_summary,
    )
