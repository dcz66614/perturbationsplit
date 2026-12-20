"""Production metrics for PerturbationSplit (P058-T005).

Implements PROJECT_BOOK.md sections 7.3-7.4 and 8 with the S0 ADR
rulings in ``handoff/ADR_S0_DECISIONS.md``:

* matched-control predicted delta (BOOK 7.3):
  ``pred_delta[c, p] = pred_mean[c, p] - pred_mean[c, CTRL]``;
* per-cell signal precision / recall / F1 in count form (ADR-2),
  background FPR, Background Leakage Ratio (ADR-4), delta RMSE,
  sign accuracy (ADR-3), raw expression R2 (ADR-6) and OOD Pearson
  ``r`` on the component-support union (ADR-7);
* aggregation with pooled/micro as the primary basis and macro (cell
  mean) as the secondary basis (ADR-5); pooled R2 over all target
  cells (ADR-6); OOD Pearson aggregate as the macro mean of defined
  additive-combination ``r`` values with ``n_defined`` reported
  (ADR-5).

Every metric outcome is a ``types.MetricResult``: a finite value iff
the status is ``OK``; ``UNDEFINED`` (zero denominators, empty
supports, zero variance, too few union genes) is never reported as
0. Interaction combinations flagged unidentifiable report
``INTERACTION_UNIDENTIFIABLE`` for their OOD Pearson (ADR-13).

Structural input errors (shape mismatch, non-finite values, invalid
thresholds, missing CTRL rows) raise ``ValueError`` with a clear
message. Mapping such failures to the report-level ``INVALID_INPUT``
status is the import layer's job (BOOK 9.3, T007); the mathematics
here fails closed by raising, mirroring the independent oracle's
contract (tests/oracle_reference.py).

Implementation style: NumPy-vectorized over cells (rows). The
independent oracle computes the same definitions with plain Python
loops and ``math.fsum``; tests/test_metrics.py proves agreement on
the 25 hand cases and on generator presets.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.types import (
    AGGREGATE_METRIC_NAMES,
    BLR_EPSILON,
    CELL_METRIC_NAMES,
    CONTROL_CONDITION_ID,
    AggregateMetrics,
    ContextConditionMetrics,
    MetricResult,
    MetricStatus,
    Thresholds,
)

__all__ = [
    "SignalCounts",
    "CellMetricBundle",
    "AggregateResult",
    "align_pred_means",
    "compute_pred_delta",
    "signal_counts",
    "signal_precision",
    "signal_recall",
    "signal_f1",
    "background_fpr",
    "background_leakage_ratio",
    "delta_rmse",
    "sign_accuracy",
    "raw_expression_r2",
    "pearson_r",
    "support_union",
    "ood_pearson_r",
    "aggregate_ood_pearson",
    "compute_cell_metrics",
    "aggregate_cell_metrics",
]


class SignalCounts(NamedTuple):
    """Confusion counts of the predicted support against S (BOOK 7.4)."""

    tp: int
    fp: int
    fn: int
    tn: int


# --- Input validation (fail closed with ValueError; BOOK 9.3 layer maps
# --- structural failures to INVALID_INPUT downstream) --------------------------


def _as_float_array(values: Any, name: str, ndim: int) -> NDArray[np.float64]:
    """Convert ``values`` to a finite float64 array of the given rank."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a numeric array, not a string")
    try:
        arr = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array: {exc}") from exc
    if arr.dtype.kind not in "fiu":
        raise ValueError(
            f"{name} must be a real numeric array, got dtype {arr.dtype}"
        )
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values (no NaN/Inf)")
    return out


def _as_mask_array(values: Any, name: str, ndim: int) -> NDArray[np.bool_]:
    """Convert ``values`` to a bool mask array (bools or 0/1 ints only)."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a boolean mask array, not a string")
    try:
        arr = np.asarray(values)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a rectangular mask array: {exc}") from exc
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    if arr.dtype.kind == "b":
        return arr.astype(bool, copy=False)
    if arr.dtype.kind in "iu":
        if not np.all((arr == 0) | (arr == 1)):
            raise ValueError(f"{name} must contain only 0/1 values as an int mask")
        return arr.astype(bool)
    raise ValueError(
        f"{name} must be a boolean mask (or 0/1 ints), got dtype {arr.dtype}"
    )


def _check_same_shape(name_a: str, a: NDArray[Any], name_b: str, b: NDArray[Any]) -> None:
    if a.shape != b.shape:
        raise ValueError(
            f"shape mismatch: {name_a} has shape {a.shape}, "
            f"{name_b} has shape {b.shape}"
        )


def _check_positive_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    out = float(value)
    if not np.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {out!r}")
    return out


def _check_min_genes(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"min_genes must be an int >= 1, got {value!r}")
    out = int(value)
    if out < 1:
        raise ValueError(f"min_genes must be an int >= 1, got {out}")
    return out


def _check_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be an int >= 0, got {out}")
    return out


def _check_thresholds(thresholds: Thresholds) -> Thresholds:
    if not isinstance(thresholds, Thresholds):
        raise ValueError("thresholds must be a Thresholds instance")
    return thresholds


def _ok(value: float) -> MetricResult:
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"metric computation produced a non-finite value: {value!r}")
    return MetricResult.ok(value)


# --- Overflow-safe arithmetic (T014/F5) -----------------------------------------
# Finite predictions at extreme scales (1e200/1e308) must yield defined,
# terrible metrics, not INVALID_INPUT (BOOK 9.3 reserves INVALID_INPUT
# for NaN/Inf/malformed input). Squares and sums are therefore computed
# with rescaling / long-double fallbacks whenever the naive float64
# path would overflow. The naive path is tried first under errstate,
# so normal-range results stay bit-identical to the pre-F5 code.
# Ratios whose true magnitude exceeds float64 (R2, BLR) saturate at
# +/- finfo(float64).max: a finite, terrible value with status OK.

_FMAX = float(np.finfo(np.float64).max)
_ERRSTATE = dict(over="ignore", invalid="ignore", divide="ignore", under="ignore")


def _clamp_to_float64(value: Any) -> float:
    """Cast a long-double magnitude to float64, saturating at +/-max."""
    value_ld = np.longdouble(value)
    if value_ld > _FMAX:
        return _FMAX
    if value_ld < -_FMAX:
        return -_FMAX
    return float(value_ld)


def _sse_rows(
    diff: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-row sum of squares, scale-safely.

    Returns ``(sse_scaled, scale)`` where the true SSE of a row is
    ``sse_scaled * scale**2``. Rows whose naive SSE is finite keep
    ``scale == 1.0`` and the bit-identical naive value; overflowing
    rows are rescaled by their max-abs difference.
    """
    with np.errstate(**_ERRSTATE):
        naive = np.sum(diff * diff, axis=1)
    sse = np.array(naive, dtype=np.float64, copy=True)
    scale = np.ones(diff.shape[0], dtype=np.float64)
    bad = ~np.isfinite(naive)
    if np.any(bad):
        # Long-double rescale; also covers rows whose float64 diff
        # itself overflowed to inf (scale saturates at float64 max,
        # and _rmse_from_sse clamps the final magnitude).
        diff_ld = diff[bad].astype(np.longdouble)
        max_abs = np.max(np.abs(diff_ld), axis=1)
        safe = np.where(max_abs > 0, max_abs, np.longdouble(1.0))
        safe = np.minimum(safe, np.longdouble(_FMAX))
        with np.errstate(**_ERRSTATE):
            scaled = np.sum((diff_ld / safe[:, None]) ** 2, axis=1)
        sse[bad] = scaled.astype(np.float64)
        scale[bad] = safe.astype(np.float64)
    return sse, scale


def _pooled_rmse_scaled(bundles: Sequence[Any], total_genes: int) -> MetricResult:
    """Pooled RMSE from per-cell scaled SSEs (overflow-safe path)."""
    global_scale = max(b.sse_scale for b in bundles)
    total_scaled = sum(
        np.longdouble(b.sse)
        * (np.longdouble(b.sse_scale) / np.longdouble(global_scale)) ** 2
        for b in bundles
    )
    value = np.longdouble(global_scale) * np.sqrt(total_scaled / total_genes)
    return _ok(_clamp_to_float64(value))


def _rmse_from_sse(sse_scaled: float, scale: float, n: int) -> MetricResult:
    if scale == 1.0:
        # Bit-identical to the naive float64 computation.
        return _ok(float(np.sqrt(sse_scaled / n)))
    with np.errstate(**_ERRSTATE):
        value = np.longdouble(scale) * np.sqrt(np.longdouble(sse_scaled) / n)
    return _ok(_clamp_to_float64(value))


_UNDEFINED = MetricResult.undefined()


# --- Target / prediction alignment (BOOK 7.3, 9.2, 9.3) ------------------------


def _target_key(target: Any) -> tuple[str, str]:
    """(context_id, condition_id) for a TargetSpec-like target."""
    if isinstance(target, Mapping):
        context_id, condition_id = target["context_id"], target["condition_id"]
    elif hasattr(target, "context_id") and hasattr(target, "condition_id"):
        context_id, condition_id = target.context_id, target.condition_id
    else:
        try:
            context_id, condition_id = target[0], target[1]
        except (TypeError, IndexError, KeyError) as exc:
            raise ValueError(
                "each target must be a TargetSpec, a mapping with "
                "context_id/condition_id, or a (context_id, condition_id) pair"
            ) from exc
    if not (isinstance(context_id, str) and context_id):
        raise ValueError(f"target context_id must be a non-empty string, got {context_id!r}")
    if not (isinstance(condition_id, str) and condition_id):
        raise ValueError(f"target condition_id must be a non-empty string, got {condition_id!r}")
    return (context_id, condition_id)


def _target_keys(targets: Sequence[Any]) -> list[tuple[str, str]]:
    if isinstance(targets, (str, bytes)) or not isinstance(targets, Sequence):
        raise ValueError("targets must be a sequence of prediction targets")
    keys = [_target_key(t) for t in targets]
    if not keys:
        raise ValueError("targets must be non-empty")
    if len(set(keys)) != len(keys):
        raise ValueError("targets must be unique per (context, condition)")
    return keys


def align_pred_means(
    pred_means: Mapping[tuple[str, str], Any] | NDArray[Any] | Sequence[Any],
    targets: Sequence[Any],
) -> NDArray[np.float64]:
    """Align predicted means to target order as a ``[T, G]`` float64 array.

    ``pred_means`` is either a mapping keyed by ``(context_id,
    condition_id)`` with one 1-D row per key, or a 2-D array whose
    rows already follow ``targets`` order. Every target must have a
    prediction row; all rows must share one gene count ``G >= 1`` and
    contain only finite values. Missing or mismatched rows raise
    ``ValueError`` (the import layer maps this to ``INVALID_INPUT``,
    BOOK 9.3).
    """
    keys = _target_keys(targets)
    if isinstance(pred_means, Mapping):
        rows: list[NDArray[np.float64]] = []
        n_genes: int | None = None
        for key in keys:
            if key not in pred_means:
                raise ValueError(
                    f"pred_means is missing a prediction row for target "
                    f"context={key[0]!r} condition={key[1]!r}"
                )
            row = _as_float_array(pred_means[key], f"pred_means[{key!r}]", 1)
            if n_genes is None:
                n_genes = row.shape[0]
            elif row.shape[0] != n_genes:
                raise ValueError(
                    f"shape mismatch: pred_means[{key!r}] has {row.shape[0]} genes, "
                    f"expected {n_genes}"
                )
            rows.append(row)
        aligned = np.vstack(rows)
    else:
        aligned = _as_float_array(pred_means, "pred_means", 2)
        if aligned.shape[0] != len(keys):
            raise ValueError(
                f"shape mismatch: pred_means has {aligned.shape[0]} rows but "
                f"there are {len(keys)} targets"
            )
    if aligned.shape[1] < 1:
        raise ValueError("pred_means must cover at least one gene (G >= 1)")
    return aligned


def _delta_from_aligned(
    aligned: NDArray[np.float64], keys: list[tuple[str, str]]
) -> NDArray[np.float64]:
    index = {key: i for i, key in enumerate(keys)}
    ctrl_rows: dict[str, int] = {}
    for context_id, _ in keys:
        if context_id not in ctrl_rows:
            ctrl_key = (context_id, CONTROL_CONDITION_ID)
            if ctrl_key not in index:
                raise ValueError(
                    f"missing CTRL prediction for context {context_id!r}: "
                    f"matched-control delta (BOOK 7.3) requires a "
                    f"(context, CTRL) target row per context"
                )
            ctrl_rows[context_id] = index[ctrl_key]
    ctrl_index = np.array([ctrl_rows[ctx] for ctx, _ in keys], dtype=np.int64)
    with np.errstate(**_ERRSTATE):
        delta = aligned - aligned[ctrl_index]
    if np.all(np.isfinite(delta)):
        return delta
    # Finite inputs whose difference overflows float64 (e.g. pred
    # 1.7e308 against CTRL -1.7e308): recompute in long double and
    # saturate at +/- float64 max, preserving sign and support.
    delta_ld = aligned.astype(np.longdouble) - aligned[ctrl_index].astype(np.longdouble)
    return np.clip(delta_ld, -_FMAX, _FMAX).astype(np.float64)


def compute_pred_delta(
    pred_means: Mapping[tuple[str, str], Any] | NDArray[Any] | Sequence[Any],
    targets: Sequence[Any],
) -> NDArray[np.float64]:
    """Matched-control predicted delta per target (BOOK 7.3).

    Returns ``pred_delta[t] = pred_mean[c, p] - pred_mean[c, CTRL]``
    for each target ``t = (c, p)``; CTRL targets get an exact zero
    row. ``pred_means`` accepts the mapping or aligned-array forms of
    :func:`align_pred_means`. A context without a CTRL row raises
    ``ValueError``.
    """
    keys = _target_keys(targets)
    aligned = align_pred_means(pred_means, targets)
    return _delta_from_aligned(aligned, keys)


# --- Vectorized row kernels (2-D: one row per cell) ------------------------------


def _counts_rows(
    pred_delta: NDArray[np.float64], signal_mask: NDArray[np.bool_], tau: float
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    predicted = np.abs(pred_delta) >= tau  # |pred| == tau counts (BOOK 7.4)
    tp = np.count_nonzero(predicted & signal_mask, axis=1).astype(np.int64)
    fp = np.count_nonzero(predicted & ~signal_mask, axis=1).astype(np.int64)
    fn = np.count_nonzero(~predicted & signal_mask, axis=1).astype(np.int64)
    tn = np.count_nonzero(~predicted & ~signal_mask, axis=1).astype(np.int64)
    return tp, fp, fn, tn


def _ratio_rows(
    numerator: NDArray[np.int64], denominator: NDArray[np.int64]
) -> list[MetricResult]:
    results: list[MetricResult] = []
    for num, den in zip(numerator.tolist(), denominator.tolist()):
        if den == 0:
            results.append(_UNDEFINED)
        else:
            results.append(_ok(num / den))
    return results


def _blr_rows(
    pred_delta: NDArray[np.float64], signal_mask: NDArray[np.bool_], epsilon: float
) -> tuple[list[MetricResult], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """BLR rows plus (scaled) absolute-prediction sums.

    Returns ``(results, sum_s, sum_i, scale)`` where the true sums
    are ``sum_s * scale`` / ``sum_i * scale``. Rows whose naive sums
    and ratio are finite keep ``scale == 1.0`` and bit-identical
    values; overflowing rows are rescaled by their max |pred| and
    the ratio is formed in long double (saturating at float64 max).
    """
    abs_pred = np.abs(pred_delta)
    with np.errstate(**_ERRSTATE):
        sum_s = np.sum(np.where(signal_mask, abs_pred, 0.0), axis=1)
        sum_i = np.sum(np.where(signal_mask, 0.0, abs_pred), axis=1)
        naive_ratio = sum_i / (sum_s + epsilon)
    support = np.count_nonzero(signal_mask, axis=1)
    scale = np.ones(pred_delta.shape[0], dtype=np.float64)
    results: list[MetricResult] = []
    for i in range(pred_delta.shape[0]):
        if support[i] == 0:
            results.append(_UNDEFINED)
        elif np.isfinite(sum_s[i]) and np.isfinite(sum_i[i]) and np.isfinite(naive_ratio[i]):
            results.append(_ok(float(naive_ratio[i])))
        else:
            row_scale = float(np.max(abs_pred[i])) if abs_pred.shape[1] else 0.0
            if row_scale <= 0:
                results.append(_ok(0.0))
                continue
            scale[i] = row_scale
            abs_ld = abs_pred[i].astype(np.longdouble) / np.longdouble(row_scale)
            mask_ld = signal_mask[i]
            s_scaled = np.sum(np.where(mask_ld, abs_ld, 0.0))
            i_scaled = np.sum(np.where(mask_ld, 0.0, abs_ld))
            sum_s[i] = float(s_scaled)
            sum_i[i] = float(i_scaled)
            ratio = i_scaled / (s_scaled + np.longdouble(epsilon) / np.longdouble(row_scale))
            results.append(_ok(_clamp_to_float64(ratio)))
    return results, sum_s, sum_i, scale


def _sign_rows(
    true_delta: NDArray[np.float64],
    pred_delta: NDArray[np.float64],
    signal_mask: NDArray[np.bool_],
) -> tuple[list[MetricResult], NDArray[np.int64], NDArray[np.int64]]:
    # Strict sign match; a predicted 0 on S is incorrect (ADR-3).
    correct_mask = signal_mask & (
        ((true_delta > 0) & (pred_delta > 0)) | ((true_delta < 0) & (pred_delta < 0))
    )
    correct = np.count_nonzero(correct_mask, axis=1).astype(np.int64)
    support = np.count_nonzero(signal_mask, axis=1).astype(np.int64)
    return _ratio_rows(correct, support), correct, support


def _r2_rows(
    oracle_values: NDArray[np.float64], pred_values: NDArray[np.float64]
) -> list[MetricResult]:
    with np.errstate(**_ERRSTATE):
        mean = np.mean(oracle_values, axis=1, keepdims=True)
        ss_tot = np.sum((oracle_values - mean) ** 2, axis=1)
        ss_res = np.sum((oracle_values - pred_values) ** 2, axis=1)
        naive = 1.0 - ss_res / ss_tot
    # Zero oracle variance (every value identical) -> UNDEFINED (ADR-2/6).
    constant = np.all(oracle_values == oracle_values[:, :1], axis=1)
    results: list[MetricResult] = []
    for i in range(oracle_values.shape[0]):
        if constant[i]:
            results.append(_UNDEFINED)
        elif np.isfinite(ss_tot[i]) and ss_tot[i] > 0 and np.isfinite(naive[i]):
            results.append(_ok(float(naive[i])))
        else:
            # Overflow/underflow-safe long-double path (T014/F5):
            # extreme predictions give a defined, terrible R2
            # (saturating at -float64 max) instead of INVALID_INPUT.
            oracle_ld = oracle_values[i].astype(np.longdouble)
            pred_ld = pred_values[i].astype(np.longdouble)
            centred = oracle_ld - np.mean(oracle_ld)
            ss_tot_ld = np.sum(centred * centred)
            if ss_tot_ld == 0:
                results.append(_UNDEFINED)
                continue
            residual = oracle_ld - pred_ld
            ss_res_ld = np.sum(residual * residual)
            results.append(_ok(_clamp_to_float64(1 - ss_res_ld / ss_tot_ld)))
    return results


def _pearson_selected(
    true_sel: NDArray[np.float64], pred_sel: NDArray[np.float64], min_genes: int
) -> MetricResult:
    n = true_sel.shape[0]
    if n < min_genes:  # size rule counts genes first (ADR-7)
        return _UNDEFINED
    if np.all(true_sel == true_sel[0]) or np.all(pred_sel == pred_sel[0]):
        return _UNDEFINED  # zero variance on either side (BOOK 7.4)
    with np.errstate(**_ERRSTATE):
        true_centred = true_sel - np.mean(true_sel)
        pred_centred = pred_sel - np.mean(pred_sel)
        sxx = float(np.dot(true_centred, true_centred))
        syy = float(np.dot(pred_centred, pred_centred))
        sxy = float(np.dot(true_centred, pred_centred))
        naive_r = sxy / np.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
    if np.isfinite(naive_r):
        return _ok(min(1.0, max(-1.0, float(naive_r))))
    # Overflow-safe long-double path (T014/F5); zero variance was
    # already excluded by the exact-constancy checks above, so a
    # non-finite naive result here means overflow, not UNDEFINED.
    true_ld = true_sel.astype(np.longdouble)
    pred_ld = pred_sel.astype(np.longdouble)
    true_c = true_ld - np.mean(true_ld)
    pred_c = pred_ld - np.mean(pred_ld)
    sxx_ld = np.sum(true_c * true_c)
    syy_ld = np.sum(pred_c * pred_c)
    if sxx_ld == 0 or syy_ld == 0:
        return _UNDEFINED
    r_ld = np.sum(true_c * pred_c) / np.sqrt(sxx_ld * syy_ld)
    return _ok(min(1.0, max(-1.0, float(r_ld))))


# --- Per-cell (single-row) public metrics ----------------------------------------


def signal_counts(
    pred_delta_row: Any, signal_mask_row: Any, tau: float
) -> SignalCounts:
    """TP/FP/FN/TN of ``Shat = {|pred_delta| >= tau}`` against S (BOOK 7.4).

    S comes from ``signal_mask_row`` alone (the generator-injected
    mask); ``|pred| == tau`` counts as predicted support.
    """
    pred = _as_float_array(pred_delta_row, "pred_delta_row", 1)
    mask = _as_mask_array(signal_mask_row, "signal_mask_row", 1)
    _check_same_shape("pred_delta_row", pred, "signal_mask_row", mask)
    tau = _check_positive_scalar(tau, "tau")
    tp, fp, fn, tn = _counts_rows(pred[None, :], mask[None, :], tau)
    return SignalCounts(int(tp[0]), int(fp[0]), int(fn[0]), int(tn[0]))


def signal_precision(tp: int, fp: int) -> MetricResult:
    """Precision ``TP/(TP+FP)``; empty Shat -> UNDEFINED (ADR-2)."""
    tp = _check_count(tp, "tp")
    fp = _check_count(fp, "fp")
    if tp + fp == 0:
        return _UNDEFINED
    return _ok(tp / (tp + fp))


def signal_recall(tp: int, fn: int) -> MetricResult:
    """Recall ``TP/(TP+FN)``; empty S -> UNDEFINED (ADR-2)."""
    tp = _check_count(tp, "tp")
    fn = _check_count(fn, "fn")
    if tp + fn == 0:
        return _UNDEFINED
    return _ok(tp / (tp + fn))


def signal_f1(tp: int, fp: int, fn: int) -> MetricResult:
    """Signal F1 in count form ``2TP/(2TP+FP+FN)`` (ADR-2).

    Defined whenever the denominator is positive, so TP=0 with S
    non-empty gives F1=0 even though precision is UNDEFINED; F1 is
    UNDEFINED only when S and Shat are both empty.
    """
    tp = _check_count(tp, "tp")
    fp = _check_count(fp, "fp")
    fn = _check_count(fn, "fn")
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return _UNDEFINED
    return _ok((2 * tp) / denominator)


def background_fpr(fp: int, tn: int) -> MetricResult:
    """Background FPR ``FP/(FP+TN)`` on I; empty I -> UNDEFINED (ADR-2)."""
    fp = _check_count(fp, "fp")
    tn = _check_count(tn, "tn")
    if fp + tn == 0:
        return _UNDEFINED
    return _ok(fp / (fp + tn))


def background_leakage_ratio(
    pred_delta_row: Any, signal_mask_row: Any, epsilon: float = BLR_EPSILON
) -> MetricResult:
    """BLR ``sum_I |pred| / (sum_S |pred| + epsilon)`` (BOOK 7.4, ADR-4).

    Empty S -> UNDEFINED (the stabilizer must not manufacture an
    explosive ratio from an empty support).
    """
    pred = _as_float_array(pred_delta_row, "pred_delta_row", 1)
    mask = _as_mask_array(signal_mask_row, "signal_mask_row", 1)
    _check_same_shape("pred_delta_row", pred, "signal_mask_row", mask)
    epsilon = _check_positive_scalar(epsilon, "epsilon")
    results, _, _, _ = _blr_rows(pred[None, :], mask[None, :], epsilon)
    return results[0]


def delta_rmse(true_delta_row: Any, pred_delta_row: Any) -> MetricResult:
    """Delta RMSE ``sqrt(mean((pred - true)^2))`` over all genes (BOOK 7.4).

    An empty row has no mean and returns UNDEFINED.
    """
    true = _as_float_array(true_delta_row, "true_delta_row", 1)
    pred = _as_float_array(pred_delta_row, "pred_delta_row", 1)
    _check_same_shape("true_delta_row", true, "pred_delta_row", pred)
    if true.shape[0] == 0:
        return _UNDEFINED
    with np.errstate(**_ERRSTATE):
        diff = pred - true
    if not np.all(np.isfinite(diff)):
        diff_ld = pred.astype(np.longdouble) - true.astype(np.longdouble)
        diff = np.clip(diff_ld, -_FMAX, _FMAX).astype(np.float64)
    sse, scale = _sse_rows(diff[None, :])
    return _rmse_from_sse(float(sse[0]), float(scale[0]), true.shape[0])


def sign_accuracy(true_delta_row: Any, pred_delta_row: Any, signal_mask_row: Any) -> MetricResult:
    """Sign accuracy on S: fraction with matching strict signs (ADR-3).

    A predicted delta of exactly 0 on S is incorrect; the metric is
    tau-free (a small correct-sign prediction still counts). Empty
    S -> UNDEFINED.
    """
    true = _as_float_array(true_delta_row, "true_delta_row", 1)
    pred = _as_float_array(pred_delta_row, "pred_delta_row", 1)
    mask = _as_mask_array(signal_mask_row, "signal_mask_row", 1)
    _check_same_shape("true_delta_row", true, "pred_delta_row", pred)
    _check_same_shape("true_delta_row", true, "signal_mask_row", mask)
    results, _, _ = _sign_rows(true[None, :], pred[None, :], mask[None, :])
    return results[0]


def raw_expression_r2(oracle_values: Any, pred_values: Any) -> MetricResult:
    """Raw expression R2 ``1 - SS_res/SS_tot`` (ADR-6).

    ``SS_tot`` is centred on the oracle mean. Pass one cell's
    target-mean row for the cell R2 or flattened values over all
    target cells for the pooled form. Zero oracle variance (or an
    empty input) -> UNDEFINED (ADR-2). R2 may be negative.
    """
    oracle = _as_float_array(oracle_values, "oracle_values", 1)
    pred = _as_float_array(pred_values, "pred_values", 1)
    _check_same_shape("oracle_values", oracle, "pred_values", pred)
    if oracle.shape[0] == 0:
        return _UNDEFINED
    return _r2_rows(oracle[None, :], pred[None, :])[0]


def pearson_r(true_values: Any, pred_values: Any, min_genes: int = 5) -> MetricResult:
    """Pearson ``r`` of paired true/predicted deltas (BOOK 7.4).

    Fewer than ``min_genes`` pairs -> UNDEFINED; either side constant
    (zero variance) -> UNDEFINED. The result is clamped to [-1, 1].
    """
    min_genes = _check_min_genes(min_genes)
    true = _as_float_array(true_values, "true_values", 1)
    pred = _as_float_array(pred_values, "pred_values", 1)
    _check_same_shape("true_values", true, "pred_values", pred)
    return _pearson_selected(true, pred, min_genes)


def support_union(*mask_rows: Any) -> NDArray[np.bool_]:
    """Gene-wise OR of support masks (ADR-7 combination union)."""
    if not mask_rows:
        raise ValueError("support_union needs at least one mask row")
    masks = [_as_mask_array(row, f"mask_rows[{i}]", 1) for i, row in enumerate(mask_rows)]
    n_genes = masks[0].shape[0]
    for i, mask in enumerate(masks):
        if mask.shape[0] != n_genes:
            raise ValueError(
                f"shape mismatch: mask_rows[0] has {n_genes} genes, "
                f"mask_rows[{i}] has {mask.shape[0]}"
            )
    union = masks[0].copy()
    for mask in masks[1:]:
        union |= mask
    return union


def ood_pearson_r(
    true_delta_row: Any,
    pred_delta_row: Any,
    union_mask_row: Any,
    thresholds: Thresholds | None = None,
    *,
    interaction_unidentifiable: bool = False,
) -> MetricResult:
    """OOD Pearson ``r`` on a component-support union (ADR-7).

    Only union genes enter the correlation; the ``>= ood_min_genes``
    rule counts the union size. When ``interaction_unidentifiable``
    is true (interaction combination with
    ``learnable_interaction=False``, ADR-13) the result is
    ``INTERACTION_UNIDENTIFIABLE`` -- never an OOD failure.
    """
    if interaction_unidentifiable:
        return MetricResult.interaction_unidentifiable()
    thresholds = _check_thresholds(thresholds) if thresholds is not None else Thresholds()
    true = _as_float_array(true_delta_row, "true_delta_row", 1)
    pred = _as_float_array(pred_delta_row, "pred_delta_row", 1)
    union = _as_mask_array(union_mask_row, "union_mask_row", 1)
    _check_same_shape("true_delta_row", true, "pred_delta_row", pred)
    _check_same_shape("true_delta_row", true, "union_mask_row", union)
    return _pearson_selected(true[union], pred[union], thresholds.ood_min_genes)


def aggregate_ood_pearson(
    results: Iterable[MetricResult],
) -> tuple[MetricResult, int]:
    """Macro mean of defined additive-combination ``r`` values (ADR-5).

    Returns ``(aggregate, n_defined)``. UNDEFINED and
    INTERACTION_UNIDENTIFIABLE combinations are excluded from the
    mean (the latter per ADR-13); with no defined combination the
    aggregate is UNDEFINED.
    """
    defined: list[float] = []
    for result in results:
        if not isinstance(result, MetricResult):
            raise ValueError("aggregate_ood_pearson expects MetricResult values")
        if result.status is MetricStatus.OK:
            defined.append(float(result.value))  # type: ignore[arg-type]
    if not defined:
        return _UNDEFINED, 0
    return _ok(float(np.mean(np.array(defined, dtype=np.float64)))), len(defined)


# --- Batch cell evaluation -------------------------------------------------------


@dataclass(frozen=True)
class CellMetricBundle:
    """Per-cell metrics plus the sufficient statistics aggregation needs.

    ``metrics`` carries every ``CELL_METRIC_NAMES`` entry and, for
    OOD combination cells, ``ood_pearson_r``. ``status`` is
    ``INTERACTION_UNIDENTIFIABLE`` for interaction-challenge cells
    whose Omega cannot be inferred (ADR-13); their non-OOD metrics
    are still computed against truth and still enter the pooled
    aggregates (ADR-5/6 pool over all target cells; ADR-13 excludes
    such cells only from OOD judgement). ``n_supported_pred`` /
    ``supported_sign_correct`` are the ADR-12A SIGN_FLIP sufficient
    statistics (S genes with ``|pred_delta| >= tau_pred`` and their
    strict-sign correctness); the sign_accuracy metric itself stays
    tau-free over all of S (ADR-3).
    """

    context_id: str
    condition_id: str
    status: MetricStatus
    metrics: dict[str, MetricResult]
    counts: SignalCounts
    support_size: int
    sign_correct: int
    n_genes: int
    sse: float
    sum_abs_pred_signal: float
    sum_abs_pred_invariant: float
    # ADR-12A SIGN_FLIP sufficient statistics: S genes whose predicted
    # delta clears tau_pred (n_supported_pred, equal to counts.tp) and
    # how many of those carry the correct strict sign. Defaults of 0
    # mean "no supported predictions", which never fires SIGN_FLIP.
    n_supported_pred: int = 0
    supported_sign_correct: int = 0
    ood_union_size: int | None = None
    # T014/F5 overflow-safe sufficient statistics: the true SSE is
    # ``sse * sse_scale**2`` and the true absolute-prediction sums
    # are ``sum_abs_pred_* * sum_abs_pred_scale``. Both scales are
    # 1.0 whenever the naive float64 sums were finite.
    sse_scale: float = 1.0
    sum_abs_pred_scale: float = 1.0
    # ADR-22 (T014/F2) OOD zero-variance sufficient statistics, set
    # only for cells with an ADR-7 union mask: whether the true /
    # predicted delta is constant (zero variance) on the union genes.
    # Defaults (both False) never trigger the zero-variance OOD_FAIL.
    ood_true_zero_variance: bool = False
    ood_pred_zero_variance: bool = False

    def to_context_condition_metrics(self) -> ContextConditionMetrics:
        """Report-shaped cell metrics (BOOK 9.4) for serialization."""
        return ContextConditionMetrics(
            context_id=self.context_id,
            condition_id=self.condition_id,
            metrics=dict(self.metrics),
            status=self.status,
        )


def compute_cell_metrics(
    *,
    targets: Sequence[Any],
    true_delta: Any,
    pred_delta: Any,
    signal_mask: Any,
    oracle_target_mean: Any,
    pred_target_mean: Any,
    thresholds: Thresholds,
    ood_union_masks: Sequence[Any] | None = None,
    interaction_unidentifiable: Sequence[bool] | None = None,
) -> tuple[CellMetricBundle, ...]:
    """Compute per-cell metrics for all targets, vectorized over cells.

    All matrices are ``[T, G]`` aligned with ``targets``. ``ood_union_masks``
    is an optional per-target sequence holding the ADR-7 union mask
    for OOD combination cells and ``None`` elsewhere; cells with a
    union mask (or flagged in ``interaction_unidentifiable``) carry
    an ``ood_pearson_r`` metric. ``interaction_unidentifiable`` is an
    optional per-target boolean sequence (ADR-13).

    Raises ``ValueError`` on shape mismatch, non-finite values, or
    ``T < 1`` / ``G < 1``.
    """
    thresholds = _check_thresholds(thresholds)
    keys = _target_keys(targets)
    n_targets = len(keys)
    true = _as_float_array(true_delta, "true_delta", 2)
    pred = _as_float_array(pred_delta, "pred_delta", 2)
    mask = _as_mask_array(signal_mask, "signal_mask", 2)
    oracle_mean = _as_float_array(oracle_target_mean, "oracle_target_mean", 2)
    pred_mean = _as_float_array(pred_target_mean, "pred_target_mean", 2)
    for name, arr in (
        ("pred_delta", pred),
        ("signal_mask", mask),
        ("oracle_target_mean", oracle_mean),
        ("pred_target_mean", pred_mean),
    ):
        _check_same_shape("true_delta", true, name, arr)
    if true.shape[0] != n_targets:
        raise ValueError(
            f"shape mismatch: true_delta has {true.shape[0]} rows but "
            f"there are {n_targets} targets"
        )
    n_genes = true.shape[1]
    if n_genes < 1:
        raise ValueError("true_delta must cover at least one gene (G >= 1)")

    unions: list[NDArray[np.bool_] | None] = [None] * n_targets
    if ood_union_masks is not None:
        if len(ood_union_masks) != n_targets:
            raise ValueError(
                f"ood_union_masks has {len(ood_union_masks)} entries but "
                f"there are {n_targets} targets"
            )
        for i, union in enumerate(ood_union_masks):
            if union is not None:
                union_arr = _as_mask_array(union, f"ood_union_masks[{i}]", 1)
                if union_arr.shape[0] != n_genes:
                    raise ValueError(
                        f"shape mismatch: ood_union_masks[{i}] has "
                        f"{union_arr.shape[0]} genes, expected {n_genes}"
                    )
                unions[i] = union_arr
    iu_flags = [False] * n_targets
    if interaction_unidentifiable is not None:
        if len(interaction_unidentifiable) != n_targets:
            raise ValueError(
                f"interaction_unidentifiable has {len(interaction_unidentifiable)} "
                f"entries but there are {n_targets} targets"
            )
        iu_flags = [bool(v) for v in interaction_unidentifiable]

    tp, fp, fn, tn = _counts_rows(pred, mask, thresholds.tau_pred)
    precision = _ratio_rows(tp, tp + fp)
    recall = _ratio_rows(tp, tp + fn)
    f1 = _ratio_rows(2 * tp, 2 * tp + fp + fn)
    fpr = _ratio_rows(fp, fp + tn)
    blr, sum_s, sum_i, abs_pred_scale = _blr_rows(pred, mask, thresholds.blr_epsilon)
    sign, sign_correct, support = _sign_rows(true, pred, mask)
    # ADR-12A: sign correctness restricted to S genes whose predicted
    # delta clears tau_pred (the SIGN_FLIP trigger's support basis).
    # n_supported_pred equals tp by construction; computed explicitly
    # so the bundle carries the trigger's own sufficient statistics.
    predicted = np.abs(pred) >= thresholds.tau_pred
    supported = predicted & mask
    n_supported_pred = np.count_nonzero(supported, axis=1).astype(np.int64)
    supported_correct = np.count_nonzero(
        supported
        & (((true > 0) & (pred > 0)) | ((true < 0) & (pred < 0))),
        axis=1,
    ).astype(np.int64)
    with np.errstate(**_ERRSTATE):
        diff = pred - true
    if not np.all(np.isfinite(diff)):
        diff_ld = pred.astype(np.longdouble) - true.astype(np.longdouble)
        diff = np.clip(diff_ld, -_FMAX, _FMAX).astype(np.float64)
    sse, sse_scale = _sse_rows(diff)
    rmse = [_rmse_from_sse(float(sse[i]), float(sse_scale[i]), n_genes) for i in range(n_targets)]
    # ADR-21 (T014/F1): CTRL cells carry no perturbation signal to
    # score -- their matched-control pred-delta is identically 0, so
    # a CTRL background FPR of 0.0 / RMSE of 0.0 would only dilute
    # the perturbed-cell signal. CTRL background_fpr and delta_rmse
    # are therefore UNDEFINED per cell, and the pooled aggregates
    # exclude CTRL cells for those two metrics (see
    # aggregate_cell_metrics). Pooled R2 still covers all target
    # cells (ADR-6 explicit).
    for i, (_ctx, condition_id) in enumerate(keys):
        if condition_id == CONTROL_CONDITION_ID:
            fpr[i] = _UNDEFINED
            rmse[i] = _UNDEFINED
    r2 = _r2_rows(oracle_mean, pred_mean)

    bundles: list[CellMetricBundle] = []
    for i, (context_id, condition_id) in enumerate(keys):
        metrics: dict[str, MetricResult] = {
            "signal_precision": precision[i],
            "signal_recall": recall[i],
            "signal_f1": f1[i],
            "background_fpr": fpr[i],
            "background_leakage_ratio": blr[i],
            "delta_rmse": rmse[i],
            "sign_accuracy": sign[i],
            "raw_expression_r2": r2[i],
        }
        assert tuple(metrics) == CELL_METRIC_NAMES
        union = unions[i]
        ood_true_zero_variance = False
        ood_pred_zero_variance = False
        if union is not None:
            # ADR-22 sufficient statistics: exact constancy on the
            # union genes is the zero-variance test Pearson uses.
            true_sel = true[i][union]
            pred_sel = pred[i][union]
            if true_sel.size:
                ood_true_zero_variance = bool(np.all(true_sel == true_sel[0]))
                ood_pred_zero_variance = bool(np.all(pred_sel == pred_sel[0]))
        if iu_flags[i]:
            metrics["ood_pearson_r"] = MetricResult.interaction_unidentifiable()
        elif union is not None:
            metrics["ood_pearson_r"] = _pearson_selected(
                true[i][union], pred[i][union], thresholds.ood_min_genes
            )
        bundles.append(
            CellMetricBundle(
                context_id=context_id,
                condition_id=condition_id,
                status=(
                    MetricStatus.INTERACTION_UNIDENTIFIABLE
                    if iu_flags[i]
                    else MetricStatus.OK
                ),
                metrics=metrics,
                counts=SignalCounts(int(tp[i]), int(fp[i]), int(fn[i]), int(tn[i])),
                support_size=int(support[i]),
                sign_correct=int(sign_correct[i]),
                n_genes=n_genes,
                sse=float(sse[i]),
                sum_abs_pred_signal=float(sum_s[i]),
                sum_abs_pred_invariant=float(sum_i[i]),
                n_supported_pred=int(n_supported_pred[i]),
                supported_sign_correct=int(supported_correct[i]),
                ood_union_size=int(np.count_nonzero(union)) if union is not None else None,
                sse_scale=float(sse_scale[i]),
                sum_abs_pred_scale=float(abs_pred_scale[i]),
                ood_true_zero_variance=ood_true_zero_variance,
                ood_pred_zero_variance=ood_pred_zero_variance,
            )
        )
    return tuple(bundles)


# --- Aggregation (ADR-5 pooled primary, macro secondary; ADR-6 pooled R2) --------


@dataclass(frozen=True)
class AggregateResult:
    """Run-level aggregates: pooled primary plus macro secondary (ADR-5).

    ``pooled`` is the report-shaped ``AggregateMetrics`` (pooled/micro
    counts, pooled RMSE, pooled R2 per ADR-6, macro-mean OOD Pearson
    per ADR-5). ``macro`` holds the per-metric cell means as the
    secondary basis with their defined-cell counts; the frozen
    ``AggregateMetrics`` shape has no macro slots, so macro travels
    alongside (serialization is T008's decision).
    """

    pooled: AggregateMetrics
    macro: dict[str, MetricResult]
    macro_n_defined: dict[str, int]
    pooled_counts: SignalCounts
    ood_n_defined: int
    ood_n_total: int
    n_cells: int
    # Additive (non-INTERACTION_UNIDENTIFIABLE) combination count:
    # the denominator of the report's ood_defined_counts (ADR-23).
    ood_n_additive_total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pooled": self.pooled.to_dict(),
            "macro": {name: result.to_dict() for name, result in self.macro.items()},
            "macro_n_defined": dict(self.macro_n_defined),
            "pooled_counts": {
                "tp": self.pooled_counts.tp,
                "fp": self.pooled_counts.fp,
                "fn": self.pooled_counts.fn,
                "tn": self.pooled_counts.tn,
            },
            "ood_n_defined": self.ood_n_defined,
            "ood_n_total": self.ood_n_total,
            "ood_n_additive_total": self.ood_n_additive_total,
            "n_cells": self.n_cells,
        }


def aggregate_cell_metrics(
    bundles: Sequence[CellMetricBundle],
    *,
    oracle_target_mean: Any,
    pred_target_mean: Any,
    thresholds: Thresholds,
) -> AggregateResult:
    """Aggregate cell bundles into pooled (primary) and macro metrics.

    Pooled basis (ADR-5/6): precision/recall/F1/FPR from TP/FP/FN/TN
    summed over all cells; sign accuracy from pooled correct/support
    counts; BLR as the pooled ratio ``sum_I |pred| / (sum_S |pred| +
    epsilon)`` over all cells (UNDEFINED when no cell has support,
    the pooled form of ADR-4); RMSE as the square root of the pooled
    mean square; R2 pooled over all target cells flattened against
    the oracle target means. OOD Pearson is the macro mean of defined
    additive-combination ``r`` values with ``n_defined`` (ADR-5);
    INTERACTION_UNIDENTIFIABLE cells never enter it (ADR-13).

    Macro basis: per-metric mean over cells where the metric is
    defined, with defined counts; UNDEFINED when no cell defines it.
    """
    thresholds = _check_thresholds(thresholds)
    if not bundles:
        raise ValueError("bundles must be non-empty to aggregate")
    for bundle in bundles:
        if not isinstance(bundle, CellMetricBundle):
            raise ValueError("bundles must be CellMetricBundle values")
    oracle_mean = _as_float_array(oracle_target_mean, "oracle_target_mean", 2)
    pred_mean = _as_float_array(pred_target_mean, "pred_target_mean", 2)
    _check_same_shape("oracle_target_mean", oracle_mean, "pred_target_mean", pred_mean)
    if oracle_mean.shape[0] != len(bundles):
        raise ValueError(
            f"shape mismatch: oracle_target_mean has {oracle_mean.shape[0]} rows "
            f"but there are {len(bundles)} cell bundles"
        )
    if any(bundle.n_genes != oracle_mean.shape[1] for bundle in bundles):
        raise ValueError("shape mismatch: bundle gene counts differ from oracle_target_mean")

    pooled_counts = SignalCounts(
        tp=sum(b.counts.tp for b in bundles),
        fp=sum(b.counts.fp for b in bundles),
        fn=sum(b.counts.fn for b in bundles),
        tn=sum(b.counts.tn for b in bundles),
    )
    total_support = sum(b.support_size for b in bundles)
    total_sign_correct = sum(b.sign_correct for b in bundles)
    pooled_sign = (
        _UNDEFINED if total_support == 0 else _ok(total_sign_correct / total_support)
    )
    with np.errstate(**_ERRSTATE):
        total_sum_s = float(np.sum([b.sum_abs_pred_signal for b in bundles]))
        total_sum_i = float(np.sum([b.sum_abs_pred_invariant for b in bundles]))
        naive_blr = total_sum_i / (total_sum_s + thresholds.blr_epsilon)
    if total_support == 0:
        pooled_blr = _UNDEFINED
    elif (
        all(b.sum_abs_pred_scale == 1.0 for b in bundles)
        and np.isfinite(total_sum_s)
        and np.isfinite(total_sum_i)
        and np.isfinite(naive_blr)
    ):
        pooled_blr = _ok(float(naive_blr))
    else:
        # Long-double recombination of the scaled per-cell sums.
        total_s_ld = sum(
            np.longdouble(b.sum_abs_pred_signal) * np.longdouble(b.sum_abs_pred_scale)
            for b in bundles
        )
        total_i_ld = sum(
            np.longdouble(b.sum_abs_pred_invariant) * np.longdouble(b.sum_abs_pred_scale)
            for b in bundles
        )
        pooled_blr = _ok(
            _clamp_to_float64(
                total_i_ld / (total_s_ld + np.longdouble(thresholds.blr_epsilon))
            )
        )
    # ADR-21 (T014/F1): pooled background FPR and pooled delta RMSE
    # exclude CTRL cells. A CTRL cell's pred-delta is identically 0
    # under matched subtraction, so it can only add true negatives /
    # zero-error mass and dilute a perturbed-cell leakage rate
    # across the BOOK section 8 threshold. Pooled precision / recall
    # / F1 keep the all-cell counts (CTRL adds no TP/FP/FN, so they
    # are unaffected), pooled R2 keeps all target cells (ADR-6), and
    # pooled_counts remains the all-cell count record.
    perturbed = [b for b in bundles if b.condition_id != CONTROL_CONDITION_ID]
    perturbed_fp = sum(b.counts.fp for b in perturbed)
    perturbed_tn = sum(b.counts.tn for b in perturbed)
    pooled_fpr = background_fpr(perturbed_fp, perturbed_tn)
    if perturbed:
        total_genes = sum(b.n_genes for b in perturbed)
        if all(b.sse_scale == 1.0 for b in perturbed):
            with np.errstate(**_ERRSTATE):
                total_sse = float(np.sum([b.sse for b in perturbed]))
            pooled_rmse = (
                _ok(float(np.sqrt(total_sse / total_genes)))
                if np.isfinite(total_sse)
                else _pooled_rmse_scaled(perturbed, total_genes)
            )
        else:
            pooled_rmse = _pooled_rmse_scaled(perturbed, total_genes)
    else:
        pooled_rmse = _UNDEFINED
    pooled_r2 = _r2_rows(oracle_mean.reshape(1, -1), pred_mean.reshape(1, -1))[0]

    ood_results = [
        b.metrics["ood_pearson_r"] for b in bundles if "ood_pearson_r" in b.metrics
    ]
    ood_aggregate, ood_n_defined = aggregate_ood_pearson(ood_results)

    pooled = AggregateMetrics(
        raw_expression_r2=pooled_r2,
        signal_precision=signal_precision(pooled_counts.tp, pooled_counts.fp),
        signal_recall=signal_recall(pooled_counts.tp, pooled_counts.fn),
        signal_f1=signal_f1(pooled_counts.tp, pooled_counts.fp, pooled_counts.fn),
        background_fpr=pooled_fpr,
        background_leakage_ratio=pooled_blr,
        delta_rmse=pooled_rmse,
        sign_accuracy=pooled_sign,
        ood_additive_pearson_r=ood_aggregate,
    )

    macro: dict[str, MetricResult] = {}
    macro_n_defined: dict[str, int] = {}
    for name in AGGREGATE_METRIC_NAMES:
        if name == "ood_additive_pearson_r":
            macro[name] = ood_aggregate  # OOD aggregation is macro by definition (ADR-5)
            macro_n_defined[name] = ood_n_defined
            continue
        defined = [
            float(b.metrics[name].value)  # type: ignore[arg-type]
            for b in bundles
            if b.metrics[name].status is MetricStatus.OK
        ]
        macro_n_defined[name] = len(defined)
        if not defined:
            macro[name] = _UNDEFINED
        else:
            with np.errstate(**_ERRSTATE):
                naive_mean = float(np.mean(np.array(defined, dtype=np.float64)))
            if np.isfinite(naive_mean):
                macro[name] = _ok(naive_mean)
            else:
                mean_ld = np.mean(np.array(defined, dtype=np.longdouble))
                macro[name] = _ok(_clamp_to_float64(mean_ld))

    return AggregateResult(
        pooled=pooled,
        macro=macro,
        macro_n_defined=macro_n_defined,
        pooled_counts=pooled_counts,
        ood_n_defined=ood_n_defined,
        ood_n_total=len(ood_results),
        n_cells=len(bundles),
        ood_n_additive_total=sum(
            1
            for r in ood_results
            if r.status is not MetricStatus.INTERACTION_UNIDENTIFIABLE
        ),
    )
