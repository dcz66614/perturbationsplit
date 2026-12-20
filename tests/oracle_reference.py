"""Independent mathematical oracle for PerturbationSplit (P058-T004).

This module is the *reference* implementation against which the future
production metrics (T005, ``perturbationsplit.core.metrics``) must be
checked. It is deliberately written from first principles:

* every metric is computed with plain Python loops and ``math.fsum``
  from the formulas in PROJECT_BOOK.md section 7.4, with the
  zero-denominator / edge-case policies of ADR-2, ADR-3, ADR-4 and
  ADR-7 (handoff/ADR_S0_DECISIONS.md);
* NumPy is used only for array plumbing in ``oracle_recompute_truth``
  (shape checks, list conversion, output allocation) -- never for a
  metric formula (no ``np.corrcoef``, no SciPy);
* truth recomputation follows the section 7.1 counterfactual formulas
  with explicit loops, not the generator's matrix-multiplication
  expressions.

Independence contract (enforced by an AST test in
``tests/test_oracle_reference.py``):

* this file must NOT import ``perturbationsplit.core.metrics``
  (production metrics do not exist yet and must never be used to
  compute an expected answer -- BOOK section 11.2);
* this file must NOT import ``perturbationsplit.core.generator``
  (metric expectations must not be derived from generator code;
  generator *arrays* are passed in as data by tests);
* importing ``perturbationsplit.core.types`` for the ``MetricStatus``
  enum is explicitly allowed, so oracle results mirror the frozen
  status semantics without copying production logic.

Return contract: every metric function returns ``(value, status)``
where ``value`` is a finite ``float`` iff ``status is MetricStatus.OK``
and ``None`` otherwise. ``UNDEFINED`` is never returned as ``0``
(ADR-2). Structural input errors (length mismatch, non-finite values,
``tau <= 0``) raise ``ValueError``: the oracle assumes inputs already
passed import validation, and the ``INVALID_INPUT`` status belongs to
the import layer (BOOK 9.3), not to cell mathematics. This choice is
flagged in the T004 report.

Definitions (BOOK 7.4, per context x condition cell):

* ``S = {g : signal_mask[g]}`` (generator-injected mask, authoritative;
  the true-delta row never redefines ``S``);
* ``I = complement of S``;
* ``Shat = {g : |pred_delta[g]| >= tau}`` (boundary ``== tau`` counts);
* precision ``TP/(TP+FP)``, recall ``TP/(TP+FN)``,
  F1 ``2TP/(2TP+FP+FN)`` (count form, ADR-2), FPR ``FP/(FP+TN)``;
* BLR ``sum_I |pred| / (sum_S |pred| + epsilon)``, ``epsilon = 1e-12``;
* delta RMSE ``sqrt(mean((pred - true)^2))``;
* sign accuracy: fraction of ``S`` with matching strict signs
  (predicted ``0`` on ``S`` is incorrect, ADR-3);
* raw R2 ``1 - SS_res/SS_tot`` against oracle target means, centred on
  the oracle mean (ADR-6; pass flattened values for the pooled form);
* OOD Pearson ``r`` on the component-support union (ADR-7), defined
  only for ``>= 5`` union genes with both variances non-zero.

Aggregation helpers implement ADR-5 (pooled/micro primary): pooled
counts sum TP/FP/FN/TN over cells; pooled RMSE pools squared errors;
OOD Pearson aggregate is the macro mean of defined combination ``r``
values. Interaction combinations flagged unidentifiable return
``INTERACTION_UNIDENTIFIABLE`` and are excluded from OOD failure
judgement (ADR-13).
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Iterable, NamedTuple, Sequence

import numpy as np

from perturbationsplit.core.types import MetricStatus

# BOOK 7.4 literals (kept as literals here so the oracle does not
# silently track a future Thresholds change; tests assert equality
# with the frozen types constants).
ORACLE_TAU_DEFAULT = 0.25  # BOOK 7.4: |delta_hat| >= tau_pred
ORACLE_BLR_EPSILON = 1e-12  # BOOK 7.4: BLR denominator stabilizer
ORACLE_OOD_MIN_GENES = 5  # BOOK 7.4: OOD Pearson needs >= 5 genes

MetricPair = tuple[float | None, MetricStatus]


class SignalCounts(NamedTuple):
    """Confusion counts of Shat against S for one cell (BOOK 7.4)."""

    tp: int
    fp: int
    fn: int
    tn: int


# --- Input plumbing (validation only; no metric mathematics) ------------------


def _as_float_list(values: Sequence[float] | np.ndarray, name: str) -> list[float]:
    """Convert a 1-D array-like of finite numbers to ``list[float]``."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
        items = values.tolist()
    elif isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a numeric sequence, not a string")
    else:
        try:
            items = list(values)
        except TypeError as exc:
            raise ValueError(f"{name} must be a numeric sequence") from exc
    out: list[float] = []
    for i, item in enumerate(items):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{name}[{i}] must be a real number, got {item!r}")
        value = float(item)
        if not math.isfinite(value):
            raise ValueError(f"{name}[{i}] must be finite, got {value!r}")
        out.append(value)
    return out


def _as_bool_list(values: Sequence[bool] | np.ndarray, name: str) -> list[bool]:
    """Convert a 1-D mask (bools or 0/1 ints) to ``list[bool]``."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
        items = values.tolist()
    elif isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a mask sequence, not a string")
    else:
        try:
            items = list(values)
        except TypeError as exc:
            raise ValueError(f"{name} must be a mask sequence") from exc
    out: list[bool] = []
    for i, item in enumerate(items):
        if isinstance(item, bool):
            out.append(item)
        elif isinstance(item, int) and item in (0, 1):
            out.append(bool(item))
        else:
            raise ValueError(f"{name}[{i}] must be a bool or 0/1, got {item!r}")
    return out


def _check_same_length(**named: Sequence[object]) -> int:
    lengths = {name: len(seq) for name, seq in named.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"length mismatch: {lengths}")
    return next(iter(lengths.values()))


def _check_tau(tau: float) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float)):
        raise ValueError("tau must be a number")
    tau = float(tau)
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and > 0 (BOOK 7.4)")
    return tau


def _check_count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return value


def _ok(value: float) -> MetricPair:
    if not math.isfinite(value):
        raise ValueError(f"oracle produced a non-finite value: {value!r}")
    return (float(value), MetricStatus.OK)


def _undefined() -> MetricPair:
    return (None, MetricStatus.UNDEFINED)


def _all_equal(values: list[float]) -> bool:
    """Exact zero-variance test: every value identical to the first.

    ADR-2/ADR-7 speak of variance *equal to* zero. Near-zero but
    non-zero variance is therefore defined (however unstable); only
    exact constancy is UNDEFINED. See the T004 report.
    """
    return all(v == values[0] for v in values)


# --- Signal counts and count-derived metrics (BOOK 7.4, ADR-2) ----------------


def oracle_signal_counts(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    tau: float,
) -> SignalCounts:
    """TP/FP/FN/TN of Shat against S for one cell.

    ``S`` comes from ``signal_mask_row`` alone (BOOK 7.4: the true
    support is the generator-injected mask, never re-derived from
    predictions or from ``true_delta != 0``). ``true_delta_row`` is
    validated (finite, same length) for API symmetry with the other
    cell metrics but does not redefine ``S``. ``|pred| == tau``
    counts as predicted support (``>=`` in BOOK 7.4).
    """
    true = _as_float_list(true_delta_row, "true_delta_row")
    pred = _as_float_list(pred_delta_row, "pred_delta_row")
    mask = _as_bool_list(signal_mask_row, "signal_mask_row")
    _check_same_length(true_delta_row=true, pred_delta_row=pred, signal_mask_row=mask)
    tau = _check_tau(tau)
    tp = fp = fn = tn = 0
    for g in range(len(mask)):
        in_s = mask[g]
        in_shat = abs(pred[g]) >= tau
        if in_s and in_shat:
            tp += 1
        elif in_shat:  # predicted, not in S -> invariant-gene false alarm
            fp += 1
        elif in_s:  # in S, not predicted
            fn += 1
        else:
            tn += 1
    return SignalCounts(tp=tp, fp=fp, fn=fn, tn=tn)


def oracle_precision_from_counts(tp: int, fp: int) -> MetricPair:
    """Precision ``TP/(TP+FP)``; Shat empty -> UNDEFINED (ADR-2)."""
    tp = _check_count(tp, "tp")
    fp = _check_count(fp, "fp")
    if tp + fp == 0:
        return _undefined()
    return _ok(float(Fraction(tp, tp + fp)))


def oracle_recall_from_counts(tp: int, fn: int) -> MetricPair:
    """Recall ``TP/(TP+FN)``; S empty -> UNDEFINED (ADR-2)."""
    tp = _check_count(tp, "tp")
    fn = _check_count(fn, "fn")
    if tp + fn == 0:
        return _undefined()
    return _ok(float(Fraction(tp, tp + fn)))


def oracle_f1_from_counts(tp: int, fp: int, fn: int) -> MetricPair:
    """F1 ``2TP/(2TP+FP+FN)`` in count form (ADR-2).

    The count form is defined whenever the denominator is positive,
    so ``TP = 0`` with S non-empty gives F1 = 0 even though precision
    is UNDEFINED, and S empty with Shat non-empty also gives F1 = 0.
    F1 is UNDEFINED only when ``2TP+FP+FN = 0`` (S and Shat both
    empty, i.e. every gene is a true negative).
    """
    tp = _check_count(tp, "tp")
    fp = _check_count(fp, "fp")
    fn = _check_count(fn, "fn")
    denominator = 2 * tp + fp + fn
    if denominator == 0:
        return _undefined()
    return _ok(float(Fraction(2 * tp, denominator)))


def oracle_fpr_from_counts(fp: int, tn: int) -> MetricPair:
    """Background FPR ``FP/(FP+TN)`` on I; I empty -> UNDEFINED (ADR-2)."""
    fp = _check_count(fp, "fp")
    tn = _check_count(tn, "tn")
    if fp + tn == 0:
        return _undefined()
    return _ok(float(Fraction(fp, fp + tn)))


def oracle_precision(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    tau: float,
) -> MetricPair:
    """Cell precision from rows (counts, then TP/(TP+FP))."""
    counts = oracle_signal_counts(true_delta_row, pred_delta_row, signal_mask_row, tau)
    return oracle_precision_from_counts(counts.tp, counts.fp)


def oracle_recall(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    tau: float,
) -> MetricPair:
    """Cell recall from rows (counts, then TP/(TP+FN))."""
    counts = oracle_signal_counts(true_delta_row, pred_delta_row, signal_mask_row, tau)
    return oracle_recall_from_counts(counts.tp, counts.fn)


def oracle_f1(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    tau: float,
) -> MetricPair:
    """Cell signal F1 from rows (count form 2TP/(2TP+FP+FN))."""
    counts = oracle_signal_counts(true_delta_row, pred_delta_row, signal_mask_row, tau)
    return oracle_f1_from_counts(counts.tp, counts.fp, counts.fn)


def oracle_fpr(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    tau: float,
) -> MetricPair:
    """Cell background FPR from rows (FP/(FP+TN) on invariant genes)."""
    counts = oracle_signal_counts(true_delta_row, pred_delta_row, signal_mask_row, tau)
    return oracle_fpr_from_counts(counts.fp, counts.tn)


# --- Magnitude / direction metrics (BOOK 7.4, ADR-3, ADR-4) -------------------


def oracle_blr(
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
    epsilon: float = ORACLE_BLR_EPSILON,
) -> MetricPair:
    """Background Leakage Ratio ``sum_I |pred| / (sum_S |pred| + eps)``.

    S empty -> UNDEFINED (ADR-4: the ``1e-12`` stabilizer must not
    manufacture an explosive ratio out of an empty support). With S
    non-empty the BOOK formula applies verbatim, including the case
    ``sum_S |pred| = 0`` with leakage on I, which yields a ratio on
    the ``1/epsilon`` scale by construction.
    """
    pred = _as_float_list(pred_delta_row, "pred_delta_row")
    mask = _as_bool_list(signal_mask_row, "signal_mask_row")
    _check_same_length(pred_delta_row=pred, signal_mask_row=mask)
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError("epsilon must be a number")
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and > 0 (BOOK 7.4)")
    if not any(mask):
        return _undefined()
    sum_s = math.fsum(abs(pred[g]) for g in range(len(mask)) if mask[g])
    sum_i = math.fsum(abs(pred[g]) for g in range(len(mask)) if not mask[g])
    return _ok(sum_i / (sum_s + epsilon))


def oracle_delta_rmse(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
) -> MetricPair:
    """Delta RMSE ``sqrt(mean((pred - true)^2))`` over all genes.

    The mean is over the full row (S and I alike). An empty row has
    no mean and returns UNDEFINED; BOOK runs always have G >= 1.
    """
    true = _as_float_list(true_delta_row, "true_delta_row")
    pred = _as_float_list(pred_delta_row, "pred_delta_row")
    n = _check_same_length(true_delta_row=true, pred_delta_row=pred)
    if n == 0:
        return _undefined()
    sse = math.fsum((pred[g] - true[g]) ** 2 for g in range(n))
    return _ok(math.sqrt(sse / n))


def oracle_sign_accuracy(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    signal_mask_row: Sequence[bool] | np.ndarray,
) -> MetricPair:
    """Sign accuracy on S: fraction with matching strict signs.

    Correct iff ``(true > 0 and pred > 0) or (true < 0 and pred < 0)``
    (equivalently ``true * pred > 0``, computed without a product so
    it cannot overflow). A predicted delta of exactly 0 on S is
    incorrect (ADR-3: zero has no direction), as is a true value of
    exactly 0 on a mask gene (impossible in generator runs, where
    every S gene satisfies ``|true| >= tau``; the mask remains
    authoritative). Sign accuracy does not use ``tau``: a small
    correct-sign prediction below the support threshold still counts
    as sign-correct. S empty -> UNDEFINED (ADR-3).
    """
    true = _as_float_list(true_delta_row, "true_delta_row")
    pred = _as_float_list(pred_delta_row, "pred_delta_row")
    mask = _as_bool_list(signal_mask_row, "signal_mask_row")
    _check_same_length(true_delta_row=true, pred_delta_row=pred, signal_mask_row=mask)
    support = [g for g in range(len(mask)) if mask[g]]
    if not support:
        return _undefined()
    correct = 0
    for g in support:
        if (true[g] > 0 and pred[g] > 0) or (true[g] < 0 and pred[g] < 0):
            correct += 1
    return _ok(float(Fraction(correct, len(support))))


# --- Expression fit and OOD correlation (BOOK 7.4, ADR-6, ADR-7) --------------


def oracle_raw_r2(
    oracle_values: Sequence[float] | np.ndarray,
    pred_values: Sequence[float] | np.ndarray,
) -> MetricPair:
    """Raw expression R2 ``1 - SS_res/SS_tot`` (ADR-6).

    ``SS_tot`` is centred on the *oracle* mean. Pass one cell's
    target-mean row for the cell R2, or flattened values over all
    target cells for the ADR-6 pooled R2. Oracle variance zero
    (all oracle values identical) -> UNDEFINED (ADR-2), including
    the perfect-constant-prediction case where both sums are 0.
    R2 is otherwise defined and may be negative.
    """
    oracle = _as_float_list(oracle_values, "oracle_values")
    pred = _as_float_list(pred_values, "pred_values")
    n = _check_same_length(oracle_values=oracle, pred_values=pred)
    if n == 0 or _all_equal(oracle):
        return _undefined()
    mean = math.fsum(oracle) / n
    ss_tot = math.fsum((oracle[g] - mean) ** 2 for g in range(n))
    if ss_tot == 0.0:
        return _undefined()
    ss_res = math.fsum((oracle[g] - pred[g]) ** 2 for g in range(n))
    return _ok(1.0 - ss_res / ss_tot)


def oracle_pearson(
    true_values: Sequence[float] | np.ndarray,
    pred_values: Sequence[float] | np.ndarray,
    min_genes: int = ORACLE_OOD_MIN_GENES,
) -> MetricPair:
    """Pearson ``r`` of paired true/predicted deltas (BOOK 7.4).

    The inputs are the already-selected paired values (for OOD use,
    the support-union genes; see ``oracle_pearson_on_union``).
    ``len < min_genes`` -> UNDEFINED; either side constant (zero
    variance) -> UNDEFINED. The size rule is checked first (ADR-7);
    both failures yield UNDEFINED, so only the reason differs.

    ``r = Sxy / sqrt(Sxx * Syy)`` with two-pass centred sums via
    ``math.fsum``. The result is clamped to ``[-1, 1]`` to absorb a
    possible last-ulp overshoot on perfectly correlated inputs
    (mathematically ``|r| <= 1`` by Cauchy-Schwarz).
    """
    if isinstance(min_genes, bool) or not isinstance(min_genes, int) or min_genes < 1:
        raise ValueError("min_genes must be an int >= 1 (BOOK 7.4)")
    true = _as_float_list(true_values, "true_values")
    pred = _as_float_list(pred_values, "pred_values")
    n = _check_same_length(true_values=true, pred_values=pred)
    if n < min_genes:
        return _undefined()
    if _all_equal(true) or _all_equal(pred):
        return _undefined()
    mean_t = math.fsum(true) / n
    mean_p = math.fsum(pred) / n
    sxy = math.fsum((true[g] - mean_t) * (pred[g] - mean_p) for g in range(n))
    sxx = math.fsum((true[g] - mean_t) ** 2 for g in range(n))
    syy = math.fsum((pred[g] - mean_p) ** 2 for g in range(n))
    if sxx == 0.0 or syy == 0.0:
        return _undefined()
    r = sxy / math.sqrt(sxx * syy)
    r = max(-1.0, min(1.0, r))
    return _ok(r)


def oracle_union_mask(
    *mask_rows: Sequence[bool] | np.ndarray,
) -> list[bool]:
    """Gene-wise OR of support masks (ADR-7 combination union)."""
    if not mask_rows:
        raise ValueError("oracle_union_mask needs at least one mask row")
    masks = [_as_bool_list(row, f"mask_rows[{i}]") for i, row in enumerate(mask_rows)]
    n = _check_same_length(**{f"mask_rows[{i}]": m for i, m in enumerate(masks)})
    return [any(m[g] for m in masks) for g in range(n)]


def oracle_pearson_on_union(
    true_delta_row: Sequence[float] | np.ndarray,
    pred_delta_row: Sequence[float] | np.ndarray,
    union_mask_row: Sequence[bool] | np.ndarray,
    min_genes: int = ORACLE_OOD_MIN_GENES,
    *,
    interaction_unidentifiable: bool = False,
) -> MetricPair:
    """OOD Pearson on a support union (ADR-7), with ADR-13 handling.

    Only union genes enter the correlation; values outside the union
    are ignored entirely. The ``>= min_genes`` rule counts the union
    size. When ``interaction_unidentifiable`` is true (interaction
    combination with ``learnable_interaction=False``, ADR-13), the
    result is ``INTERACTION_UNIDENTIFIABLE`` -- not UNDEFINED and
    never an OOD failure.
    """
    if interaction_unidentifiable:
        return (None, MetricStatus.INTERACTION_UNIDENTIFIABLE)
    true = _as_float_list(true_delta_row, "true_delta_row")
    pred = _as_float_list(pred_delta_row, "pred_delta_row")
    union = _as_bool_list(union_mask_row, "union_mask_row")
    _check_same_length(true_delta_row=true, pred_delta_row=pred, union_mask_row=union)
    selected_true = [true[g] for g in range(len(union)) if union[g]]
    selected_pred = [pred[g] for g in range(len(union)) if union[g]]
    return oracle_pearson(selected_true, selected_pred, min_genes=min_genes)


# --- ADR-5 aggregation helpers (pooled primary, macro Pearson) -----------------


def oracle_pooled_counts(counts_list: Iterable[SignalCounts]) -> SignalCounts:
    """Sum TP/FP/FN/TN over cells (ADR-5 pooled/micro primary)."""
    tp = fp = fn = tn = 0
    seen = False
    for counts in counts_list:
        seen = True
        tp += _check_count(counts.tp, "tp")
        fp += _check_count(counts.fp, "fp")
        fn += _check_count(counts.fn, "fn")
        tn += _check_count(counts.tn, "tn")
    if not seen:
        raise ValueError("oracle_pooled_counts needs at least one cell")
    return SignalCounts(tp=tp, fp=fp, fn=fn, tn=tn)


def oracle_pooled_rmse(
    true_rows: Iterable[Sequence[float] | np.ndarray],
    pred_rows: Iterable[Sequence[float] | np.ndarray],
) -> MetricPair:
    """Pooled delta RMSE: sqrt of the pooled mean square (ADR-5).

    Squared errors are pooled over every gene of every cell (this is
    *not* the macro mean of per-cell RMSE values).
    """
    true_list = list(true_rows)
    pred_list = list(pred_rows)
    if len(true_list) != len(pred_list) or not true_list:
        raise ValueError("true_rows and pred_rows must be non-empty and aligned")
    sse_terms: list[float] = []
    total = 0
    for i, (t_row, p_row) in enumerate(zip(true_list, pred_list)):
        true = _as_float_list(t_row, f"true_rows[{i}]")
        pred = _as_float_list(p_row, f"pred_rows[{i}]")
        n = _check_same_length(**{f"true_rows[{i}]": true, f"pred_rows[{i}]": pred})
        total += n
        sse_terms.extend((pred[g] - true[g]) ** 2 for g in range(n))
    if total == 0:
        return _undefined()
    return _ok(math.sqrt(math.fsum(sse_terms) / total))


def oracle_ood_pearson_macro(
    results: Iterable[MetricPair],
) -> tuple[float | None, MetricStatus, int]:
    """Macro mean of defined additive-combination ``r`` (ADR-5).

    Returns ``(value, status, n_defined)``. UNDEFINED and
    INTERACTION_UNIDENTIFIABLE combinations are excluded from the
    mean (the latter per ADR-13); with no defined combination the
    aggregate is UNDEFINED.
    """
    defined: list[float] = []
    for value, status in results:
        if status is MetricStatus.OK:
            if value is None or not math.isfinite(value):
                raise ValueError("OK Pearson result must carry a finite value")
            defined.append(float(value))
        elif value is not None:
            raise ValueError("non-OK Pearson result must carry value None")
    if not defined:
        return (None, MetricStatus.UNDEFINED, 0)
    return (math.fsum(defined) / len(defined), MetricStatus.OK, len(defined))


# --- Independent truth recomputation (BOOK 7.1) -------------------------------


def _as_float_matrix(values: np.ndarray, name: str, ndim: int) -> list:
    arr = np.asarray(values)
    if arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"{name} must be numeric, got dtype {arr.dtype}")
    if not np.all(np.isfinite(arr.astype(np.float64))):
        raise ValueError(f"{name} must contain only finite values")
    return arr.astype(np.float64).tolist()


def oracle_recompute_truth(
    *,
    gene_baseline: np.ndarray,
    background_loadings: np.ndarray,
    latent_means: np.ndarray,
    context_effects: np.ndarray,
    delta_by_condition: np.ndarray,
    gamma_by_target: np.ndarray,
    omega_by_target: np.ndarray,
    target_context: np.ndarray,
    target_condition: np.ndarray,
    omega_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Recompute oracle truth from injected components (BOOK 7.1).

    With ``mu = gene_baseline`` [G], ``B = background_loadings``
    [G, K], ``m = latent_means`` [C, K], ``h = context_effects``
    [C, G], ``Delta = delta_by_condition`` [P, G] and per-target
    ``Gamma`` / ``Omega`` [T, G]::

        mu0[c, g]       = mu[g] + sum_k B[g, k] * m[c, k] + h[c, g]
        true_delta[t,g] = Delta[cond[t], g] + Gamma[t, g] + Omega[t, g]
        target_mean[t,g]= mu0[ctx[t], g] + true_delta[t, g]
        signal_mask[t,g]= (Delta != 0) or (Gamma != 0) or Omega-support

    The confounding offset ``q`` is deliberately *not* a parameter:
    section 7.1 defines ``q`` as a shift of the observed latent mean
    only, so it can never enter the counterfactual truth. Tests use
    this signature to prove q-exclusion on the confounded preset.

    Omega support: when ``omega_mask`` is supplied it defines the
    Omega part of ``signal_mask`` (the generator's definition);
    otherwise ``omega != 0`` is used, which is equivalent for
    generator runs (Omega values are bounded away from zero exactly
    on their mask).

    Returns ``control_mean`` [C, G], ``target_mean`` [T, G],
    ``true_delta`` [T, G], ``interaction_delta`` [T, G]
    (``Gamma + Omega``), ``signal_mask`` [T, G] and
    ``invariant_mask`` [T, G]. Dot products use ``math.fsum`` over
    explicit loops, so ``control_mean`` may differ from a BLAS
    matrix product by ~1 ulp; ``true_delta`` and the masks are exact.
    """
    mu = _as_float_matrix(gene_baseline, "gene_baseline", 1)
    B = _as_float_matrix(background_loadings, "background_loadings", 2)
    m = _as_float_matrix(latent_means, "latent_means", 2)
    h = _as_float_matrix(context_effects, "context_effects", 2)
    delta = _as_float_matrix(delta_by_condition, "delta_by_condition", 2)
    gamma = _as_float_matrix(gamma_by_target, "gamma_by_target", 2)
    omega = _as_float_matrix(omega_by_target, "omega_by_target", 2)

    G = len(mu)
    if G == 0:
        raise ValueError("gene_baseline must be non-empty")
    if len(B) != G:
        raise ValueError("background_loadings must have one row per gene")
    K = len(B[0])
    if any(len(row) != K for row in B):
        raise ValueError("background_loadings rows must share one length")
    C = len(m)
    if C == 0 or any(len(row) != K for row in m):
        raise ValueError("latent_means must be [C, K] with the loadings' K")
    if len(h) != C or any(len(row) != G for row in h):
        raise ValueError("context_effects must be [C, G]")
    P = len(delta)
    if P == 0 or any(len(row) != G for row in delta):
        raise ValueError("delta_by_condition must be [P, G]")
    T = len(gamma)
    if len(omega) != T or any(len(row) != G for row in gamma + omega):
        raise ValueError("gamma_by_target and omega_by_target must be [T, G]")

    ctx = np.asarray(target_context)
    cond = np.asarray(target_condition)
    if ctx.ndim != 1 or cond.ndim != 1 or len(ctx) != T or len(cond) != T:
        raise ValueError("target_context/target_condition must be [T] index arrays")
    ctx_list = [int(v) for v in ctx.tolist()]
    cond_list = [int(v) for v in cond.tolist()]
    if any(c < 0 or c >= C for c in ctx_list):
        raise ValueError("target_context index out of range")
    if any(p < 0 or p >= P for p in cond_list):
        raise ValueError("target_condition index out of range")

    omega_support: list[list[bool]] | None = None
    if omega_mask is not None:
        om = np.asarray(omega_mask)
        if om.shape != (T, G):
            raise ValueError(f"omega_mask must be [T, G] = {(T, G)}, got {om.shape}")
        omega_support = [[bool(v) for v in row] for row in om.tolist()]

    # mu0[c, g] = mu[g] + B[g] . m[c] + h[c, g]  (BOOK 7.1)
    control_mean: list[list[float]] = []
    for c in range(C):
        row: list[float] = []
        for g in range(G):
            dot = math.fsum(B[g][k] * m[c][k] for k in range(K))
            row.append(mu[g] + dot + h[c][g])
        control_mean.append(row)

    true_delta: list[list[float]] = []
    interaction_delta: list[list[float]] = []
    signal_mask: list[list[bool]] = []
    target_mean: list[list[float]] = []
    for t in range(T):
        c = ctx_list[t]
        p = cond_list[t]
        delta_row: list[float] = []
        inter_row: list[float] = []
        mask_row: list[bool] = []
        mean_row: list[float] = []
        for g in range(G):
            main = delta[p][g]
            inter = gamma[t][g] + omega[t][g]
            total = main + gamma[t][g] + omega[t][g]
            if omega_support is not None:
                in_omega = omega_support[t][g]
            else:
                in_omega = omega[t][g] != 0.0
            delta_row.append(total)
            inter_row.append(inter)
            mask_row.append(main != 0.0 or gamma[t][g] != 0.0 or in_omega)
            mean_row.append(control_mean[c][g] + total)
        true_delta.append(delta_row)
        interaction_delta.append(inter_row)
        signal_mask.append(mask_row)
        target_mean.append(mean_row)

    signal_arr = np.array(signal_mask, dtype=bool).reshape(T, G)
    return {
        "control_mean": np.array(control_mean, dtype=np.float64).reshape(C, G),
        "target_mean": np.array(target_mean, dtype=np.float64).reshape(T, G),
        "true_delta": np.array(true_delta, dtype=np.float64).reshape(T, G),
        "interaction_delta": np.array(interaction_delta, dtype=np.float64).reshape(T, G),
        "signal_mask": signal_arr,
        "invariant_mask": ~signal_arr,
    }
