"""T005 tests: production metrics/audit vs the independent oracle.

Agreement strategy (task contract): expected values come from
``tests/oracle_reference.py`` (plain-loop first-principles
implementation, T004) applied to the same inputs; production outputs
from ``perturbationsplit.core.metrics`` / ``core.audit`` must match
exactly in status and to 1e-12 in value. The 25 hand cases reuse the
hand-case inputs of ``test_oracle_reference.py``; scenario tests use
generator presets with exact-oracle, baseline-only, leaky,
sign-flipped, additive-composer and interaction predictions.

Anchors: PROJECT_BOOK.md 7.3 (matched-control delta), 7.4 (metrics),
8 (thresholds); ADR-2..7, ADR-12/12A, ADR-13, ADR-20.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from perturbationsplit.core.audit import (
    SIGN_FLIP_MIN_SUPPORT,
    classify_failures,
    evaluate_run,
)
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.metrics import (
    SignalCounts,
    aggregate_cell_metrics,
    aggregate_ood_pearson,
    align_pred_means,
    background_fpr,
    background_leakage_ratio,
    compute_cell_metrics,
    compute_pred_delta,
    delta_rmse,
    ood_pearson_r,
    pearson_r,
    raw_expression_r2,
    signal_counts,
    signal_f1,
    signal_precision,
    signal_recall,
    sign_accuracy,
    support_union,
)
from perturbationsplit.core.types import (
    AggregateMetrics,
    FailureFlag,
    MetricResult,
    MetricStatus,
    Preset,
    Report,
    SplitKind,
    Thresholds,
)

from oracle_reference import (
    ORACLE_BLR_EPSILON,
    ORACLE_OOD_MIN_GENES,
    ORACLE_TAU_DEFAULT,
    SignalCounts as OracleCounts,
    oracle_blr,
    oracle_delta_rmse,
    oracle_f1,
    oracle_f1_from_counts,
    oracle_fpr,
    oracle_fpr_from_counts,
    oracle_ood_pearson_macro,
    oracle_pearson,
    oracle_pearson_on_union,
    oracle_pooled_counts,
    oracle_pooled_rmse,
    oracle_precision,
    oracle_precision_from_counts,
    oracle_raw_r2,
    oracle_recall,
    oracle_recall_from_counts,
    oracle_recompute_truth,
    oracle_sign_accuracy,
    oracle_signal_counts,
    oracle_union_mask,
)

OK = MetricStatus.OK
UNDEF = MetricStatus.UNDEFINED
IU = MetricStatus.INTERACTION_UNIDENTIFIABLE
TAU = 0.25
THRESHOLDS = Thresholds()


def assert_agrees(prod: MetricResult, oracle_pair) -> None:
    """Production MetricResult must match the oracle (value, status) pair."""
    value, status = oracle_pair
    assert prod.status is status, (prod, oracle_pair)
    if status is OK:
        assert prod.value is not None and math.isfinite(prod.value)
        assert prod.value == pytest.approx(value, rel=1e-12, abs=1e-12)
    else:
        assert prod.value is None  # UNDEFINED is never 0 (ADR-2)


def assert_cell_agreement(true, pred, mask, *, tau=TAU, epsilon=ORACLE_BLR_EPSILON):
    """All row metrics of one cell agree with the oracle."""
    prod_counts = signal_counts(pred, mask, tau)
    oracle_counts = oracle_signal_counts(true, pred, mask, tau)
    assert prod_counts == SignalCounts(*oracle_counts)
    assert_agrees(signal_precision(prod_counts.tp, prod_counts.fp),
                  oracle_precision(true, pred, mask, tau))
    assert_agrees(signal_recall(prod_counts.tp, prod_counts.fn),
                  oracle_recall(true, pred, mask, tau))
    assert_agrees(signal_f1(prod_counts.tp, prod_counts.fp, prod_counts.fn),
                  oracle_f1(true, pred, mask, tau))
    assert_agrees(background_fpr(prod_counts.fp, prod_counts.tn),
                  oracle_fpr(true, pred, mask, tau))
    assert_agrees(background_leakage_ratio(pred, mask, epsilon),
                  oracle_blr(pred, mask, epsilon))
    assert_agrees(delta_rmse(true, pred), oracle_delta_rmse(true, pred))
    assert_agrees(sign_accuracy(true, pred, mask),
                  oracle_sign_accuracy(true, pred, mask))


# --- Hand cases 1-12: cell metrics on the T004 hand inputs ---------------------

HAND_CELLS = [
    # (case, true, pred, mask)
    (1, [1.0, -2.0, 0.0, 0.0, 0.0, 0.0], [1.0, -2.0, 0.0, 0.0, 0.0, 0.0],
     [True, True, False, False, False, False]),
    (2, [1.0, -2.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 6,
     [True, True, False, False, False, False]),
    (3, [1.0, 0.0, 0.0, 0.0], [0.0, 0.5, -0.5, 0.3],
     [True, False, False, False]),
    (4, [1.0, 1.0, 1.0, 0.0], [0.25, -0.25, 0.24, 0.25],
     [True, True, True, False]),
    (5, [2.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
     [1.0, -0.5, 0.1, 0.0, 0.4, 0.0, -0.2, 0.1],
     [True, True, True, True, False, False, False, False]),
    (6, [0.0, 0.0, 0.0, 0.0], [0.0, 0.1, -0.2, 0.0],
     [False, False, False, False]),
    (7, [0.0, 0.0, 0.0, 0.0], [0.5, 0.0, -0.3, 0.1],
     [False, False, False, False]),
    (8, [1.0, -1.0, 2.0, 0.0], [0.2, -0.2, 0.24, 0.1],
     [True, True, True, False]),
    (9, [1.0, -2.0, 0.5], [1.0, 0.0, 0.25], [True, True, True]),
    (11, [2.0, -1.0, 3.0, 0.0], [0.0, -0.5, 0.0, 9.0],
     [True, True, True, False]),
    (12, [1.0, -2.0, 3.0, 0.0], [-1.0, 2.0, -3.0, 0.0],
     [True, True, True, False]),
]


@pytest.mark.parametrize("case,true,pred,mask", HAND_CELLS,
                         ids=[f"hand{c:02d}" for c, *_ in HAND_CELLS])
def test_hand_cell_agreement(case, true, pred, mask):
    assert_cell_agreement(true, pred, mask)


def test_hand04_tau_boundary_probes():
    # |pred| == tau is predicted support; just below is not (BOOK 7.4).
    assert signal_counts([0.25], [True], TAU).tp == 1
    assert signal_counts([-0.25], [True], TAU).tp == 1
    assert signal_counts([0.249999], [True], TAU).fn == 1
    assert signal_counts([-0.249999], [True], TAU).fn == 1
    for value in (0.25, -0.25, 0.249999, -0.249999):
        assert signal_counts([value], [True], TAU) == SignalCounts(
            *oracle_signal_counts([1.0], [value], [True], TAU))


def test_hand10_blr_agreement():
    mask = [True, True, False, False]
    assert_agrees(background_leakage_ratio([1.0, -3.0, 0.5, 0.5], mask),
                  oracle_blr([1.0, -3.0, 0.5, 0.5], mask))
    assert_agrees(background_leakage_ratio([2.0, -1.0, 0.0, 0.0], mask),
                  oracle_blr([2.0, -1.0, 0.0, 0.0], mask))
    assert_agrees(background_leakage_ratio([5.0, 5.0], [False, False]),
                  oracle_blr([5.0, 5.0], [False, False]))
    assert_agrees(
        background_leakage_ratio([1.0, -3.0, 0.5, 0.5], mask, epsilon=0.5),
        oracle_blr([1.0, -3.0, 0.5, 0.5], mask, epsilon=0.5))


def test_hand13_rmse_agreement():
    for true, pred in (
        ([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]),
        ([0.0, 0.0], [3.0, 4.0]),
        ([5.0, -7.0], [5.0, -7.0]),
        ([], []),
    ):
        assert_agrees(delta_rmse(true, pred), oracle_delta_rmse(true, pred))


def test_hand14_15_raw_r2_agreement():
    oracle = [1.0, 2.0, 3.0, 4.0]
    for pred in (oracle, [2.5] * 4, [4.0, 3.0, 2.0, 1.0]):
        assert_agrees(raw_expression_r2(oracle, pred), oracle_raw_r2(oracle, pred))
    assert_agrees(raw_expression_r2([0.0, 2.0], [0.0, 1.0]),
                  oracle_raw_r2([0.0, 2.0], [0.0, 1.0]))
    assert_agrees(
        raw_expression_r2([2.0, 4.0, 6.0, 8.0], [2.0, 4.0, 6.0, 10.0]),
        oracle_raw_r2([2.0, 4.0, 6.0, 8.0], [2.0, 4.0, 6.0, 10.0]))
    # Zero-variance oracle -> UNDEFINED, including the perfect constant fit.
    for o, p in (([2.0, 2.0, 2.0], [2.0, 2.0, 3.0]),
                 ([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]),
                 ([0.1, 0.1, 0.1], [0.1, 0.2, 0.1]),
                 ([5.0], [5.0]), ([], [])):
        assert_agrees(raw_expression_r2(o, p), oracle_raw_r2(o, p))


def test_hand16_17_pearson_agreement():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    for y in ([3.0, 5.0, 7.0, 9.0, 11.0], [11.0, 9.0, 7.0, 5.0, 3.0],
              [2.0, 4.0, 5.0, 4.0, 5.0], [7.0] * 5):
        assert_agrees(pearson_r(x, y), oracle_pearson(x, y))
    assert_agrees(
        pearson_r([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 5.0]),
        oracle_pearson([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 5.0]))
    assert_agrees(
        pearson_r([-2.0, -1.0, 0.0, 1.0, 2.0], [1.0, -1.0, 0.0, -1.0, 1.0]),
        oracle_pearson([-2.0, -1.0, 0.0, 1.0, 2.0], [1.0, -1.0, 0.0, -1.0, 1.0]))
    assert_agrees(pearson_r([2.0] * 5, x), oracle_pearson([2.0] * 5, x))
    assert_agrees(pearson_r([2.0] * 5, [7.0] * 5), oracle_pearson([2.0] * 5, [7.0] * 5))


def test_hand18_19_pearson_union_agreement():
    assert_agrees(
        pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]),
        oracle_pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]))
    assert_agrees(
        pearson_r([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], min_genes=4),
        oracle_pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], min_genes=4))
    true = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    pred = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    for union in ([True] * 4 + [False] * 2, [True] * 5 + [False]):
        assert_agrees(ood_pearson_r(true, pred, union, THRESHOLDS),
                      oracle_pearson_on_union(true, pred, union))
    # Union genes only: wild off-union values must not affect r.
    true8 = [1.0, 2.0, 3.0, 4.0, 5.0, 100.0, -100.0, 0.0]
    pred8 = [3.0, 5.0, 7.0, 9.0, 11.0, -999.0, 999.0, 0.0]
    m1 = [True, True, False, False, False, False, False, False]
    m2 = [False, False, True, True, True, False, False, False]
    prod_union = support_union(m1, m2)
    assert prod_union.tolist() == oracle_union_mask(m1, m2)
    assert_agrees(ood_pearson_r(true8, pred8, prod_union, THRESHOLDS),
                  oracle_pearson_on_union(true8, pred8, oracle_union_mask(m1, m2)))


def test_hand20_interaction_and_macro_agreement():
    true = [1.0, 2.0, 3.0, 4.0, 5.0]
    pred = [3.0, 5.0, 7.0, 9.0, 11.0]
    result = ood_pearson_r(true, pred, [True] * 5, THRESHOLDS,
                           interaction_unidentifiable=True)
    assert result.status is IU and result.value is None
    assert_agrees(result, oracle_pearson_on_union(
        true, pred, [True] * 5, interaction_unidentifiable=True))
    prod_results = [MetricResult.ok(0.8), MetricResult.undefined(),
                    MetricResult.ok(1.0), MetricResult.interaction_unidentifiable(),
                    MetricResult.ok(-0.4)]
    oracle_pairs = [(0.8, OK), (None, UNDEF), (1.0, OK), (None, IU), (-0.4, OK)]
    prod_agg, prod_n = aggregate_ood_pearson(prod_results)
    oracle_value, oracle_status, oracle_n = oracle_ood_pearson_macro(oracle_pairs)
    assert prod_n == oracle_n == 3
    assert_agrees(prod_agg, (oracle_value, oracle_status))
    prod_agg, prod_n = aggregate_ood_pearson([MetricResult.undefined()])
    assert prod_agg.status is UNDEF and prod_n == 0


def _bundles_for_rows(true_rows, pred_rows, mask_rows, targets):
    true = np.array(true_rows, dtype=float)
    pred = np.array(pred_rows, dtype=float)
    mask = np.array(mask_rows, dtype=bool)
    zeros = np.zeros_like(true)
    return compute_cell_metrics(
        targets=targets, true_delta=true, pred_delta=pred, signal_mask=mask,
        oracle_target_mean=zeros, pred_target_mean=zeros, thresholds=THRESHOLDS)


def test_hand21_pooled_aggregation_agreement():
    # Cell A counts (2,1,1,4), cell B counts (1,0,2,5) on G=8 rows.
    mask = [True, True, True, False, False, False, False, False]
    true_row = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    bundles = _bundles_for_rows(
        [true_row, true_row],
        [[1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
         [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
        [mask, mask],
        [("CTX_A", "PERT_A"), ("CTX_A", "PERT_B")])
    assert bundles[0].counts == SignalCounts(2, 1, 1, 4)
    assert bundles[1].counts == SignalCounts(1, 0, 2, 5)
    zeros = np.zeros((2, 8))
    aggregate = aggregate_cell_metrics(
        bundles, oracle_target_mean=zeros, pred_target_mean=zeros,
        thresholds=THRESHOLDS)
    pooled = oracle_pooled_counts([OracleCounts(2, 1, 1, 4), OracleCounts(1, 0, 2, 5)])
    assert aggregate.pooled_counts == SignalCounts(*pooled)
    assert_agrees(aggregate.pooled.signal_precision,
                  oracle_precision_from_counts(pooled.tp, pooled.fp))
    assert_agrees(aggregate.pooled.signal_recall,
                  oracle_recall_from_counts(pooled.tp, pooled.fn))
    assert_agrees(aggregate.pooled.signal_f1,
                  oracle_f1_from_counts(pooled.tp, pooled.fp, pooled.fn))
    assert_agrees(aggregate.pooled.background_fpr,
                  oracle_fpr_from_counts(pooled.fp, pooled.tn))
    # Macro is the secondary basis and differs from pooled here (7/12 vs 3/5).
    assert aggregate.macro["signal_f1"].value == pytest.approx(7 / 12, rel=1e-12)
    assert aggregate.pooled.signal_f1.value == pytest.approx(3 / 5, rel=1e-12)
    # Pooled RMSE: production cells share one gene set, so the hand
    # rows are equalized to G=3 (SSE 25 and 4, total 29 over 6 genes);
    # the oracle pooled helper on the same rows is the expectation.
    bundles_rmse = _bundles_for_rows(
        [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
        [[3.0, 4.0, 0.0], [1.0, 2.0, 5.0]],
        [[False] * 3, [False] * 3],
        [("CTX_A", "PERT_A"), ("CTX_A", "PERT_B")])
    aggregate_rmse = aggregate_cell_metrics(
        bundles_rmse, oracle_target_mean=np.zeros((2, 3)),
        pred_target_mean=np.zeros((2, 3)), thresholds=THRESHOLDS)
    assert_agrees(
        aggregate_rmse.pooled.delta_rmse,
        oracle_pooled_rmse([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
                           [[3.0, 4.0, 0.0], [1.0, 2.0, 5.0]]))
    assert aggregate_rmse.pooled.delta_rmse.value == pytest.approx(
        math.sqrt(29 / 6), rel=1e-12)


def test_hand22_count_form_edge_table_agreement():
    for tp, fp, fn in ((0, 0, 0), (0, 0, 3), (0, 2, 0), (1, 0, 0), (3, 1, 1), (2, 2, 2)):
        assert_agrees(signal_f1(tp, fp, fn), oracle_f1_from_counts(tp, fp, fn))
    for tp, fp in ((0, 0), (0, 5), (3, 1)):
        assert_agrees(signal_precision(tp, fp), oracle_precision_from_counts(tp, fp))
    for tp, fn in ((0, 0), (0, 4), (3, 1)):
        assert_agrees(signal_recall(tp, fn), oracle_recall_from_counts(tp, fn))
    for fp, tn in ((0, 0), (1, 3)):
        assert_agrees(background_fpr(fp, tn), oracle_fpr_from_counts(fp, tn))


def test_hand23_tau_parameter_agreement():
    true, mask, pred = [1.0, 0.0], [True, False], [0.3, 0.6]
    for tau in (0.25, 0.50):
        assert signal_counts(pred, mask, tau) == SignalCounts(
            *oracle_signal_counts(true, pred, mask, tau))


def test_hand24_recomputed_truth_cell_agreement():
    # Hand-built components (same fixture as T004 hand case 24); the
    # oracle recomputation supplies truth, production must agree on
    # every row for exact and baseline-only predictions.
    out = oracle_recompute_truth(
        gene_baseline=np.array([1.0, 2.0, 3.0]),
        background_loadings=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        latent_means=np.array([[1.0, 2.0], [0.0, 1.0]]),
        context_effects=np.array([[0.5, 0.0, -0.5], [1.0, 1.0, 1.0]]),
        delta_by_condition=np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, -1.0], [0.5, 0.0, -1.0]]),
        gamma_by_target=np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]),
        omega_by_target=np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.75, 0.0]]),
        target_context=np.array([0, 0, 1, 0]),
        target_condition=np.array([0, 1, 1, 2]),
    )
    for t in range(4):
        true, mask = out["true_delta"][t], out["signal_mask"][t]
        assert_cell_agreement(true, true, mask)
        assert_cell_agreement(true, np.zeros(3), mask)
        assert_agrees(
            raw_expression_r2(out["target_mean"][t], out["target_mean"][t]),
            oracle_raw_r2(out["target_mean"][t], out["target_mean"][t]))
        baseline_mean = out["control_mean"][ [0, 0, 1, 0][t] ]
        assert_agrees(
            raw_expression_r2(out["target_mean"][t], baseline_mean),
            oracle_raw_r2(out["target_mean"][t], baseline_mean))


def test_hand25_production_defaults_match_oracle_constants():
    assert THRESHOLDS.tau_pred == ORACLE_TAU_DEFAULT == 0.25
    assert THRESHOLDS.blr_epsilon == ORACLE_BLR_EPSILON == 1e-12
    assert THRESHOLDS.ood_min_genes == ORACLE_OOD_MIN_GENES == 5


# --- Input validation: fail closed with ValueError -------------------------------


def test_validation_fails_closed():
    with pytest.raises(ValueError, match="shape mismatch"):
        signal_counts([1.0, 2.0], [True], TAU)
    with pytest.raises(ValueError, match="finite"):
        delta_rmse([float("nan")], [0.0])
    with pytest.raises(ValueError, match="finite"):
        delta_rmse([float("inf")], [0.0])
    with pytest.raises(ValueError):
        signal_counts([1.0], [True], 0.0)
    with pytest.raises(ValueError):
        background_leakage_ratio([1.0], [True], epsilon=0.0)
    with pytest.raises(ValueError):
        pearson_r([1.0] * 5, [1.0] * 5, min_genes=0)
    with pytest.raises(ValueError):
        signal_f1(-1, 0, 0)
    with pytest.raises(ValueError):
        signal_counts([1.0], [2], TAU)  # mask values must be bool or 0/1
    with pytest.raises(ValueError):
        signal_counts([1.0], [1.0], TAU)  # float masks rejected
    with pytest.raises(ValueError, match="shape mismatch"):
        compute_cell_metrics(
            targets=[("CTX_A", "PERT_A")],
            true_delta=np.zeros((1, 3)), pred_delta=np.zeros((1, 4)),
            signal_mask=np.zeros((1, 3), dtype=bool),
            oracle_target_mean=np.zeros((1, 3)), pred_target_mean=np.zeros((1, 3)),
            thresholds=THRESHOLDS)
    with pytest.raises(ValueError, match="finite"):
        compute_cell_metrics(
            targets=[("CTX_A", "PERT_A")],
            true_delta=np.array([[np.nan, 0.0]]), pred_delta=np.zeros((1, 2)),
            signal_mask=np.zeros((1, 2), dtype=bool),
            oracle_target_mean=np.zeros((1, 2)), pred_target_mean=np.zeros((1, 2)),
            thresholds=THRESHOLDS)


# --- compute_pred_delta (BOOK 7.3) -----------------------------------------------


def _run_and_pred(preset=Preset.SPARSE_SIGNAL):
    run = generate(preset_config(preset))
    pred = {(t.context_id, t.condition_id): run.oracle["target_mean"][i]
            for i, t in enumerate(run.targets)}
    return run, pred


def test_compute_pred_delta_matched_control():
    run, pred = _run_and_pred()
    delta = compute_pred_delta(pred, run.targets)
    assert delta.shape == run.oracle["true_delta"].shape
    assert np.allclose(delta, run.oracle["true_delta"], rtol=0, atol=1e-12)
    # CTRL targets get an exact zero row.
    for i, target in enumerate(run.targets):
        if target.condition_id == "CTRL":
            assert np.array_equal(delta[i], np.zeros(delta.shape[1]))
    # Dict and aligned-array forms agree.
    aligned = align_pred_means(pred, run.targets)
    assert np.array_equal(compute_pred_delta(aligned, run.targets), delta)
    # A per-context constant offset cancels in the matched delta.
    offset = {key: row + (5.0 if key[0] == "CTX_A" else -3.0)
              for key, row in pred.items()}
    assert np.allclose(compute_pred_delta(offset, run.targets), delta,
                       rtol=0, atol=1e-12)


def test_compute_pred_delta_missing_rows_raise():
    run, pred = _run_and_pred()
    missing_ctrl = {k: v for k, v in pred.items() if k != ("CTX_A", "CTRL")}
    with pytest.raises(ValueError, match="missing a prediction row"):
        compute_pred_delta(missing_ctrl, run.targets)
    targets_no_ctrl = [t for t in run.targets
                       if not (t.context_id == "CTX_A" and t.condition_id == "CTRL")]
    pred_no_ctrl = {k: v for k, v in pred.items() if k != ("CTX_A", "CTRL")}
    with pytest.raises(ValueError, match="missing CTRL"):
        compute_pred_delta(pred_no_ctrl, targets_no_ctrl)
    bad = dict(pred)
    bad[("CTX_A", "PERT_A")] = np.full(3, np.nan)
    with pytest.raises(ValueError, match="finite|genes"):
        compute_pred_delta(bad, run.targets)


# --- Generator preset scenarios ----------------------------------------------------


def _pred_from_delta(run, delta_fn):
    """pred_mean dict: control_mean[ctx] + delta_fn(t, true_row, mask_row)."""
    control = run.oracle["control_mean"]
    target_context = run.oracle["target_context"]
    pred = {}
    for i, target in enumerate(run.targets):
        delta = delta_fn(i, run.oracle["true_delta"][i], run.oracle["signal_mask"][i])
        pred[(target.context_id, target.condition_id)] = (
            control[int(target_context[i])] + delta)
    return pred


def _bundle(result, context_id, condition_id):
    for bundle in result.cell_bundles:
        if bundle.context_id == context_id and bundle.condition_id == condition_id:
            return bundle
    raise AssertionError(f"cell {context_id}/{condition_id} missing")


@pytest.mark.parametrize("preset", list(Preset))
def test_exact_oracle_presets(preset):
    """BOOK 8 exact-oracle gate: F1=1, FPR=0, RMSE<=1e-10, OOD r=1."""
    run, pred = _run_and_pred(preset)
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    assert pooled.signal_f1.status is OK and pooled.signal_f1.value == 1.0
    assert pooled.signal_precision.value == 1.0
    assert pooled.signal_recall.value == 1.0
    assert pooled.background_fpr.value == 0.0
    assert pooled.delta_rmse.value <= THRESHOLDS.exact_oracle_rmse_max
    assert pooled.sign_accuracy.value == 1.0
    assert pooled.background_leakage_ratio.value == 0.0
    assert pooled.raw_expression_r2.value == pytest.approx(1.0, rel=1e-12)
    assert result.failure_flags == ()
    n_combos = 12  # 2 contexts x 6 pairwise combinations (ADR-9)
    assert result.aggregate.ood_n_total == n_combos
    if preset is Preset.INTERACTION_OOD:
        # ADR-13: combos are INTERACTION_UNIDENTIFIABLE, OOD aggregate
        # UNDEFINED, and no OOD_FAIL is raised.
        assert pooled.ood_additive_pearson_r.status is UNDEF
        assert result.aggregate.ood_n_defined == 0
        assert FailureFlag.OOD_FAIL not in result.failure_flags
    else:
        assert pooled.ood_additive_pearson_r.value == pytest.approx(1.0, rel=1e-12)
        assert result.aggregate.ood_n_defined == n_combos


def test_exact_oracle_full_cell_oracle_agreement():
    """Every cell metric of an exact-oracle run agrees with the oracle."""
    run, pred = _run_and_pred(Preset.ADDITIVE_OOD)
    result = evaluate_run(run, pred)
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    target_index = {(t.context_id, t.condition_id): i for i, t in enumerate(run.targets)}
    for i, bundle in enumerate(result.cell_bundles):
        true = run.oracle["true_delta"][i]
        mask = run.oracle["signal_mask"][i]
        pred_delta = compute_pred_delta(pred, run.targets)[i]
        assert_cell_agreement(true, pred_delta, mask)
        assert_agrees(
            bundle.metrics["raw_expression_r2"],
            oracle_raw_r2(run.oracle["target_mean"][i], pred[(bundle.context_id, bundle.condition_id)]))
        spec = catalog[bundle.condition_id]
        if len(spec.components) == 2:
            union = oracle_union_mask(*[
                run.oracle["signal_mask"][target_index[(bundle.context_id, c)]]
                for c in spec.components])
            assert_agrees(bundle.metrics["ood_pearson_r"],
                          oracle_pearson_on_union(true, pred_delta, union))
            assert bundle.ood_union_size == int(np.count_nonzero(union))
        else:
            assert "ood_pearson_r" not in bundle.metrics
    # Pooled aggregates agree with oracle pooling helpers.
    oracle_counts = oracle_pooled_counts([
        oracle_signal_counts(run.oracle["true_delta"][i],
                             compute_pred_delta(pred, run.targets)[i],
                             run.oracle["signal_mask"][i], TAU)
        for i in range(len(run.targets))])
    assert result.aggregate.pooled_counts == SignalCounts(*oracle_counts)
    assert_agrees(
        result.aggregate.pooled.raw_expression_r2,
        oracle_raw_r2(run.oracle["target_mean"].ravel(),
                      align_pred_means(pred, run.targets).ravel()))
    # ADR-21: pooled delta RMSE pools perturbed cells only.
    perturbed_rows = [i for i, t in enumerate(run.targets) if t.condition_id != "CTRL"]
    assert_agrees(
        result.aggregate.pooled.delta_rmse,
        oracle_pooled_rmse(run.oracle["true_delta"][perturbed_rows],
                           compute_pred_delta(pred, run.targets)[perturbed_rows]))


def test_perturbed_predictions_oracle_agreement_sweep():
    """Agreement holds away from the exact-oracle corner (noisy deltas)."""
    run = generate(preset_config(Preset.SPARSE_SIGNAL))
    rng = np.random.default_rng(0)
    noise = rng.normal(0.0, 0.4, size=run.oracle["true_delta"].shape)
    pred = _pred_from_delta(
        run, lambda i, true, mask: 0.7 * true + noise[i])
    result = evaluate_run(run, pred)
    pred_delta = compute_pred_delta(pred, run.targets)
    for i, bundle in enumerate(result.cell_bundles):
        true, mask = run.oracle["true_delta"][i], run.oracle["signal_mask"][i]
        assert_cell_agreement(true, pred_delta[i], mask)
        assert_agrees(
            bundle.metrics["raw_expression_r2"],
            oracle_raw_r2(run.oracle["target_mean"][i],
                          align_pred_means(pred, run.targets)[i]))
    pooled_counts = oracle_pooled_counts([
        oracle_signal_counts(run.oracle["true_delta"][i], pred_delta[i],
                             run.oracle["signal_mask"][i], TAU)
        for i in range(len(run.targets))])
    assert result.aggregate.pooled_counts == SignalCounts(*pooled_counts)
    assert_agrees(result.aggregate.pooled.signal_f1,
                  oracle_f1_from_counts(pooled_counts.tp, pooled_counts.fp, pooled_counts.fn))
    # ADR-21: pooled delta RMSE pools perturbed cells only (CTRL
    # pred-delta is identically 0 and would dilute the error).
    perturbed_rows = [i for i, t in enumerate(run.targets) if t.condition_id != "CTRL"]
    assert_agrees(result.aggregate.pooled.delta_rmse,
                  oracle_pooled_rmse(run.oracle["true_delta"][perturbed_rows],
                                     pred_delta[perturbed_rows]))


def test_baseline_only_background_dominant_flags():
    """BOOK 8 witness: R2>=0.90 with F1=0 exposes background dominance."""
    run = generate(preset_config(Preset.BACKGROUND_DOMINANT))
    pred = _pred_from_delta(run, lambda i, true, mask: np.zeros_like(true))
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    assert pooled.signal_f1.value == 0.0
    assert pooled.raw_expression_r2.value >= THRESHOLDS.baseline_only_r2_min
    assert pooled.background_fpr.value == 0.0
    assert FailureFlag.BACKGROUND_DOMINATED in result.failure_flags
    assert FailureFlag.PERTURBATION_SIGNAL_MISSED in result.failure_flags
    assert FailureFlag.BACKGROUND_LEAKAGE not in result.failure_flags
    # ADR-12A: an all-zero prediction has no direction, so SIGN_FLIP
    # must not fire even though the sign_accuracy metric itself is
    # still 0 (ADR-3 unchanged: pred=0 on S counts as wrong).
    assert pooled.sign_accuracy.value == 0.0
    assert all(b.n_supported_pred == 0 for b in result.cell_bundles)
    assert FailureFlag.SIGN_FLIP not in result.failure_flags
    assert FailureFlag.SIGN_FLIP not in result.failure_evidence
    # OOD Pearson is UNDEFINED (constant predicted delta), but
    # ADR-22 (T014/F2) records the zero-variance failure mode as
    # OOD_FAIL: the two witness flags plus OOD_FAIL.
    assert result.failure_flags == (
        FailureFlag.BACKGROUND_DOMINATED,
        FailureFlag.PERTURBATION_SIGNAL_MISSED,
        FailureFlag.OOD_FAIL,
    )
    assert pooled.ood_additive_pearson_r.status is UNDEF
    assert FailureFlag.OOD_FAIL in result.failure_flags
    ood_evidence = result.failure_evidence[FailureFlag.OOD_FAIL]
    assert ood_evidence["triggers"] == ["zero_variance_predictions"]
    assert ood_evidence["zero_variance_cells"]
    evidence = result.failure_evidence[FailureFlag.BACKGROUND_DOMINATED]
    assert evidence["raw_expression_r2"] == pytest.approx(
        pooled.raw_expression_r2.value, rel=1e-12)
    assert evidence["signal_f1"] == 0.0
    # Oracle witness agreement on the pooled quantities.
    assert_agrees(
        pooled.raw_expression_r2,
        oracle_raw_r2(run.oracle["target_mean"].ravel(),
                      align_pred_means(pred, run.targets).ravel()))


def test_leaky_predictions_flag_background_leakage():
    run = generate(preset_config(Preset.SPARSE_SIGNAL))

    def leaky_delta(i, true, mask):
        # Inject |delta| = 0.5 >= tau on invariant genes of perturbed
        # rows only; the CTRL row must stay clean or the matched
        # subtraction would cancel the leak (BOOK 7.3).
        if run.targets[i].condition_id == "CTRL":
            return np.zeros_like(true)
        return true + 0.5 * (~mask)

    pred = _pred_from_delta(run, leaky_delta)
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    # Every perturbed cell leaks on all invariant genes (cell FPR 1).
    # ADR-21: the pooled FPR pools perturbed cells only, so it is
    # exactly 1.0 (CTRL true negatives no longer dilute it).
    assert _bundle(result, "CTX_A", "PERT_A").metrics["background_fpr"].value == 1.0
    oracle_counts = oracle_pooled_counts([
        oracle_signal_counts(run.oracle["true_delta"][i],
                             compute_pred_delta(pred, run.targets)[i],
                             run.oracle["signal_mask"][i], TAU)
        for i, t in enumerate(run.targets) if t.condition_id != "CTRL"])
    assert_agrees(pooled.background_fpr,
                  oracle_fpr_from_counts(oracle_counts.fp, oracle_counts.tn))
    assert pooled.background_fpr.value > THRESHOLDS.background_fpr_max
    assert FailureFlag.BACKGROUND_LEAKAGE in result.failure_flags
    assert FailureFlag.SIGN_FLIP not in result.failure_flags  # support signs intact
    evidence = result.failure_evidence[FailureFlag.BACKGROUND_LEAKAGE]
    assert evidence["background_fpr"] == pytest.approx(
        pooled.background_fpr.value, rel=1e-12)
    assert evidence["cells_above_threshold"]


def test_sign_flipped_predictions_flag_sign_flip():
    run = generate(preset_config(Preset.SPARSE_SIGNAL))
    pred = _pred_from_delta(run, lambda i, true, mask: -true)
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    # Support is perfectly recovered (F1=1) yet every direction is wrong.
    assert pooled.signal_f1.value == 1.0
    assert pooled.background_fpr.value == 0.0
    assert pooled.sign_accuracy.value == 0.0
    assert FailureFlag.SIGN_FLIP in result.failure_flags
    assert FailureFlag.PERTURBATION_SIGNAL_MISSED not in result.failure_flags
    evidence = result.failure_evidence[FailureFlag.SIGN_FLIP]
    assert evidence["min_supported_pred"] == SIGN_FLIP_MIN_SUPPORT
    assert evidence["tau_pred"] == THRESHOLDS.tau_pred
    assert evidence["cells"]
    assert all(c["sign_accuracy"] == 0.0 for c in evidence["cells"])
    # ADR-12A evidence: every firing cell has >= 5 supported S genes
    # and zero sign accuracy among them.
    assert all(c["n_supported_pred"] >= SIGN_FLIP_MIN_SUPPORT
               for c in evidence["cells"])
    assert all(c["sign_accuracy_supported"] == 0.0 for c in evidence["cells"])
    assert all(c["support_size"] >= SIGN_FLIP_MIN_SUPPORT for c in evidence["cells"])


def _flip_classification(rows):
    """classify_failures on hand rows: (true, pred, mask) per cell."""
    bundles = _bundles_for_rows(
        [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
        [("CTX_A", f"PERT_{chr(65 + i)}") for i in range(len(rows))])
    return bundles, classify_failures(bundles, AggregateMetrics(), THRESHOLDS)


def test_sign_flip_requires_five_supported_genes_adr12a():
    # Six S genes, all true +1. Four supported opposite-sign
    # predictions plus two zero predictions: overall sign accuracy
    # is 0 on a 6-gene support (the old ADR-12 trigger fired), but
    # only 4 S genes carry a supported prediction, so ADR-12A does
    # not fire.
    mask = [True] * 6 + [False] * 2
    true = [1.0] * 6 + [0.0] * 2
    pred4 = [-1.0] * 4 + [0.0] * 4
    bundles, classification = _flip_classification([(true, pred4, mask)])
    assert bundles[0].support_size == 6
    assert bundles[0].n_supported_pred == 4
    assert bundles[0].supported_sign_correct == 0
    assert bundles[0].metrics["sign_accuracy"].value == 0.0  # ADR-3 metric
    assert FailureFlag.SIGN_FLIP not in classification.flags
    # The fifth supported opposite-sign gene crosses the ADR-12A line.
    pred5 = [-1.0] * 5 + [0.0] * 3
    bundles, classification = _flip_classification([(true, pred5, mask)])
    assert bundles[0].n_supported_pred == 5
    assert classification.flags == (FailureFlag.SIGN_FLIP,)
    evidence = classification.evidence[FailureFlag.SIGN_FLIP]
    assert evidence["min_supported_pred"] == SIGN_FLIP_MIN_SUPPORT == 5
    assert evidence["tau_pred"] == TAU
    (cell,) = evidence["cells"]
    assert cell["n_supported_pred"] == 5
    assert cell["sign_accuracy_supported"] == 0.0
    assert cell["support_size"] == 6
    assert cell["sign_accuracy"] == 0.0
    # Multi-cell: only the cell reaching 5 supported genes is named.
    _, classification = _flip_classification(
        [(true, pred4, mask), (true, pred5, mask)])
    cells = classification.evidence[FailureFlag.SIGN_FLIP]["cells"]
    assert [c["condition_id"] for c in cells] == ["PERT_B"]


def test_sign_flip_supported_majority_and_tau_boundary_adr12a():
    mask = [True] * 5 + [False] * 3
    true = [1.0] * 5 + [0.0] * 3
    # 5 supported, majority correct (3/5): no flip.
    _, classification = _flip_classification(
        [(true, [1.0, 1.0, 1.0, -1.0, -1.0] + [0.0] * 3, mask)])
    assert FailureFlag.SIGN_FLIP not in classification.flags
    # 5 supported, majority wrong (2/5 correct): flips.
    _, classification = _flip_classification(
        [(true, [1.0, 1.0, -1.0, -1.0, -1.0] + [0.0] * 3, mask)])
    assert FailureFlag.SIGN_FLIP in classification.flags
    cell = classification.evidence[FailureFlag.SIGN_FLIP]["cells"][0]
    assert cell["sign_accuracy_supported"] == pytest.approx(2 / 5, rel=1e-12)
    # |pred| == tau_pred counts as supported; just below does not,
    # even though the tau-free sign_accuracy metric is 0 either way.
    bundles, classification = _flip_classification(
        [(true, [-TAU] * 5 + [0.0] * 3, mask)])
    assert bundles[0].n_supported_pred == 5
    assert FailureFlag.SIGN_FLIP in classification.flags
    bundles, classification = _flip_classification(
        [(true, [-0.24] * 5 + [0.0] * 3, mask)])
    assert bundles[0].n_supported_pred == 0
    assert bundles[0].metrics["sign_accuracy"].value == 0.0
    assert FailureFlag.SIGN_FLIP not in classification.flags


def test_context_blind_predictions_on_sign_flip_preset():
    """Predicting CTX_A effects in CTX_B flips every CTX_B sign (7.5.6)."""
    run = generate(preset_config(Preset.SIGN_FLIP))
    target_index = {(t.context_id, t.condition_id): i for i, t in enumerate(run.targets)}
    pred = _pred_from_delta(
        run,
        lambda i, true, mask: run.oracle["true_delta"][
            target_index[("CTX_A", run.targets[i].condition_id)]])
    result = evaluate_run(run, pred)
    assert FailureFlag.SIGN_FLIP in result.failure_flags
    ctx_b = _bundle(result, "CTX_B", "PERT_A")
    assert ctx_b.metrics["sign_accuracy"].value == 0.0
    ctx_a = _bundle(result, "CTX_A", "PERT_A")
    assert ctx_a.metrics["sign_accuracy"].value == 1.0
    flip_contexts = {c["context_id"]
                     for c in result.failure_evidence[FailureFlag.SIGN_FLIP]["cells"]}
    assert flip_contexts == {"CTX_B"}


def _composer_pred(run, sign=1.0):
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    target_index = {(t.context_id, t.condition_id): i for i, t in enumerate(run.targets)}

    def delta_fn(i, true, mask):
        target = run.targets[i]
        spec = catalog[target.condition_id]
        if len(spec.components) == 2:
            return sign * sum(
                run.oracle["true_delta"][target_index[(target.context_id, c)]]
                for c in spec.components)
        return true

    return _pred_from_delta(run, delta_fn)


def test_additive_composer_ood_passes():
    run = generate(preset_config(Preset.ADDITIVE_OOD))
    result = evaluate_run(run, _composer_pred(run, sign=1.0))
    pooled = result.aggregate.pooled
    assert pooled.ood_additive_pearson_r.value >= THRESHOLDS.ood_pearson_r_min
    assert pooled.ood_additive_pearson_r.value == pytest.approx(1.0, rel=1e-12)
    assert result.aggregate.ood_n_defined == 12
    assert FailureFlag.OOD_FAIL not in result.failure_flags
    assert pooled.signal_f1.value == 1.0


def test_negated_composer_flags_ood_fail():
    run = generate(preset_config(Preset.ADDITIVE_OOD))
    result = evaluate_run(run, _composer_pred(run, sign=-1.0))
    pooled = result.aggregate.pooled
    assert pooled.ood_additive_pearson_r.value == pytest.approx(-1.0, rel=1e-12)
    assert FailureFlag.OOD_FAIL in result.failure_flags
    # ADR-12A: negated combination deltas are supported predictions
    # pointing the wrong way, so SIGN_FLIP still fires (unlike the
    # directionless baseline-only case).
    assert FailureFlag.SIGN_FLIP in result.failure_flags
    flip_evidence = result.failure_evidence[FailureFlag.SIGN_FLIP]
    assert flip_evidence["cells"]
    assert all(c["n_supported_pred"] >= SIGN_FLIP_MIN_SUPPORT
               for c in flip_evidence["cells"])
    assert all(c["sign_accuracy_supported"] < 0.5
               for c in flip_evidence["cells"])
    evidence = result.failure_evidence[FailureFlag.OOD_FAIL]
    assert evidence["ood_n_defined"] == 12
    assert evidence["ood_n_total"] == 12
    assert evidence["ood_additive_pearson_r"] == pytest.approx(-1.0, rel=1e-12)
    assert len(evidence["combination_cells"]) == 12


def test_interaction_preset_unidentifiable_handling():
    run, pred = _run_and_pred(Preset.INTERACTION_OOD)
    result = evaluate_run(run, pred)
    combo = _bundle(result, "CTX_A", "PERT_A+PERT_B")
    assert combo.status is IU
    assert combo.metrics["ood_pearson_r"].status is IU
    assert combo.metrics["ood_pearson_r"].value is None
    # Non-OOD metrics are still evaluated against truth.
    assert combo.metrics["signal_f1"].value == 1.0
    cell = next(c for c in result.cell_metrics
                if c.condition_id == "PERT_A+PERT_B" and c.context_id == "CTX_A")
    assert cell.status is IU
    assert result.split_summary["n_ood_interaction"] == 12
    # With learnable interaction structure the same cells are evaluated.
    learnable = evaluate_run(run, pred, learnable_interaction=True)
    combo_learnable = _bundle(learnable, "CTX_A", "PERT_A+PERT_B")
    assert combo_learnable.status is OK
    assert combo_learnable.metrics["ood_pearson_r"].value == pytest.approx(1.0, rel=1e-12)
    assert learnable.aggregate.ood_n_defined == 12
    assert FailureFlag.OOD_FAIL not in learnable.failure_flags


def test_undefined_cases_ctrl_and_constant_prediction():
    run, pred = _run_and_pred(Preset.SPARSE_SIGNAL)
    result = evaluate_run(run, pred)
    ctrl = _bundle(result, "CTX_A", "CTRL")
    assert ctrl.support_size == 0
    for name in ("signal_precision", "signal_recall", "signal_f1",
                 "background_leakage_ratio", "sign_accuracy"):
        assert ctrl.metrics[name].status is UNDEF, name
        assert ctrl.metrics[name].value is None, name
    # ADR-21 (T014/F1): CTRL cells carry no perturbation signal, so
    # their background FPR and delta RMSE are UNDEFINED, not 0.0.
    assert ctrl.metrics["background_fpr"].status is UNDEF
    assert ctrl.metrics["background_fpr"].value is None
    assert ctrl.metrics["delta_rmse"].status is UNDEF
    assert ctrl.metrics["delta_rmse"].value is None
    assert ctrl.metrics["raw_expression_r2"].value == pytest.approx(1.0, rel=1e-12)
    # Constant predicted delta: OOD Pearson UNDEFINED per combo
    # (zero predicted variance on the union), aggregate UNDEFINED;
    # ADR-22 (T014/F2) raises OOD_FAIL for the zero-variance failure
    # mode even though the metric itself stays UNDEFINED.
    run_add = generate(preset_config(Preset.ADDITIVE_OOD))
    n_genes = run_add.oracle["true_delta"].shape[1]
    # CTRL rows at 0 and perturbed rows at exactly 0.3 make the
    # matched delta exactly constant (0.3 - 0), so the predicted
    # variance on every union is exactly zero.
    const_pred = {
        (t.context_id, t.condition_id): (
            np.zeros(n_genes) if t.condition_id == "CTRL"
            else np.full(n_genes, 0.3))
        for t in run_add.targets
    }
    const_result = evaluate_run(run_add, const_pred)
    combo = _bundle(const_result, "CTX_A", "PERT_A+PERT_B")
    assert combo.metrics["ood_pearson_r"].status is UNDEF
    assert const_result.aggregate.pooled.ood_additive_pearson_r.status is UNDEF
    assert const_result.aggregate.ood_n_defined == 0
    assert FailureFlag.OOD_FAIL in const_result.failure_flags
    assert const_result.failure_evidence[FailureFlag.OOD_FAIL]["triggers"] == [
        "zero_variance_predictions"
    ]


def test_boundary_leakage_not_diluted_by_ctrl_cells():
    """ADR-21 regression (T013/F1): 5.44% perturbed-cell leakage flags.

    Exact-oracle predictions plus a 0.3 leak on 5.44% of perturbed
    invariant gene-cells (background_dominant, seed 20261129). With
    CTRL cells pooled in, the FPR diluted to 0.0490 and
    BACKGROUND_LEAKAGE stayed silent; excluding CTRL it must pool
    to 5.44% and fire.
    """
    run = generate(preset_config(Preset.BACKGROUND_DOMINANT, seed=20261129))
    pred = np.array(run.oracle["target_mean"], copy=True)
    mask = run.oracle["signal_mask"]
    perturbed_rows = [i for i, t in enumerate(run.targets) if t.condition_id != "CTRL"]
    invariant_positions = [
        (i, g) for i in perturbed_rows for g in range(mask.shape[1]) if not mask[i, g]
    ]
    total_invariant = len(invariant_positions)
    n_leak = int(round(0.0544 * total_invariant))
    rng = np.random.default_rng(20261129)
    chosen = rng.choice(total_invariant, size=n_leak, replace=False)
    for idx in chosen:
        i, g = invariant_positions[int(idx)]
        pred[i, g] += 0.3
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    assert pooled.background_fpr.value == pytest.approx(n_leak / total_invariant, rel=1e-12)
    assert pooled.background_fpr.value > THRESHOLDS.background_fpr_max
    assert FailureFlag.BACKGROUND_LEAKAGE in result.failure_flags
    # Exact oracle still pools to FPR 0.0, and CTRL cells are UNDEFINED.
    exact = evaluate_run(run, np.array(run.oracle["target_mean"], copy=True))
    assert exact.aggregate.pooled.background_fpr.value == 0.0
    assert FailureFlag.BACKGROUND_LEAKAGE not in exact.failure_flags
    ctrl = _bundle(exact, "CTX_A", "CTRL")
    assert ctrl.metrics["background_fpr"].status is UNDEF
    assert ctrl.metrics["delta_rmse"].status is UNDEF


def test_combo_zero_predictions_raise_ood_fail():
    """ADR-22 regression (T013/F2): exact on EVAL, baseline-only on OOD.

    Zero predicted deltas on every held-out additive combination
    make Pearson r UNDEFINED, but the zero-variance failure mode
    must raise OOD_FAIL (the metric itself stays UNDEFINED).
    """
    run = generate(preset_config(Preset.BACKGROUND_DOMINANT, seed=20261129))
    pred = np.array(run.oracle["target_mean"], copy=True)
    control_mean = run.oracle["control_mean"]
    for i, target in enumerate(run.targets):
        if target.split.value == "OOD_ADDITIVE":
            ctx_idx = run.manifest.context_ids.index(target.context_id)
            pred[i] = control_mean[ctx_idx]  # baseline-only values: delta 0
    result = evaluate_run(run, pred)
    pooled = result.aggregate.pooled
    assert pooled.ood_additive_pearson_r.status is UNDEF
    assert FailureFlag.OOD_FAIL in result.failure_flags
    evidence = result.failure_evidence[FailureFlag.OOD_FAIL]
    assert evidence["triggers"] == ["zero_variance_predictions"]
    assert len(evidence["zero_variance_cells"]) == 12
    # Exact oracle: no OOD_FAIL (defined r = 1, no zero variance).
    exact = evaluate_run(run, np.array(run.oracle["target_mean"], copy=True))
    assert FailureFlag.OOD_FAIL not in exact.failure_flags
    assert exact.aggregate.pooled.ood_additive_pearson_r.value == pytest.approx(1.0, rel=1e-12)


def test_extreme_finite_predictions_yield_defined_metrics():
    """T014/F5: finite 1e200-scale predictions are not INVALID_INPUT.

    Overflow-safe RMSE/R2/BLR/Pearson must produce defined (terrible)
    metrics with status OK, and no numpy RuntimeWarning may escape.
    """
    import warnings

    from perturbationsplit.report.json_report import build_report_dict

    run, pred = _run_and_pred(Preset.SPARSE_SIGNAL)
    huge = align_pred_means(pred, run.targets) * 1e200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="raise"):
            report = build_report_dict(run, huge, "huge", "0" * 64)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert report["status"] == "OK"
    aggregate = report["aggregate_metrics"]
    assert aggregate["delta_rmse"]["status"] == "OK"
    assert aggregate["delta_rmse"]["value"] > 1e150
    assert aggregate["signal_f1"]["status"] == "OK"
    assert aggregate["raw_expression_r2"]["status"] == "OK"
    assert aggregate["raw_expression_r2"]["value"] < 0
    assert report["failure_flags"]  # terrible predictions must flag
    # 1e308-scale deltas also stay defined.
    extreme = np.array(run.oracle["target_mean"], copy=True)
    for i, target in enumerate(run.targets):
        extreme[i] = 0.0 if target.condition_id == "CTRL" else 1e308
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        report2 = build_report_dict(run, extreme, "extreme", "0" * 64)
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert report2["status"] == "OK"
    assert report2["aggregate_metrics"]["delta_rmse"]["value"] == pytest.approx(1e308, rel=1e-9)
    assert "BACKGROUND_LEAKAGE" in report2["failure_flags"]


def test_evaluate_run_input_forms_and_errors():
    run, pred = _run_and_pred(Preset.SPARSE_SIGNAL)
    # Mapping run form and bare-oracle form agree with the object form.
    via_mapping = evaluate_run(
        {"oracle": run.oracle, "targets": run.targets,
         "condition_catalog": run.manifest.condition_catalog,
         "learnable_interaction": run.learnable_interaction}, pred)
    via_bare = evaluate_run(run.oracle, pred, targets=run.targets)
    direct = evaluate_run(run, pred)
    for other in (via_mapping, via_bare):
        assert other.aggregate.pooled.signal_f1.value == \
            direct.aggregate.pooled.signal_f1.value
        assert other.failure_flags == direct.failure_flags
    # Bare oracle without targets is a structural error.
    with pytest.raises(ValueError, match="targets"):
        evaluate_run(run.oracle, pred)
    # Missing oracle array is a structural error.
    broken = {k: v for k, v in run.oracle.items() if k != "signal_mask"}
    with pytest.raises(ValueError, match="signal_mask"):
        evaluate_run({"oracle": broken, "targets": run.targets}, pred)
    # Dropping a component single target breaks the ADR-7 union build.
    keep = [i for i, t in enumerate(run.targets)
            if (t.context_id, t.condition_id) != ("CTX_A", "PERT_B")]
    sliced_oracle = dict(run.oracle)
    for key in ("true_delta", "signal_mask", "target_mean"):
        sliced_oracle[key] = run.oracle[key][keep]
    sliced_targets = [run.targets[i] for i in keep]
    sliced_pred = {k: v for k, v in pred.items() if k != ("CTX_A", "PERT_B")}
    with pytest.raises(ValueError, match="component"):
        evaluate_run({"oracle": sliced_oracle, "targets": sliced_targets,
                      "condition_catalog": run.manifest.condition_catalog},
                     sliced_pred)


def test_classify_failures_undefined_never_fires():
    # Default AggregateMetrics is all-UNDEFINED: no trigger may fire.
    classification = classify_failures([], AggregateMetrics(), THRESHOLDS)
    assert classification.flags == ()
    assert classification.evidence == {}
    # A defined sub-gate OOD r fires OOD_FAIL even from a bare aggregate.
    aggregate = AggregateMetrics(ood_additive_pearson_r=MetricResult.ok(0.5))
    classification = classify_failures([], aggregate, THRESHOLDS)
    assert classification.flags == (FailureFlag.OOD_FAIL,)
    assert classification.evidence[FailureFlag.OOD_FAIL]["ood_n_defined"] is None
    with pytest.raises(ValueError):
        classify_failures([], "not-an-aggregate", THRESHOLDS)


def test_evaluation_result_serializes_into_report():
    """T008 readiness: result -> types.Report -> JSON round-trip."""
    run = generate(preset_config(Preset.BACKGROUND_DOMINANT))
    pred = _pred_from_delta(run, lambda i, true, mask: np.zeros_like(true))
    result = evaluate_run(run, pred)
    payload = result.to_dict()
    json.dumps(payload)  # JSON-safe
    assert payload["split_summary"]["n_targets"] == len(run.targets)
    report = Report(
        run_id=run.manifest.run_id,
        seed=run.manifest.seed,
        model_label="baseline-only-test",
        input_sha256="0" * 64,
        thresholds=result.thresholds,
        split_summary=result.split_summary,
        metrics_by_context_condition=result.cell_metrics,
        aggregate_metrics=result.aggregate.pooled,
        status=MetricStatus.OK,
        failure_flags=result.failure_flags,
    )
    restored = Report.from_dict(json.loads(json.dumps(report.to_dict())))
    assert restored.failure_flags == report.failure_flags
    assert restored.aggregate_metrics.signal_f1.value == 0.0
    assert restored.metrics_by_context_condition[0].metrics["signal_f1"].status in (OK, UNDEF)
    # Split labels survive into the summary (ADR-19 keys present).
    assert set(result.split_summary) == {
        "n_targets", "n_train_conditions", "n_eval_targets",
        "n_ood_additive", "n_ood_interaction"}
    assert result.split_summary["n_ood_additive"] == 12
    assert result.split_summary["n_eval_targets"] == 10  # CTRL + 4 singles x 2 contexts
    _ = SplitKind  # split enum exercised via evaluate_run wiring
