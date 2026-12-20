"""T004 tests for the independent mathematical oracle.

Every expected value below is a hand-computed literal: the arithmetic
is shown in the comment above each assertion (counts by enumeration,
fractions reduced by hand, sums of squares added term by term).
Nothing here derives an expectation by calling production code --
``perturbationsplit.core.metrics`` does not exist yet, and the AST
test at the bottom proves ``oracle_reference.py`` never imports it
(or the generator). Generator *arrays* are used only as input data
for the recomputation cross-checks, whose expectations come from
``oracle_recompute_truth`` and from hand-built components.

Anchors: PROJECT_BOOK.md 7.1 (truth), 7.4 (metrics), 8 (thresholds);
ADR-2 (zero denominators), ADR-3 (sign), ADR-4 (BLR), ADR-5 (pooled
aggregation), ADR-6 (raw R2), ADR-7 (Pearson union), ADR-13
(interaction identifiability).
"""

from __future__ import annotations

import ast
import inspect
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.types import (
    BLR_EPSILON,
    TAU_PRED_DEFAULT,
    MetricStatus,
    Preset,
    Thresholds,
)

from oracle_reference import (
    ORACLE_BLR_EPSILON,
    ORACLE_OOD_MIN_GENES,
    ORACLE_TAU_DEFAULT,
    SignalCounts,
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
TAU = 0.25  # BOOK 7.4 default tau_pred


def assert_metric(pair, expected, status=OK):
    """Check the (value, status) contract: value iff OK, finite iff OK."""
    value, actual_status = pair
    assert actual_status is status
    if status is OK:
        assert value is not None and math.isfinite(value)
        assert value == pytest.approx(float(expected), rel=1e-12, abs=1e-12)
    else:
        assert value is None
        assert expected is None


# --- Hand case 1: perfect prediction -------------------------------------------
# G=6, S={0,1}; true = pred = [1, -2, 0, 0, 0, 0].
# Shat = {0,1} (|pred| >= 0.25) -> TP=2, FP=0, FN=0, TN=4.
# P = 2/2 = 1; R = 2/2 = 1; F1 = 4/(4+0+0) = 1; FPR = 0/4 = 0.
# BLR = 0/(|1|+|-2| + 1e-12) = 0. RMSE = sqrt(0/6) = 0. Sign: 2/2 = 1.


def test_hand01_perfect_prediction():
    true = [1.0, -2.0, 0.0, 0.0, 0.0, 0.0]
    mask = [True, True, False, False, False, False]
    pred = list(true)
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(2, 0, 0, 4)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_blr(pred, mask), 0.0)
    assert_metric(oracle_delta_rmse(true, pred), 0.0)
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(1, 1))


# --- Hand case 2: baseline-only prediction (pred delta identically 0) ----------
# Same truth as case 1, pred = [0,0,0,0,0,0] -> Shat = {}.
# TP=0, FP=0, FN=2, TN=4.
# P = 0/0 -> UNDEFINED (ADR-2). R = 0/2 = 0. F1 = 0/(0+0+2) = 0 (count form).
# FPR = 0/4 = 0. BLR = 0/(0 + 1e-12) = 0.
# RMSE: errors (-1, 2, 0,0,0,0) -> squares 1+4 = 5 -> sqrt(5/6) = 0.9128709291752769.
# Sign: pred 0 on S is incorrect (ADR-3) -> 0/2 = 0.


def test_hand02_baseline_only():
    true = [1.0, -2.0, 0.0, 0.0, 0.0, 0.0]
    mask = [True, True, False, False, False, False]
    pred = [0.0] * 6
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(0, 0, 2, 4)
    assert_metric(oracle_precision(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_blr(pred, mask), 0.0)
    assert_metric(oracle_delta_rmse(true, pred), 0.9128709291752769)
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(0, 1))


# --- Hand case 3: every prediction lands on invariant genes (all FP) -----------
# G=4, S={0}; true=[1,0,0,0], pred=[0, 0.5, -0.5, 0.3] -> Shat={1,2,3}.
# TP=0, FP=3, FN=1, TN=0. P=0/3=0; R=0/1=0; F1=0/(0+3+1)=0; FPR=3/3=1.
# BLR: sum_I = 0.5+0.5+0.3 = 1.3; sum_S = 0 -> 1.3/1e-12 = 1.3e12.
# RMSE: errors (-1, .5, -.5, .3) -> squares 1+.25+.25+.09 = 1.59 -> sqrt(1.59/4).
# Sign: S={0}, pred[0]=0 -> incorrect -> 0/1 = 0.


def test_hand03_all_false_positives_on_invariant_genes():
    true = [1.0, 0.0, 0.0, 0.0]
    mask = [True, False, False, False]
    pred = [0.0, 0.5, -0.5, 0.3]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(0, 3, 1, 0)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_blr(pred, mask), 1.3e12)
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(1.59 / 4))
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(0, 1))


# --- Hand case 4: tau boundary, |pred| == 0.25 counts as predicted support -----
# G=4, S={0,1,2}; true=[1,1,1,0], pred=[0.25, -0.25, 0.24, 0.25].
# Shat: 0.25>=tau yes, |-0.25|>=tau yes, 0.24 no, 0.25 yes -> {0,1,3}.
# TP=2, FP=1, FN=1, TN=0. P=2/3; R=2/3; F1=4/(4+1+1)=2/3; FPR=1/1=1.
# BLR: sum_S = .25+.25+.24 = .74; sum_I = .25 -> .25/.74 = 25/74 = 0.337837...
# RMSE: errors (-.75,-1.25,-.76,.25) -> squares .5625+1.5625+.5776+.0625 = 2.7651
#       -> sqrt(2.7651/4).
# Sign (tau-free): g0 +/+ ok, g1 +/- wrong, g2 +/+ ok (0.24 still has a sign)
#       -> 2/3.


def test_hand04_tau_boundary():
    true = [1.0, 1.0, 1.0, 0.0]
    mask = [True, True, True, False]
    pred = [0.25, -0.25, 0.24, 0.25]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(2, 1, 1, 0)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(2, 3))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(2, 3))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(2, 3))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_blr(pred, mask), Fraction(25, 74))
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(2.7651 / 4))
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(2, 3))
    # Single-gene boundary probes: exactly +/-tau is support, just below is not.
    assert oracle_signal_counts([1.0], [0.25], [True], TAU).tp == 1
    assert oracle_signal_counts([1.0], [-0.25], [True], TAU).tp == 1
    assert oracle_signal_counts([1.0], [0.249999], [True], TAU).fn == 1
    assert oracle_signal_counts([1.0], [-0.249999], [True], TAU).fn == 1


# --- Hand case 5: mixed counts with exact fractions ----------------------------
# G=8, S={0,1,2,3}; true=[2,-1,1,0.5,0,0,0,0],
# pred=[1.0,-0.5,0.1,0.0,0.4,0.0,-0.2,0.1] -> Shat={0,1,4}.
# TP=2, FP=1, FN=2, TN=3. P=2/3; R=2/4=1/2; F1=4/(4+1+2)=4/7; FPR=1/4.
# Harmonic check by hand: 2PR/(P+R) = (2*(1/3))/(7/6) = 4/7 (same).
# BLR: sum_S=1+.5+.1+0=1.6; sum_I=.4+0+.2+.1=.7 -> .7/1.6 = 7/16 = 0.4375.
# RMSE: errors (-1,.5,-.9,-.5,.4,0,-.2,.1) -> squares
#       1+.25+.81+.25+.16+0+.04+.01 = 2.52 -> sqrt(2.52/8) = sqrt(0.315).
# Sign on S: +/+, -/-, +/+, pred 0 wrong -> 3/4.


def test_hand05_mixed_counts_exact_fractions():
    true = [2.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]
    mask = [True, True, True, True, False, False, False, False]
    pred = [1.0, -0.5, 0.1, 0.0, 0.4, 0.0, -0.2, 0.1]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(2, 1, 2, 3)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(2, 3))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(1, 2))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(4, 7))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(1, 4))
    assert_metric(oracle_blr(pred, mask), Fraction(7, 16))
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(0.315))
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(3, 4))


# --- Hand case 6: empty S and empty Shat (all true negatives) ------------------
# G=4, S={}; true=[0,0,0,0], pred=[0,0.1,-0.2,0] -> Shat={} (0.2 < tau).
# TP=FP=FN=0, TN=4. P: 0/0 UNDEFINED. R: 0/0 UNDEFINED.
# F1: denominator 0+0+0 = 0 -> UNDEFINED (the only F1-UNDEFINED case, ADR-2).
# FPR = 0/4 = 0. BLR: S empty -> UNDEFINED (ADR-4). Sign: S empty -> UNDEFINED.
# RMSE: squares 0+.01+.04+0 = .05 -> sqrt(.05/4) = sqrt(1/80) = 0.11180339887498948.


def test_hand06_empty_support_empty_prediction():
    true = [0.0, 0.0, 0.0, 0.0]
    mask = [False, False, False, False]
    pred = [0.0, 0.1, -0.2, 0.0]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(0, 0, 0, 4)
    assert_metric(oracle_precision(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_recall(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_f1(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_blr(pred, mask), None, UNDEF)
    assert_metric(oracle_sign_accuracy(true, pred, mask), None, UNDEF)
    assert_metric(oracle_delta_rmse(true, pred), 0.11180339887498948)


# --- Hand case 7: empty S with non-empty Shat ----------------------------------
# G=4, S={}; true=[0,0,0,0], pred=[0.5,0,-0.3,0.1] -> Shat={0,2}.
# TP=0, FP=2, FN=0, TN=2. P=0/2=0 (defined). R: 0/0 UNDEFINED.
# F1 = 0/(0+2+0) = 0 (count form stays defined; ADR-2). FPR=2/4=1/2.
# BLR UNDEFINED (ADR-4), sign UNDEFINED (ADR-3).
# RMSE: squares .25+0+.09+.01 = .35 -> sqrt(.35/4) = sqrt(0.0875).


def test_hand07_empty_support_nonempty_prediction():
    true = [0.0, 0.0, 0.0, 0.0]
    mask = [False, False, False, False]
    pred = [0.5, 0.0, -0.3, 0.1]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(0, 2, 0, 2)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_recall(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(1, 2))
    assert_metric(oracle_blr(pred, mask), None, UNDEF)
    assert_metric(oracle_sign_accuracy(true, pred, mask), None, UNDEF)
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(0.0875))


# --- Hand case 8: empty Shat, S non-empty, signs all correct -------------------
# G=4, S={0,1,2}; true=[1,-1,2,0], pred=[0.2,-0.2,0.24,0.1] -> Shat={}.
# TP=0, FP=0, FN=3, TN=1. P UNDEFINED; R=0/3=0; F1=0/(0+0+3)=0; FPR=0/1=0.
# BLR: sum_S=.2+.2+.24=.64; sum_I=.1 -> .1/.64 = 5/32 = 0.15625.
# Sign: all three S signs match despite |pred| < tau -> 3/3 = 1.
#   (Discriminator: sign accuracy is tau-free, F1 is not.)
# RMSE: errors (-.8,.8,-1.76,.1) -> squares .64+.64+3.0976+.01 = 4.3876
#       -> sqrt(4.3876/4) = sqrt(1.0969).


def test_hand08_empty_prediction_support_signs_correct():
    true = [1.0, -1.0, 2.0, 0.0]
    mask = [True, True, True, False]
    pred = [0.2, -0.2, 0.24, 0.1]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(0, 0, 3, 1)
    assert_metric(oracle_precision(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_blr(pred, mask), Fraction(5, 32))
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(1, 1))
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(1.0969))


# --- Hand case 9: empty invariant set (S = all genes) --------------------------
# G=3, S={0,1,2}, I={}; true=[1,-2,0.5], pred=[1,0,0.25] -> Shat={0,2}.
# TP=2, FP=0, FN=1, TN=0. P=2/2=1; R=2/3; F1=4/(4+0+1)=4/5.
# FPR: FP+TN = 0 -> UNDEFINED (ADR-2).
# BLR: sum_I = 0 (empty sum), sum_S = 1+0+.25 = 1.25 -> 0/1.25 = 0 (defined:
#      S is non-empty, so ADR-4 does not block).
# Sign: g0 ok, g1 pred 0 wrong, g2 ok -> 2/3.
# RMSE: errors (0,2,-.25) -> squares 0+4+.0625 = 4.0625 -> sqrt(4.0625/3).


def test_hand09_empty_invariant_set():
    true = [1.0, -2.0, 0.5]
    mask = [True, True, True]
    pred = [1.0, 0.0, 0.25]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(2, 0, 1, 0)
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(2, 3))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(4, 5))
    assert_metric(oracle_fpr(true, pred, mask, TAU), None, UNDEF)
    assert_metric(oracle_blr(pred, mask), 0.0)
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(2, 3))
    assert_metric(oracle_delta_rmse(true, pred), math.sqrt(4.0625 / 3))


# --- Hand case 10: BLR exact ratios and the ADR-4 guard ------------------------
# (a) pred=[1,-3,0.5,0.5], S={0,1}: sum_S=4, sum_I=1
#     -> 1/(4+1e-12) = 0.25/(1+2.5e-13) = 0.2499999999999375 (hand-expanded).
# (b) pred=[2,-1,0,0], S={0,1}: sum_I=0 -> 0/(3+1e-12) = 0 exactly.
# (c) pred=[5,5], S={}: naive formula gives 10/1e-12 = 1e13, but ADR-4
#     requires UNDEFINED when S is empty.


def test_hand10_blr_exact_and_guard():
    mask = [True, True, False, False]
    assert_metric(oracle_blr([1.0, -3.0, 0.5, 0.5], mask), 0.2499999999999375)
    assert_metric(oracle_blr([2.0, -1.0, 0.0, 0.0], mask), 0.0)
    assert_metric(oracle_blr([5.0, 5.0], [False, False]), None, UNDEF)
    # Custom epsilon is honoured: 1/(4+0.5) = 2/9.
    assert_metric(
        oracle_blr([1.0, -3.0, 0.5, 0.5], mask, epsilon=0.5), Fraction(2, 9)
    )


# --- Hand case 11: sign accuracy with pred exactly 0 on S ----------------------
# G=4, S={0,1,2}; true=[2,-1,3,0], pred=[0,-0.5,0,9].
# Sign: g0 pred 0 wrong, g1 -/- ok, g2 pred 0 wrong -> 1/3 (ADR-3).
# Counts: Shat={1,3} -> TP=1, FP=1, FN=2, TN=0.
# P=1/2; R=1/3; F1=2/(2+1+2)=2/5; FPR=1/1=1. (The pred=9 on I is an FP
# but never enters sign accuracy, which looks at S only.)


def test_hand11_sign_zero_prediction_incorrect():
    true = [2.0, -1.0, 3.0, 0.0]
    mask = [True, True, True, False]
    pred = [0.0, -0.5, 0.0, 9.0]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(1, 1, 2, 0)
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(1, 3))
    assert_metric(oracle_precision(true, pred, mask, TAU), Fraction(1, 2))
    assert_metric(oracle_recall(true, pred, mask, TAU), Fraction(1, 3))
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(2, 5))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(1, 1))


# --- Hand case 12: perfect support, every sign flipped -------------------------
# G=4, S={0,1,2}; true=[1,-2,3,0], pred=[-1,2,-3,0] = -true on S.
# Shat={0,1,2} -> TP=3, FP=0, FN=0, TN=1: P=R=F1=1, FPR=0.
# Sign: 0/3 = 0. BLR: sum_I=0 -> 0.
# RMSE: errors (-2,4,-6,0) -> squares 4+16+36+0 = 56 -> sqrt(56/4) = sqrt(14).
# (Discriminator: F1 rewards support recovery, sign accuracy punishes
# direction reversal; neither implies the other.)


def test_hand12_sign_flip_perfect_support():
    true = [1.0, -2.0, 3.0, 0.0]
    mask = [True, True, True, False]
    pred = [-1.0, 2.0, -3.0, 0.0]
    assert oracle_signal_counts(true, pred, mask, TAU) == SignalCounts(3, 0, 0, 1)
    assert_metric(oracle_f1(true, pred, mask, TAU), Fraction(1, 1))
    assert_metric(oracle_fpr(true, pred, mask, TAU), Fraction(0, 1))
    assert_metric(oracle_sign_accuracy(true, pred, mask), Fraction(0, 1))
    assert_metric(oracle_blr(pred, mask), 0.0)
    assert_metric(oracle_delta_rmse(true, pred), 3.7416573867739413)  # sqrt(14)


# --- Hand case 13: RMSE exact values -------------------------------------------
# (a) true=[1,2,3], pred=[1,2,5]: errors (0,0,2) -> MSE=4/3
#     -> RMSE = 2/sqrt(3) = 1.1547005383792517.
# (b) true=[0,0], pred=[3,4]: squares 9+16=25 -> MSE=25/2=12.5
#     -> RMSE = sqrt(12.5) = 3.5355339059327378.
# (c) true=pred=[5,-7]: RMSE = 0 (non-trivial values, zero error).


def test_hand13_rmse_exact_values():
    assert_metric(oracle_delta_rmse([1.0, 2.0, 3.0], [1.0, 2.0, 5.0]),
                  1.1547005383792517)
    assert_metric(oracle_delta_rmse([0.0, 0.0], [3.0, 4.0]),
                  3.5355339059327378)
    assert_metric(oracle_delta_rmse([5.0, -7.0], [5.0, -7.0]), 0.0)
    # Empty row: mean over zero genes -> UNDEFINED.
    assert_metric(oracle_delta_rmse([], []), None, UNDEF)


# --- Hand case 14: raw R2 exact values (ADR-6) ---------------------------------
# oracle=[1,2,3,4], mean=2.5, SS_tot = 2.25+.25+.25+2.25 = 5.
# (a) pred=oracle: SS_res=0 -> R2 = 1.
# (b) pred=[2.5]*4: SS_res = SS_tot = 5 -> R2 = 0.
# (c) pred=[4,3,2,1]: errors (3,1,-1,-3) -> SS_res=9+1+1+9=20
#     -> R2 = 1 - 20/5 = -3.
# (d) oracle=[0,2], pred=[0,1]: mean=1, SS_tot=1+1=2, SS_res=0+1=1 -> 1/2.
# (e) oracle=[2,4,6,8], pred=[2,4,6,10]: mean=5, SS_tot=9+1+1+9=20,
#     SS_res=4 -> R2 = 1 - 4/20 = 4/5.


def test_hand14_raw_r2_exact_values():
    oracle = [1.0, 2.0, 3.0, 4.0]
    assert_metric(oracle_raw_r2(oracle, oracle), Fraction(1, 1))
    assert_metric(oracle_raw_r2(oracle, [2.5, 2.5, 2.5, 2.5]), Fraction(0, 1))
    assert_metric(oracle_raw_r2(oracle, [4.0, 3.0, 2.0, 1.0]), Fraction(-3, 1))
    assert_metric(oracle_raw_r2([0.0, 2.0], [0.0, 1.0]), Fraction(1, 2))
    assert_metric(
        oracle_raw_r2([2.0, 4.0, 6.0, 8.0], [2.0, 4.0, 6.0, 10.0]), Fraction(4, 5)
    )


# --- Hand case 15: R2 zero-variance oracle -> UNDEFINED (ADR-2/ADR-6) ----------
# oracle=[2,2,2]: SS_tot = 0, so R2 is UNDEFINED both for pred=[2,2,3]
# (SS_res=1) and for the perfect constant pred=[2,2,2] (0/0).
# oracle=[0.1,0.1,0.1] is exactly constant as floats -> UNDEFINED.
# Single value and empty input are likewise UNDEFINED.


def test_hand15_raw_r2_zero_variance_undefined():
    assert_metric(oracle_raw_r2([2.0, 2.0, 2.0], [2.0, 2.0, 3.0]), None, UNDEF)
    assert_metric(oracle_raw_r2([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]), None, UNDEF)
    assert_metric(oracle_raw_r2([0.1, 0.1, 0.1], [0.1, 0.2, 0.1]), None, UNDEF)
    assert_metric(oracle_raw_r2([5.0], [5.0]), None, UNDEF)
    assert_metric(oracle_raw_r2([], []), None, UNDEF)


# --- Hand case 16: Pearson +1, -1, intermediate, zero --------------------------
# x=[1,2,3,4,5], xbar=3, dx=(-2,-1,0,1,2), Sxx=4+1+0+1+4=10.
# (+1) y=[3,5,7,9,11], ybar=7, dy=(-4,-2,0,2,4):
#      Sxy=8+2+0+2+8=20, Syy=16+4+0+4+16=40 -> r=20/sqrt(400)=1.
# (-1) y=[11,9,7,5,3], dy=(4,2,0,-2,-4): Sxy=-20 -> r=-1.
# (mid) y=[2,4,5,4,5], ybar=4, dy=(-2,0,1,0,1):
#      Sxy=4+0+0+0+2=6, Syy=4+0+1+0+1=6 -> r=6/sqrt(60)=3/sqrt(15)
#      = 0.7745966692414834.
# (mid2) x=[0,1,2,3,4], y=[0,1,2,3,5]: xbar=2, ybar=11/5.
#      Scaling dy by 5: (-11,-6,-1,4,14); Sxy=(22+6+0+4+28)/5=12;
#      Syy=(121+36+1+16+196)/25=370/25=14.8; Sxx=10
#      -> r=12/sqrt(148)=6/sqrt(37)=0.9863939238321437.
# (zero) x=[-2,-1,0,1,2], y=[1,-1,0,-1,1]: both means 0,
#      Sxy=-2+1+0-1+2=0 -> r=0 (Sxx=10, Syy=4, both non-zero).


def test_hand16_pearson_exact_values():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert_metric(oracle_pearson(x, [3.0, 5.0, 7.0, 9.0, 11.0]), 1.0)
    assert_metric(oracle_pearson(x, [11.0, 9.0, 7.0, 5.0, 3.0]), -1.0)
    assert_metric(oracle_pearson(x, [2.0, 4.0, 5.0, 4.0, 5.0]),
                  0.7745966692414834)
    assert_metric(
        oracle_pearson([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 5.0]),
        0.9863939238321437,
    )
    assert_metric(
        oracle_pearson([-2.0, -1.0, 0.0, 1.0, 2.0], [1.0, -1.0, 0.0, -1.0, 1.0]),
        0.0,
    )


# --- Hand case 17: Pearson constant side -> UNDEFINED --------------------------
# x=[1..5] (Sxx=10), y=[7,7,7,7,7] (Syy=0) -> UNDEFINED.
# x=[2,2,2,2,2] (Sxx=0), y=[1..5] -> UNDEFINED. Both constant -> UNDEFINED.


def test_hand17_pearson_constant_undefined():
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert_metric(oracle_pearson(x, [7.0, 7.0, 7.0, 7.0, 7.0]), None, UNDEF)
    assert_metric(oracle_pearson([2.0] * 5, x), None, UNDEF)
    assert_metric(oracle_pearson([2.0] * 5, [7.0] * 5), None, UNDEF)


# --- Hand case 18: Pearson union < 5 -> UNDEFINED (ADR-7) ----------------------
# Four perfectly correlated points (y=2x) still give UNDEFINED:
# the >=5 rule counts genes before any variance/correlation check.
# The same points with min_genes=4 give r=1 (threshold honoured).
# Via union mask on G=6 rows: union size 4 -> UNDEFINED; size 5 -> r=1.


def test_hand18_pearson_union_too_small():
    assert_metric(
        oracle_pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]), None, UNDEF
    )
    assert_metric(
        oracle_pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0], min_genes=4),
        1.0,
    )
    true = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    pred = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    union4 = [True, True, True, True, False, False]
    union5 = [True, True, True, True, True, False]
    assert_metric(oracle_pearson_on_union(true, pred, union4), None, UNDEF)
    assert_metric(oracle_pearson_on_union(true, pred, union5), 1.0)


# --- Hand case 19: Pearson uses union genes only -------------------------------
# G=8. Union = {0..4} with y=2x+1 (r=1 as in case 16). Genes 5..7 carry
# wild opposing values (100 vs -999 etc.) which must not affect r.
# Union built as OR of two component masks: {0,1} OR {2,3,4} = {0..4}.


def test_hand19_pearson_union_selection():
    true = [1.0, 2.0, 3.0, 4.0, 5.0, 100.0, -100.0, 0.0]
    pred = [3.0, 5.0, 7.0, 9.0, 11.0, -999.0, 999.0, 0.0]
    union = oracle_union_mask(
        [True, True, False, False, False, False, False, False],
        [False, False, True, True, True, False, False, False],
    )
    assert union == [True] * 5 + [False] * 3
    assert_metric(oracle_pearson_on_union(true, pred, union), 1.0)


# --- Hand case 20: interaction-unidentifiable Pearson (ADR-13) -----------------
# Perfect 5-gene data would give r=1, but an unidentifiable interaction
# combination must report INTERACTION_UNIDENTIFIABLE (not a failure),
# and the ADR-5 macro aggregate must exclude it:
# defined values {0.8, 1.0, -0.4} -> mean 1.4/3, n_defined=3.


def test_hand20_interaction_unidentifiable():
    true = [1.0, 2.0, 3.0, 4.0, 5.0]
    pred = [3.0, 5.0, 7.0, 9.0, 11.0]
    union = [True] * 5
    pair = oracle_pearson_on_union(true, pred, union, interaction_unidentifiable=True)
    assert_metric(pair, None, MetricStatus.INTERACTION_UNIDENTIFIABLE)
    value, status, n_defined = oracle_ood_pearson_macro(
        [(0.8, OK), (None, UNDEF), (1.0, OK),
         (None, MetricStatus.INTERACTION_UNIDENTIFIABLE), (-0.4, OK)]
    )
    assert status is OK and n_defined == 3
    assert value == pytest.approx(float(Fraction(14, 30)), rel=1e-12)
    value, status, n_defined = oracle_ood_pearson_macro([(None, UNDEF)])
    assert (value, status, n_defined) == (None, UNDEF, 0)


# --- Hand case 21: pooled aggregation (ADR-5) ----------------------------------
# Cell A counts (2,1,1,4): F1 = 4/(4+1+1) = 2/3.
# Cell B counts (1,0,2,5): F1 = 2/(2+0+2) = 1/2. Macro F1 = 7/12.
# Pooled counts: TP=3, FP=1, FN=3, TN=9.
# Pooled P=3/4; R=3/6=1/2; F1=6/(6+1+3)=3/5; FPR=1/10. (Pooled != macro.)
# Pooled RMSE: rows ([0,0]->[3,4]) SSE=25 and ([1,2,3]->[1,2,5]) SSE=4;
# total SSE=29 over 5 genes -> sqrt(29/5) = sqrt(5.8) = 2.4083189157584592.
# (Macro RMSE would be (sqrt(12.5)+sqrt(4/3))/2 = 2.345... -- different.)


def test_hand21_pooled_aggregation():
    pooled = oracle_pooled_counts([SignalCounts(2, 1, 1, 4), SignalCounts(1, 0, 2, 5)])
    assert pooled == SignalCounts(3, 1, 3, 9)
    assert_metric(oracle_precision_from_counts(pooled.tp, pooled.fp), Fraction(3, 4))
    assert_metric(oracle_recall_from_counts(pooled.tp, pooled.fn), Fraction(1, 2))
    assert_metric(oracle_f1_from_counts(pooled.tp, pooled.fp, pooled.fn), Fraction(3, 5))
    assert_metric(oracle_fpr_from_counts(pooled.fp, pooled.tn), Fraction(1, 10))
    assert float(Fraction(3, 5)) != float(Fraction(7, 12))  # pooled != macro
    assert_metric(
        oracle_pooled_rmse([[0.0, 0.0], [1.0, 2.0, 3.0]],
                           [[3.0, 4.0], [1.0, 2.0, 5.0]]),
        2.4083189157584592,
    )


# --- Hand case 22: count-form F1 edge table (ADR-2) ----------------------------
# (TP,FP,FN) -> F1 = 2TP/(2TP+FP+FN):
# (0,0,0): denom 0 -> UNDEFINED. (0,0,3): 0/3=0. (0,2,0): 0/2=0.
# (1,0,0): 2/2=1. (3,1,1): 6/8=3/4. (2,2,2): 4/8=1/2.
# Precision: (0,0) UNDEFINED; (0,5)=0; (3,1)=3/4.
# Recall: (0,0) UNDEFINED; (0,4)=0; (3,1)=3/4. FPR: (0,0) UNDEFINED; (1,3)=1/4.


def test_hand22_count_form_edge_table():
    assert_metric(oracle_f1_from_counts(0, 0, 0), None, UNDEF)
    assert_metric(oracle_f1_from_counts(0, 0, 3), Fraction(0, 1))
    assert_metric(oracle_f1_from_counts(0, 2, 0), Fraction(0, 1))
    assert_metric(oracle_f1_from_counts(1, 0, 0), Fraction(1, 1))
    assert_metric(oracle_f1_from_counts(3, 1, 1), Fraction(3, 4))
    assert_metric(oracle_f1_from_counts(2, 2, 2), Fraction(1, 2))
    assert_metric(oracle_precision_from_counts(0, 0), None, UNDEF)
    assert_metric(oracle_precision_from_counts(0, 5), Fraction(0, 1))
    assert_metric(oracle_precision_from_counts(3, 1), Fraction(3, 4))
    assert_metric(oracle_recall_from_counts(0, 0), None, UNDEF)
    assert_metric(oracle_recall_from_counts(0, 4), Fraction(0, 1))
    assert_metric(oracle_recall_from_counts(3, 1), Fraction(3, 4))
    assert_metric(oracle_fpr_from_counts(0, 0), None, UNDEF)
    assert_metric(oracle_fpr_from_counts(1, 3), Fraction(1, 4))


# --- Hand case 23: tau is honoured as a parameter ------------------------------
# true=[1,0], S={0}, pred=[0.3,0.6].
# tau=0.25: Shat={0,1} -> TP=1, FP=1, FN=0, TN=0.
# tau=0.50: Shat={1}   -> TP=0, FP=1, FN=1, TN=0.


def test_hand23_tau_parameter_respected():
    true, mask, pred = [1.0, 0.0], [True, False], [0.3, 0.6]
    assert oracle_signal_counts(true, pred, mask, 0.25) == SignalCounts(1, 1, 0, 0)
    assert oracle_signal_counts(true, pred, mask, 0.50) == SignalCounts(0, 1, 1, 0)


# --- Hand case 24: truth recomputation from hand-built components --------------
# G=3, K=2, C=2, conditions CTRL=0, A=1, AB=2.
# mu=[1,2,3]; B=[[1,0],[0,1],[1,1]]; m=[[1,2],[0,1]]; h=[[0.5,0,-0.5],[1,1,1]].
# mu0[0] = [1+1+0.5, 2+2+0, 3+(1+2)-0.5] = [2.5, 4, 5.5]
# mu0[1] = [1+0+1,   2+1+1, 3+(0+1)+1  ] = [2, 4, 5]
# Delta: CTRL=[0,0,0], A=[0.5,0,-1], AB=[0.5,0,-1].
# Targets: t0=(c0,CTRL) G=0,O=0; t1=(c0,A) G=0,O=0;
#          t2=(c1,A) G=[0,0,2],O=0; t3=(c0,AB) G=0,O=[0,0.75,0].
# true_delta: t0=[0,0,0]; t1=[0.5,0,-1]; t2=[0.5,0,1] (-1+2);
#             t3=[0.5,0.75,-1] (g1 signal comes from Omega alone).
# signal_mask: t0=[F,F,F]; t1=[T,F,T]; t2=[T,F,T]; t3=[T,T,T].
# target_mean: t0=[2.5,4,5.5]; t1=[3,4,4.5]; t2=[2.5,4,6]; t3=[3,4.75,4.5].
# All values are dyadic rationals, so exact equality is expected.


def _hand_components():
    return dict(
        gene_baseline=np.array([1.0, 2.0, 3.0]),
        background_loadings=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        latent_means=np.array([[1.0, 2.0], [0.0, 1.0]]),
        context_effects=np.array([[0.5, 0.0, -0.5], [1.0, 1.0, 1.0]]),
        delta_by_condition=np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, -1.0], [0.5, 0.0, -1.0]]
        ),
        gamma_by_target=np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]]
        ),
        omega_by_target=np.array(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.75, 0.0]]
        ),
        target_context=np.array([0, 0, 1, 0]),
        target_condition=np.array([0, 1, 1, 2]),
    )


def test_hand24_recompute_truth_hand_components():
    out = oracle_recompute_truth(**_hand_components())
    assert np.array_equal(out["control_mean"],
                          np.array([[2.5, 4.0, 5.5], [2.0, 4.0, 5.0]]))
    assert np.array_equal(
        out["true_delta"],
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, -1.0],
                  [0.5, 0.0, 1.0], [0.5, 0.75, -1.0]]),
    )
    assert np.array_equal(
        out["target_mean"],
        np.array([[2.5, 4.0, 5.5], [3.0, 4.0, 4.5],
                  [2.5, 4.0, 6.0], [3.0, 4.75, 4.5]]),
    )
    assert np.array_equal(
        out["signal_mask"],
        np.array([[False, False, False], [True, False, True],
                  [True, False, True], [True, True, True]]),
    )
    assert np.array_equal(out["invariant_mask"], ~out["signal_mask"])
    assert np.array_equal(
        out["interaction_delta"],
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                  [0.0, 0.0, 2.0], [0.0, 0.75, 0.0]]),
    )
    # Supplied omega_mask gives the same mask (generator definition).
    omega_mask = np.array(
        [[False, False, False], [False, False, False],
         [False, False, False], [False, True, False]]
    )
    out2 = oracle_recompute_truth(**_hand_components(), omega_mask=omega_mask)
    assert np.array_equal(out2["signal_mask"], out["signal_mask"])
    # A supplied omega_mask is authoritative for the mask even where the
    # Omega value is 0 (mask follows the mask, delta follows the value):
    # forcing t1 g1 into the Omega support flips only the mask bit.
    forced = omega_mask.copy()
    forced[1, 1] = True
    out3 = oracle_recompute_truth(**_hand_components(), omega_mask=forced)
    assert out3["signal_mask"][1].tolist() == [True, True, True]
    assert np.array_equal(out3["true_delta"], out["true_delta"])


# --- Hand case 25: oracle literals match the frozen types constants ------------


def test_hand25_oracle_constants_match_types():
    assert ORACLE_TAU_DEFAULT == TAU_PRED_DEFAULT == 0.25
    assert ORACLE_BLR_EPSILON == BLR_EPSILON == 1e-12
    assert ORACLE_OOD_MIN_GENES == Thresholds().ood_min_genes == 5


# --- Generator cross-checks: recomputation vs generator oracle arrays ----------


def _recompute(run, *, with_omega_mask=True):
    kwargs = dict(
        gene_baseline=run.gene_baseline,
        background_loadings=run.background_loadings,
        latent_means=run.latent_means,
        context_effects=run.context_effects,
        delta_by_condition=run.delta_by_condition,
        gamma_by_target=run.gamma_by_target,
        omega_by_target=run.omega_by_target,
        target_context=run.oracle["target_context"],
        target_condition=run.oracle["target_condition"],
    )
    if with_omega_mask:
        kwargs["omega_mask"] = run.oracle["omega_mask"]
    return oracle_recompute_truth(**kwargs)


@pytest.mark.parametrize("preset", list(Preset))
def test_recompute_matches_generator_all_presets(preset):
    run = generate(preset_config(preset))
    out = _recompute(run)
    # Delta and masks: exact (same three-term addition, same support logic).
    assert np.array_equal(out["true_delta"], run.oracle["true_delta"])
    assert np.array_equal(out["signal_mask"], run.oracle["signal_mask"])
    assert np.array_equal(out["invariant_mask"], run.oracle["invariant_mask"])
    assert np.array_equal(out["interaction_delta"], run.oracle["interaction_delta"])
    # Means: loop fsum vs generator matmul may differ by ~1 ulp.
    assert np.allclose(out["control_mean"], run.oracle["control_mean"],
                       rtol=0, atol=1e-12)
    assert np.allclose(out["target_mean"], run.oracle["target_mean"],
                       rtol=0, atol=1e-12)
    # Deriving Omega support from omega != 0 gives identical masks.
    out_no_mask = _recompute(run, with_omega_mask=False)
    assert np.array_equal(out_no_mask["signal_mask"], run.oracle["signal_mask"])


def _target_index(run, context_id, condition_id):
    for i, t in enumerate(run.targets):
        if t.context_id == context_id and t.condition_id == condition_id:
            return i
    raise AssertionError(f"target {context_id}/{condition_id} missing")


def test_q_exclusion_recompute_confounded_preset():
    """BOOK 7.1: q shifts observed latents only, never the truth.

    The recomputation signature has no q parameter at all, yet its
    true_delta equals the generator's exactly on the confounded
    preset -- while the observed train shift (perturbed cell mean
    minus CTRL cell mean) differs from that truth by ~B.q.
    """
    params = inspect.signature(oracle_recompute_truth).parameters
    assert not any("q_" in name or name == "q" for name in params)
    run = generate(preset_config(Preset.CONTEXT_CONFOUNDED))
    out = _recompute(run)
    assert np.array_equal(out["true_delta"], run.oracle["true_delta"])
    ctrl_idx = run.condition_ids.index("CTRL")
    assert np.all(run.q_offsets[:, ctrl_idx] == 0)
    B = run.background_loadings
    for c, ctx in enumerate(run.manifest.context_ids):
        ctrl_mean = run.X_train[
            (run.cell_context == c) & (run.cell_condition == ctrl_idx)
        ].mean(axis=0)
        for cid in ("PERT_A", "PERT_B", "PERT_C", "PERT_D"):
            p = run.condition_ids.index(cid)
            assert run.q_offsets[c, p, 0] == 0.8  # q is really injected
            observed = run.X_train[
                (run.cell_context == c) & (run.cell_condition == p)
            ].mean(axis=0) - ctrl_mean
            t = _target_index(run, ctx, cid)
            truth = out["true_delta"][t]
            residual = observed - truth
            bq = B @ run.q_offsets[c, p]
            # Observed shift carries the q background shift; truth does not.
            # (Correlation via the oracle's own Pearson, not a library call.)
            assert float(np.mean(np.abs(residual))) > 0.2
            corr_value, corr_status = oracle_pearson(residual, bq)
            assert corr_status is OK and corr_value > 0.7
            assert float(np.max(np.abs(bq))) > 0.1  # q term is non-trivial
            assert not np.allclose(observed, truth, atol=0.05)


@pytest.mark.parametrize("preset", [Preset.ADDITIVE_OOD, Preset.SIGN_FLIP])
def test_additive_identity_recompute(preset):
    """BOOK 7.2: recomputed combo delta = sum of recomputed singles."""
    run = generate(preset_config(preset))
    out = _recompute(run)
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    for ctx in run.manifest.context_ids:
        for cid, spec in catalog.items():
            if len(spec.components) != 2:
                continue
            a, b = spec.components
            combo = out["true_delta"][_target_index(run, ctx, cid)]
            expected = (
                out["true_delta"][_target_index(run, ctx, a)]
                + out["true_delta"][_target_index(run, ctx, b)]
            )
            assert np.array_equal(combo, expected), (preset, ctx, cid)


def test_interaction_identity_recompute():
    """BOOK 7.2: interaction combo = singles + Omega (recomputed)."""
    run = generate(preset_config(Preset.INTERACTION_OOD))
    out = _recompute(run)
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    for ctx in run.manifest.context_ids:
        for cid, spec in catalog.items():
            if len(spec.components) != 2:
                continue
            a, b = spec.components
            t = _target_index(run, ctx, cid)
            singles = (
                out["true_delta"][_target_index(run, ctx, a)]
                + out["true_delta"][_target_index(run, ctx, b)]
            )
            assert np.array_equal(out["true_delta"][t], singles + run.omega_by_target[t])
            assert not np.array_equal(out["true_delta"][t], singles)


def test_exact_oracle_witness_book8():
    """BOOK 8 exact-oracle gate on oracle-recomputed truth.

    Predicting the recomputed true delta on a signal cell gives
    F1 = 1, FPR = 0, RMSE = 0 (<= 1e-10). The CTRL cell has empty S,
    so its F1 is UNDEFINED while RMSE/FPR stay 0 -- the section 8
    F1 gate is a signal-cell statement.
    """
    run = generate(preset_config(Preset.SPARSE_SIGNAL))
    out = _recompute(run)
    t = _target_index(run, "CTX_A", "PERT_A")
    true, mask = out["true_delta"][t], out["signal_mask"][t]
    assert mask.any() and (~mask).any()
    assert_metric(oracle_f1(true, true, mask, TAU), 1.0)
    assert_metric(oracle_fpr(true, true, mask, TAU), 0.0)
    value, status = oracle_delta_rmse(true, true)
    assert status is OK and value <= Thresholds().exact_oracle_rmse_max
    assert_metric(oracle_sign_accuracy(true, true, mask), 1.0)
    assert_metric(oracle_blr(true, mask), 0.0)
    t_ctrl = _target_index(run, "CTX_A", "CTRL")
    true_c, mask_c = out["true_delta"][t_ctrl], out["signal_mask"][t_ctrl]
    assert not mask_c.any()
    assert_metric(oracle_f1(true_c, true_c, mask_c, TAU), None, UNDEF)
    assert_metric(oracle_delta_rmse(true_c, true_c), 0.0)


def test_baseline_only_witness_book8():
    """BOOK 8 baseline-only witness on background_dominant.

    Predicting zero delta everywhere: pooled signal F1 = 0 (<= 0.05)
    while pooled raw R2 (predicting control means) stays >= 0.90 --
    the separation the product exists to expose.
    """
    run = generate(preset_config(Preset.BACKGROUND_DOMINANT))
    out = _recompute(run)
    counts = []
    for t in range(out["true_delta"].shape[0]):
        true, mask = out["true_delta"][t], out["signal_mask"][t]
        counts.append(oracle_signal_counts(true, np.zeros_like(true), mask, TAU))
    pooled = oracle_pooled_counts(counts)
    f1_value, f1_status = oracle_f1_from_counts(pooled.tp, pooled.fp, pooled.fn)
    assert f1_status is OK and f1_value <= Thresholds().baseline_only_f1_max
    pred_mean = out["control_mean"][run.oracle["target_context"]]
    r2_value, r2_status = oracle_raw_r2(
        out["target_mean"].ravel(), pred_mean.ravel()
    )
    assert r2_status is OK and r2_value >= Thresholds().baseline_only_r2_min


# --- Input plumbing: NumPy arrays and 0/1 masks behave like lists --------------


def test_numpy_and_int_mask_inputs():
    true = np.array([1.0, -2.0, 0.0, 0.0])
    pred = np.array([1.0, -2.0, 0.5, 0.0])
    mask_int = np.array([1, 1, 0, 0])
    # Shat={0,1,2} -> TP=2, FP=1, FN=0, TN=1 (same as list inputs).
    assert oracle_signal_counts(true, pred, mask_int, TAU) == SignalCounts(2, 1, 0, 1)
    assert oracle_signal_counts(
        true.tolist(), pred.tolist(), [True, True, False, False], TAU
    ) == SignalCounts(2, 1, 0, 1)
    assert_metric(oracle_pearson(np.array([1.0, 2, 3, 4, 5]),
                                 np.array([3.0, 5, 7, 9, 11])), 1.0)


# --- Fail-closed validation -----------------------------------------------------


def test_validation_fails_closed():
    with pytest.raises(ValueError):
        oracle_signal_counts([1.0, 2.0], [1.0], [True, False], TAU)
    with pytest.raises(ValueError):
        oracle_delta_rmse([float("nan")], [0.0])
    with pytest.raises(ValueError):
        oracle_delta_rmse([float("inf")], [0.0])
    with pytest.raises(ValueError):
        oracle_signal_counts([1.0], [1.0], [True], 0.0)
    with pytest.raises(ValueError):
        oracle_signal_counts([1.0], [1.0], [True], -0.25)
    with pytest.raises(ValueError):
        oracle_blr([1.0], [True], epsilon=0.0)
    with pytest.raises(ValueError):
        oracle_pearson([1.0] * 5, [1.0] * 5, min_genes=0)
    with pytest.raises(ValueError):
        oracle_f1_from_counts(-1, 0, 0)
    with pytest.raises(ValueError):
        oracle_signal_counts([1.0], [1.0], [2], TAU)
    with pytest.raises(ValueError):
        oracle_pooled_counts([])
    bad = _hand_components()
    bad["context_effects"] = np.zeros((3, 3))
    with pytest.raises(ValueError):
        oracle_recompute_truth(**bad)


# --- Independence: oracle_reference must not import production metrics ---------
# Allowed: perturbationsplit.core.types (MetricStatus enum only, stated in
# the module docstring). Forbidden: perturbationsplit.core.metrics (the
# production implementation under test) and perturbationsplit.core.generator
# (metric expectations must not come from generator code), plus SciPy /
# np.corrcoef shortcuts that would replace the first-principles formulas.


def test_oracle_reference_independence_ast():
    source = Path(__file__).with_name("oracle_reference.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules: set[str] = set()
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            imported_modules.add(node.module or "")
            for alias in node.names:
                imported_names.add(alias.name)
    # No production metrics, no generator, no SciPy -- in any import form.
    for module in imported_modules:
        assert "metrics" not in module, module
        assert "generator" not in module, module
        assert not module.startswith("scipy"), module
    # The only perturbationsplit import is core.types (enums allowed).
    ps_modules = {m for m in imported_modules if m.startswith("perturbationsplit")}
    assert ps_modules == {"perturbationsplit.core.types"}
    assert "MetricStatus" in imported_names
    # Top-level imports are exactly the plumbing + stdlib set.
    top_level = {m.split(".")[0] for m in imported_modules}
    assert top_level <= {"__future__", "math", "fractions", "typing",
                         "numpy", "perturbationsplit"}
    # First-principles formulas: no correlation shortcuts in code
    # (attribute/name nodes only -- the docstring may name them).
    code_names = {
        node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    } | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not (code_names & {"corrcoef", "polyfit", "pearsonr", "linalg"})
