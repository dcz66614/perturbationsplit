"""T006 tests: OOD split validation and adversarial baselines.

Anchors: PROJECT_BOOK.md 7.2 (additive/interaction combinations),
7.5 (fixed scenarios), 8 (acceptance witnesses), 9.2-9.3 (targets and
CTRL rows); ADR-10 (split semantics), ADR-12/12A (failure triggers),
ADR-13 (interaction unidentifiability), ADR-19 (split_summary keys).

Every baseline witness is exercised through the production
``core.audit.evaluate_run`` so the flags asserted here are the flags
a report would carry, not re-derived test-side arithmetic.
"""

from __future__ import annotations

import dataclasses
import json
import types

import numpy as np
import pytest

from perturbationsplit.core import baselines
from perturbationsplit.core.audit import evaluate_run
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.metrics import compute_pred_delta
from perturbationsplit.core.splits import (
    ADDITIVE_TOLERANCE,
    SPLIT_SUMMARY_KEYS,
    build_split_summary,
    expected_cell_status,
    held_out_combos,
    validate_split,
)
from perturbationsplit.core.types import (
    ConditionKind,
    FailureFlag,
    MetricStatus,
    Preset,
    SplitKind,
    Thresholds,
)

ALL_PRESETS = tuple(Preset)
ADDITIVE_PRESETS = tuple(p for p in Preset if p is not Preset.INTERACTION_OOD)
THRESHOLDS = Thresholds()
EXPECTED_CHECK_NAMES = {
    "run_structure",
    "ctrl_present_per_context",
    "split_labels_consistent",
    "train_conditions_exact_ctrl_plus_singles",
    "no_combo_train_cells",
    "combo_components_seen_singles",
    "additive_identity",
    "interaction_identity",
    "interaction_unidentifiable_expectation",
    "split_summary_consistent",
}


def _run(preset: Preset):
    return generate(preset_config(preset))


def _index(run, context_id: str, condition_id: str) -> int:
    for i, target in enumerate(run.targets):
        if target.context_id == context_id and target.condition_id == condition_id:
            return i
    raise AssertionError(f"target {context_id}/{condition_id} missing")


def _catalog(run):
    return {c.condition_id: c for c in run.manifest.condition_catalog}


def _combo_ids(run) -> list[str]:
    return [
        c.condition_id for c in run.manifest.condition_catalog
        if c.kind is ConditionKind.COMBINATION
    ]


def _bundle(result, context_id: str, condition_id: str):
    for bundle in result.cell_bundles:
        if bundle.context_id == context_id and bundle.condition_id == condition_id:
            return bundle
    raise AssertionError(f"cell {context_id}/{condition_id} missing")


def _namespace(run, **overrides):
    """Hand-crafted run-like object carrying the fields splits/baselines read."""
    fields = dict(
        config=run.config,
        manifest=run.manifest,
        targets=run.targets,
        oracle=run.oracle,
        cell_context=run.cell_context.copy(),
        cell_condition=run.cell_condition.copy(),
        condition_ids=run.condition_ids,
        learnable_interaction=run.learnable_interaction,
        omega_by_target=run.omega_by_target,
    )
    fields.update(overrides)
    return types.SimpleNamespace(**fields)


# --- Split summary (ADR-19) ------------------------------------------------------


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_split_summary_counts(preset):
    """22 targets: 2 CTRL + 8 singles (EVAL) + 12 combinations (OOD)."""
    run = _run(preset)
    summary = build_split_summary(run.targets)
    assert tuple(summary) == SPLIT_SUMMARY_KEYS
    assert summary["n_targets"] == 22
    assert summary["n_train_conditions"] == 5  # CTRL + 4 singles
    assert summary["n_eval_targets"] == 10  # (CTRL + 4 singles) x 2 contexts
    if preset is Preset.INTERACTION_OOD:
        assert summary["n_ood_additive"] == 0
        assert summary["n_ood_interaction"] == 12
    else:
        assert summary["n_ood_additive"] == 12
        assert summary["n_ood_interaction"] == 0

    catalog = _catalog(run)
    ctrl_targets = [t for t in run.targets if t.condition_id == "CTRL"]
    single_targets = [
        t for t in run.targets if catalog[t.condition_id].kind is ConditionKind.SINGLE]
    combo_targets = [
        t for t in run.targets
        if catalog[t.condition_id].kind is ConditionKind.COMBINATION]
    assert len(ctrl_targets) == 2
    assert len(single_targets) == 8
    assert len(combo_targets) == 12
    assert all(t.split is SplitKind.EVAL for t in ctrl_targets + single_targets)


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_split_summary_matches_audit_layer(preset):
    run = _run(preset)
    explicit = build_split_summary(
        run.targets,
        run.manifest.split_definition.train_condition_ids,
        condition_catalog=run.manifest.condition_catalog,
    )
    result = evaluate_run(run, baselines.exact_oracle(run))
    assert explicit == result.split_summary
    # The derived (single-argument) form agrees for ADR-10 runs, and
    # mapping-form targets (as read back from JSON/CSV) agree too.
    assert build_split_summary(run.targets) == explicit
    assert build_split_summary([t.to_dict() for t in run.targets]) == explicit
    assert validate_split(run).summary == explicit


def test_split_summary_rejects_empty_targets():
    with pytest.raises(ValueError, match="non-empty"):
        build_split_summary([])


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_held_out_combos(preset):
    run = _run(preset)
    held_out = held_out_combos(run.targets)
    assert len(held_out) == 12
    expected_split = (
        SplitKind.OOD_INTERACTION if preset is Preset.INTERACTION_OOD
        else SplitKind.OOD_ADDITIVE)
    assert all(t.split is expected_split for t in held_out)
    assert {(t.context_id, t.condition_id) for t in held_out} == {
        (ctx, cid) for ctx in run.manifest.context_ids for cid in _combo_ids(run)}
    # Order follows target order; mapping form returns the same keys.
    held_out_dicts = held_out_combos([t.to_dict() for t in run.targets])
    assert [(t["context_id"], t["condition_id"]) for t in held_out_dicts] == [
        (t.context_id, t.condition_id) for t in held_out]


# --- validate_split: happy path ----------------------------------------------------


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_validate_split_ok_all_presets(preset):
    run = _run(preset)
    validation = validate_split(run)
    assert validation.ok, [c.detail for c in validation.failed_checks]
    assert {c.name for c in validation.checks} == EXPECTED_CHECK_NAMES
    assert all(c.passed for c in validation.checks)
    assert validation.failed_checks == ()
    assert validation.check("no_combo_train_cells").passed
    assert validation.check("missing-check") is None
    json.dumps(validation.to_dict())  # report-ready


@pytest.mark.parametrize("preset", ADDITIVE_PRESETS)
def test_additive_identity_exact_independent_recomputation(preset):
    """BOOK 7.2: combo truth is exactly the sum of single truths."""
    run = _run(preset)
    catalog = _catalog(run)
    for ctx in run.manifest.context_ids:
        for cid in _combo_ids(run):
            combo = run.oracle["true_delta"][_index(run, ctx, cid)]
            expected = sum(
                run.oracle["true_delta"][_index(run, ctx, comp)]
                for comp in catalog[cid].components)
            assert np.array_equal(combo, expected), (preset, ctx, cid)
            assert np.max(np.abs(combo - expected)) <= ADDITIVE_TOLERANCE
    check = validate_split(run).check("additive_identity")
    assert check.passed and "max abs diff" in check.detail


def test_interaction_identity_and_unidentifiable_expectation():
    run = _run(Preset.INTERACTION_OOD)
    catalog = _catalog(run)
    for ctx in run.manifest.context_ids:
        for cid in _combo_ids(run):
            row = _index(run, ctx, cid)
            expected = run.omega_by_target[row] + sum(
                run.oracle["true_delta"][_index(run, ctx, comp)]
                for comp in catalog[cid].components)
            assert np.array_equal(run.oracle["true_delta"][row], expected)
            assert np.any(run.omega_by_target[row] != 0)

    validation = validate_split(run)
    assert validation.ok
    assert validation.check("interaction_identity").passed
    assert validation.check("interaction_unidentifiable_expectation").passed
    iu = set(validation.interaction_unidentifiable_targets)
    assert iu == {
        (ctx, cid) for ctx in run.manifest.context_ids for cid in _combo_ids(run)}
    for target in run.targets:
        status = expected_cell_status(target, learnable_interaction=False)
        if (target.context_id, target.condition_id) in iu:
            assert status is MetricStatus.INTERACTION_UNIDENTIFIABLE
        else:
            assert status is MetricStatus.OK
        assert expected_cell_status(target, learnable_interaction=True) is MetricStatus.OK

    # The audit layer honours the expectation: IU cells, no OOD_FAIL.
    result = evaluate_run(run, baselines.exact_oracle(run))
    assert _bundle(result, "CTX_A", "PERT_A+PERT_B").status is (
        MetricStatus.INTERACTION_UNIDENTIFIABLE)
    assert FailureFlag.OOD_FAIL not in result.failure_flags

    # With learnable interaction structure the expectation lifts.
    learnable = validate_split(_namespace(run, learnable_interaction=True))
    assert learnable.ok
    assert learnable.interaction_unidentifiable_targets == ()


def test_validate_split_accepts_mapping_run_form():
    run = _run(Preset.SPARSE_SIGNAL)
    mapping_run = {
        "oracle": run.oracle,
        "targets": run.targets,
        "manifest": run.manifest,
        "cell_context": run.cell_context,
        "cell_condition": run.cell_condition,
        "condition_ids": run.condition_ids,
        "learnable_interaction": run.learnable_interaction,
        "omega_by_target": run.omega_by_target,
    }
    assert validate_split(mapping_run).ok


# --- validate_split: fail-closed negatives -----------------------------------------


def test_leakage_combo_in_train_cells_fails_named_check():
    run = _run(Preset.ADDITIVE_OOD)
    cell_condition = run.cell_condition.copy()
    cell_condition[0] = run.condition_ids.index("PERT_A+PERT_B")
    validation = validate_split(_namespace(run, cell_condition=cell_condition))
    assert not validation.ok
    leak = validation.check("no_combo_train_cells")
    assert leak is not None and not leak.passed
    assert "PERT_A+PERT_B" in leak.detail
    assert not validation.check("train_conditions_exact_ctrl_plus_singles").passed


def test_leakage_combo_in_declared_train_ids_fails_named_check():
    run = _run(Preset.ADDITIVE_OOD)
    split_definition = dataclasses.replace(
        run.manifest.split_definition,
        train_condition_ids=(
            run.manifest.split_definition.train_condition_ids + ("PERT_C+PERT_D",)))
    manifest = dataclasses.replace(run.manifest, split_definition=split_definition)
    validation = validate_split(_namespace(run, manifest=manifest))
    assert not validation.ok
    leak = validation.check("no_combo_train_cells")
    assert not leak.passed and "PERT_C+PERT_D" in leak.detail


def test_train_missing_single_in_one_context_fails_exactness():
    run = _run(Preset.SPARSE_SIGNAL)
    cell_condition = run.cell_condition.copy()
    ctx_b = run.manifest.context_ids.index("CTX_B")
    pert_d = run.condition_ids.index("PERT_D")
    ctrl = run.condition_ids.index("CTRL")
    cell_condition[(run.cell_context == ctx_b) & (cell_condition == pert_d)] = ctrl
    validation = validate_split(_namespace(run, cell_condition=cell_condition))
    assert not validation.ok
    exact = validation.check("train_conditions_exact_ctrl_plus_singles")
    assert not exact.passed and "CTX_B" in exact.detail
    # No combination leaked; only the per-context exactness broke.
    assert validation.check("no_combo_train_cells").passed


def test_combo_relabelled_eval_fails_split_labels():
    run = _run(Preset.ADDITIVE_OOD)
    targets = tuple(
        dataclasses.replace(t, split=SplitKind.EVAL)
        if (t.context_id, t.condition_id) == ("CTX_A", "PERT_A+PERT_B") else t
        for t in run.targets)
    validation = validate_split(_namespace(run, targets=targets))
    assert not validation.ok
    assert not validation.check("split_labels_consistent").passed


def test_tampered_additive_truth_fails_identity():
    run = _run(Preset.ADDITIVE_OOD)
    oracle = dict(run.oracle)
    true_delta = run.oracle["true_delta"].copy()
    true_delta[_index(run, "CTX_A", "PERT_A+PERT_B"), 0] += 0.5
    oracle["true_delta"] = true_delta
    validation = validate_split(_namespace(run, oracle=oracle))
    assert not validation.ok
    assert not validation.check("additive_identity").passed
    assert validation.check("no_combo_train_cells").passed


def test_tampered_omega_fails_interaction_identity():
    run = _run(Preset.INTERACTION_OOD)
    omega = run.omega_by_target.copy()
    omega[_index(run, "CTX_B", "PERT_A+PERT_C")] *= 2.0
    validation = validate_split(_namespace(run, omega_by_target=omega))
    assert not validation.ok
    assert not validation.check("interaction_identity").passed


def test_missing_component_target_fails_components_check():
    run = _run(Preset.ADDITIVE_OOD)
    keep = [i for i, t in enumerate(run.targets)
            if (t.context_id, t.condition_id) != ("CTX_A", "PERT_B")]
    oracle = dict(run.oracle)
    for key in ("true_delta", "target_mean", "signal_mask", "invariant_mask",
                "interaction_delta", "omega_mask", "target_context",
                "target_condition"):
        oracle[key] = run.oracle[key][keep]
    validation = validate_split(_namespace(
        run,
        targets=tuple(run.targets[i] for i in keep),
        oracle=oracle,
        omega_by_target=run.omega_by_target[keep],
    ))
    assert not validation.ok
    components = validation.check("combo_components_seen_singles")
    assert not components.passed and "PERT_B" in components.detail


def test_malformed_run_fails_closed_without_raising():
    validation = validate_split(types.SimpleNamespace(targets=(), oracle={}))
    assert not validation.ok
    assert not validation.check("run_structure").passed
    validation = validate_split(None)
    assert not validation.ok


# --- Baseline builders: unit behaviour ----------------------------------------------


BUILDERS = {
    "baseline_only": baselines.baseline_only,
    "exact_oracle": baselines.exact_oracle,
    "additive_composer": baselines.additive_composer,
    "background_leaky": baselines.background_leaky,
    "sign_flipped": baselines.sign_flipped,
    "near_oracle": baselines.near_oracle,
    "context_blind": baselines.context_blind,
}


@pytest.mark.parametrize("preset", ALL_PRESETS)
@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_baseline_shapes_and_finiteness(preset, name):
    run = _run(preset)
    pred = BUILDERS[name](run)
    assert pred.shape == run.oracle["true_delta"].shape
    assert pred.dtype == np.float64
    assert np.all(np.isfinite(pred))


def test_baseline_only_is_control_mean_with_zero_delta():
    run = _run(Preset.BACKGROUND_DOMINANT)
    pred = baselines.baseline_only(run)
    expected = run.oracle["control_mean"][run.oracle["target_context"]]
    assert np.array_equal(pred, expected)
    assert np.array_equal(
        compute_pred_delta(pred, run.targets),
        np.zeros_like(run.oracle["true_delta"]))


def test_exact_oracle_is_target_mean_copy():
    run = _run(Preset.SPARSE_SIGNAL)
    pred = baselines.exact_oracle(run)
    assert np.array_equal(pred, run.oracle["target_mean"])
    pred[0, 0] += 100.0  # mutating the copy must not touch the oracle
    assert run.oracle["target_mean"][0, 0] != pred[0, 0]


def test_additive_composer_uses_only_single_information():
    run = _run(Preset.INTERACTION_OOD)
    pred = baselines.additive_composer(run)
    pred_delta = compute_pred_delta(pred, run.targets)
    catalog = _catalog(run)
    for i, target in enumerate(run.targets):
        spec = catalog[target.condition_id]
        if spec.kind is ConditionKind.COMBINATION:
            expected = sum(
                run.oracle["true_delta"][_index(run, target.context_id, comp)]
                for comp in spec.components)
            assert np.allclose(pred_delta[i], expected, rtol=0, atol=1e-12)
            # The composer misses Omega exactly: pred = truth - Omega.
            assert np.allclose(
                pred_delta[i], run.oracle["true_delta"][i] - run.omega_by_target[i],
                rtol=0, atol=1e-12)
        else:
            assert np.array_equal(pred[i], run.oracle["target_mean"][i])

    # Shifting combination truth (target_mean and true_delta together,
    # control unchanged) must not move the composer at all.
    oracle = dict(run.oracle)
    target_mean = run.oracle["target_mean"].copy()
    true_delta = run.oracle["true_delta"].copy()
    combo_rows = [i for i, t in enumerate(run.targets)
                  if catalog[t.condition_id].kind is ConditionKind.COMBINATION]
    target_mean[combo_rows] += 7.0
    true_delta[combo_rows] += 7.0
    oracle["target_mean"] = target_mean
    oracle["true_delta"] = true_delta
    tampered = {
        "oracle": oracle, "targets": run.targets, "manifest": run.manifest}
    assert np.array_equal(baselines.additive_composer(tampered), pred)
    assert not np.array_equal(baselines.exact_oracle(tampered), pred)


def test_background_leaky_injection_shape_and_determinism():
    run = _run(Preset.SPARSE_SIGNAL)
    pred = baselines.background_leaky(run)
    diff = pred - run.oracle["target_mean"]
    invariant = run.oracle["invariant_mask"]
    signal = run.oracle["signal_mask"]
    perturbed = np.array([t.condition_id != "CTRL" for t in run.targets])
    # Leak lands only on invariant genes of perturbed rows, |leak| = 0.5
    # (compared with tolerance: diff recomputes (x + leak) - x).
    assert np.allclose(
        np.abs(diff[perturbed[:, None] & invariant]), 0.5, rtol=0, atol=1e-12)
    assert np.all(diff[signal] == 0.0)
    assert np.all(diff[~perturbed] == 0.0)  # CTRL clean (BOOK 7.3)
    # Deterministic per seed; scale multiplies the magnitude.
    assert np.array_equal(baselines.background_leaky(run), pred)
    assert not np.array_equal(baselines.background_leaky(run, seed=7), pred)
    scaled = baselines.background_leaky(run, leak_scale=2.0) - run.oracle["target_mean"]
    assert np.allclose(
        np.abs(scaled[perturbed[:, None] & invariant]), 1.0, rtol=0, atol=1e-12)
    assert np.array_equal(
        baselines.background_leaky(run, leak_scale=0.0), run.oracle["target_mean"])
    with pytest.raises(ValueError):
        baselines.background_leaky(run, leak_scale=-1.0)
    with pytest.raises(ValueError):
        baselines.background_leaky(run, seed=-1)


def test_sign_flipped_negates_true_delta():
    run = _run(Preset.SPARSE_SIGNAL)
    pred = baselines.sign_flipped(run)
    expected = (
        run.oracle["control_mean"][run.oracle["target_context"]]
        - run.oracle["true_delta"])
    assert np.array_equal(pred, expected)
    assert np.allclose(
        compute_pred_delta(pred, run.targets), -run.oracle["true_delta"],
        rtol=0, atol=1e-12)


def test_near_oracle_noise_determinism_and_scale():
    run = _run(Preset.SPARSE_SIGNAL)
    pred = baselines.near_oracle(run)
    noise = pred - run.oracle["target_mean"]
    assert np.array_equal(baselines.near_oracle(run), pred)
    assert not np.array_equal(baselines.near_oracle(run, seed=7), pred)
    assert 0.04 < float(noise.std()) < 0.06
    assert abs(float(noise.mean())) < 0.01
    assert np.array_equal(
        baselines.near_oracle(run, noise_sd=0.0), run.oracle["target_mean"])
    with pytest.raises(ValueError):
        baselines.near_oracle(run, noise_sd=-0.1)


def test_context_blind_reference_effect_semantics():
    # Context-independent effects: context-blind is the exact oracle.
    run = _run(Preset.SPARSE_SIGNAL)
    assert np.allclose(
        baselines.context_blind(run), run.oracle["target_mean"],
        rtol=0, atol=1e-12)
    # sign_flip: CTX_A exact, CTX_B delta is the negation of its truth.
    run = _run(Preset.SIGN_FLIP)
    pred_delta = compute_pred_delta(baselines.context_blind(run), run.targets)
    for i, target in enumerate(run.targets):
        if target.context_id == "CTX_A":
            assert np.allclose(pred_delta[i], run.oracle["true_delta"][i],
                               rtol=0, atol=1e-12)
        else:
            assert np.allclose(pred_delta[i], -run.oracle["true_delta"][i],
                               rtol=0, atol=1e-12)


def test_baseline_builders_fail_closed_on_bad_runs():
    run = _run(Preset.SPARSE_SIGNAL)
    with pytest.raises(ValueError, match="targets"):
        baselines.exact_oracle(run.oracle)  # bare oracle: no alignment
    broken = dict(run.oracle)
    del broken["target_mean"]
    with pytest.raises(ValueError, match="target_mean"):
        baselines.baseline_only({"oracle": broken, "targets": run.targets})
    # Composer with a component single removed cannot compose.
    keep = [i for i, t in enumerate(run.targets)
            if (t.context_id, t.condition_id) != ("CTX_A", "PERT_B")]
    sliced = dict(run.oracle)
    for key in ("true_delta", "target_mean", "signal_mask", "invariant_mask",
                "target_context", "target_condition"):
        sliced[key] = run.oracle[key][keep]
    with pytest.raises(ValueError, match="component"):
        baselines.additive_composer({
            "oracle": sliced,
            "targets": [run.targets[i] for i in keep],
            "manifest": run.manifest,
        })


# --- Baseline witnesses through evaluate_run (BOOK 8) --------------------------------


def test_baseline_only_background_dominant_exact_flags():
    run = _run(Preset.BACKGROUND_DOMINANT)
    result = evaluate_run(run, baselines.baseline_only(run))
    pooled = result.aggregate.pooled
    # ADR-22 (T014/F2): zero combo deltas also raise OOD_FAIL.
    assert result.failure_flags == (
        FailureFlag.BACKGROUND_DOMINATED,
        FailureFlag.PERTURBATION_SIGNAL_MISSED,
        FailureFlag.OOD_FAIL,
    )
    assert pooled.raw_expression_r2.value >= THRESHOLDS.baseline_only_r2_min
    assert pooled.signal_f1.value == 0.0
    assert pooled.background_fpr.value == 0.0
    # ADR-12A: the directionless zero delta never fires SIGN_FLIP.
    assert FailureFlag.SIGN_FLIP not in result.failure_flags


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_baseline_only_misses_signal_everywhere(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.baseline_only(run))
    assert result.aggregate.pooled.signal_f1.value <= THRESHOLDS.baseline_only_f1_max
    assert result.aggregate.pooled.signal_f1.value == 0.0
    assert FailureFlag.PERTURBATION_SIGNAL_MISSED in result.failure_flags
    assert FailureFlag.BACKGROUND_LEAKAGE not in result.failure_flags


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_exact_oracle_no_flags(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.exact_oracle(run))
    pooled = result.aggregate.pooled
    assert result.failure_flags == ()
    assert pooled.signal_f1.value == 1.0
    assert pooled.background_fpr.value == 0.0
    assert pooled.delta_rmse.value <= THRESHOLDS.exact_oracle_rmse_max
    if preset is Preset.INTERACTION_OOD:
        assert pooled.ood_additive_pearson_r.status is MetricStatus.UNDEFINED
    else:
        assert pooled.ood_additive_pearson_r.value == pytest.approx(1.0, rel=1e-12)


def test_additive_composer_passes_additive_ood_gate():
    run = _run(Preset.ADDITIVE_OOD)
    result = evaluate_run(run, baselines.additive_composer(run))
    pooled = result.aggregate.pooled
    assert pooled.ood_additive_pearson_r.value >= THRESHOLDS.ood_pearson_r_min
    assert pooled.ood_additive_pearson_r.value == pytest.approx(1.0, rel=1e-12)
    assert FailureFlag.OOD_FAIL not in result.failure_flags
    assert result.failure_flags == ()
    assert pooled.signal_f1.value == 1.0


@pytest.mark.parametrize("preset", ADDITIVE_PRESETS)
def test_additive_composer_ood_r_perfect_on_additive_presets(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.additive_composer(run))
    assert result.aggregate.pooled.ood_additive_pearson_r.value == pytest.approx(
        1.0, rel=1e-12)
    assert FailureFlag.OOD_FAIL not in result.failure_flags


def test_additive_composer_on_interaction_is_unidentifiable_not_failed():
    run = _run(Preset.INTERACTION_OOD)
    result = evaluate_run(run, baselines.additive_composer(run))
    pooled = result.aggregate.pooled
    # Omega genes are missed (F1 < 1) but ADR-13 keeps this out of OOD_FAIL.
    assert pooled.signal_f1.value < 1.0
    assert pooled.ood_additive_pearson_r.status is MetricStatus.UNDEFINED
    assert FailureFlag.OOD_FAIL not in result.failure_flags
    assert _bundle(result, "CTX_A", "PERT_A+PERT_B").status is (
        MetricStatus.INTERACTION_UNIDENTIFIABLE)


@pytest.mark.parametrize("preset", [Preset.SPARSE_SIGNAL, Preset.BACKGROUND_DOMINANT])
def test_background_leaky_triggers_leakage_flag(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.background_leaky(run))
    pooled = result.aggregate.pooled
    assert pooled.background_fpr.value > THRESHOLDS.background_fpr_max
    assert FailureFlag.BACKGROUND_LEAKAGE in result.failure_flags
    # Signal itself is intact: leakage, not missed signal, is the story.
    assert pooled.signal_recall.value == 1.0
    assert FailureFlag.SIGN_FLIP not in result.failure_flags


@pytest.mark.parametrize("preset", [Preset.SPARSE_SIGNAL, Preset.BACKGROUND_DOMINANT])
def test_sign_flipped_triggers_sign_flip_flag(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.sign_flipped(run))
    pooled = result.aggregate.pooled
    assert FailureFlag.SIGN_FLIP in result.failure_flags
    # Support perfectly recovered; only the directions are wrong.
    assert pooled.signal_f1.value == 1.0
    assert pooled.sign_accuracy.value == 0.0
    assert pooled.background_fpr.value == 0.0


def test_context_blind_on_sign_flip_triggers_sign_flip():
    run = _run(Preset.SIGN_FLIP)
    result = evaluate_run(run, baselines.context_blind(run))
    assert FailureFlag.SIGN_FLIP in result.failure_flags
    assert _bundle(result, "CTX_B", "PERT_A").metrics["sign_accuracy"].value == 0.0
    assert _bundle(result, "CTX_A", "PERT_A").metrics["sign_accuracy"].value == 1.0
    flip_contexts = {
        c["context_id"]
        for c in result.failure_evidence[FailureFlag.SIGN_FLIP]["cells"]}
    assert flip_contexts == {"CTX_B"}
    # On a context-independent preset the same builder is flawless.
    sparse = _run(Preset.SPARSE_SIGNAL)
    sparse_result = evaluate_run(sparse, baselines.context_blind(sparse))
    assert sparse_result.failure_flags == ()
    assert sparse_result.aggregate.pooled.signal_f1.value == 1.0


@pytest.mark.parametrize("preset", [Preset.SPARSE_SIGNAL, Preset.BACKGROUND_DOMINANT])
def test_near_oracle_meets_book8_calibration_gates(preset):
    run = _run(preset)
    result = evaluate_run(run, baselines.near_oracle(run))
    pooled = result.aggregate.pooled
    assert pooled.signal_f1.value >= THRESHOLDS.near_oracle_f1_min
    assert pooled.background_fpr.value <= THRESHOLDS.background_fpr_max
    assert result.failure_flags == ()


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_near_oracle_gates_hold_on_all_presets(preset):
    run = _run(preset)
    pooled = evaluate_run(run, baselines.near_oracle(run)).aggregate.pooled
    assert pooled.signal_f1.value >= THRESHOLDS.near_oracle_f1_min
    assert pooled.background_fpr.value <= THRESHOLDS.background_fpr_max


@pytest.mark.parametrize("seed", [1, 7, 12345])
def test_near_oracle_gates_robust_across_seeds(seed):
    run = _run(Preset.BACKGROUND_DOMINANT)
    pooled = evaluate_run(
        run, baselines.near_oracle(run, seed=seed)).aggregate.pooled
    assert pooled.signal_f1.value >= THRESHOLDS.near_oracle_f1_min
    assert pooled.background_fpr.value <= THRESHOLDS.background_fpr_max
