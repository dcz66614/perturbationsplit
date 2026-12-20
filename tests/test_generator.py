"""T003 generator tests: determinism, BOOK 7.1/7.2 truth decomposition,
ADR-9 presets, ADR-17 oracle keys, and manifest schema validity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema
import numpy as np
import pytest

from perturbationsplit.core.generator import (
    ORACLE_KEYS,
    GeneratedRun,
    generate,
    preset_config,
)
from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    ConditionKind,
    GeneratorConfig,
    Manifest,
    Preset,
    SplitKind,
)

SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "schemas"
    / "perturbation_split_v1.schema.json"
)
ALL_PRESETS = tuple(Preset)


def _run(preset: Preset, seed: int = 20261129) -> GeneratedRun:
    return generate(preset_config(preset, seed=seed))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _target_index(run: GeneratedRun, context_id: str, condition_id: str) -> int:
    for i, t in enumerate(run.targets):
        if t.context_id == context_id and t.condition_id == condition_id:
            return i
    raise AssertionError(f"target {context_id}/{condition_id} missing")


def _single_ids(run: GeneratedRun) -> list[str]:
    return [
        c.condition_id
        for c in run.manifest.condition_catalog
        if c.kind is ConditionKind.SINGLE
    ]


def _combo_ids(run: GeneratedRun) -> list[str]:
    return [
        c.condition_id
        for c in run.manifest.condition_catalog
        if c.kind is ConditionKind.COMBINATION
    ]


# --- Determinism (BOOK FR-01, section 8: 100% reproducible) ---


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_determinism_same_seed_byte_identical(preset: Preset) -> None:
    first = _run(preset)
    second = _run(preset)
    assert _sha256(first.X_train.tobytes()) == _sha256(second.X_train.tobytes())
    assert _sha256(first.manifest_json().encode()) == _sha256(
        second.manifest_json().encode()
    )
    for key in ORACLE_KEYS:
        assert first.oracle[key].tobytes() == second.oracle[key].tobytes(), key


def test_seed_sensitivity() -> None:
    base = _run(Preset.SPARSE_SIGNAL, seed=20261129)
    other = _run(Preset.SPARSE_SIGNAL, seed=20261130)
    assert _sha256(base.X_train.tobytes()) != _sha256(other.X_train.tobytes())
    assert not np.array_equal(base.oracle["true_delta"], other.oracle["true_delta"])


# --- Shapes, finiteness, target coverage ---


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_shapes_and_finiteness(preset: Preset) -> None:
    run = _run(preset)
    cfg = run.config
    n_train_conditions = 1 + cfg.n_single_perturbations
    n_cells = cfg.n_contexts * n_train_conditions * cfg.n_cells_per_context_condition
    n_conditions = 1 + 4 + 6  # CTRL + 4 singles + 6 pairs (ADR-9)
    n_targets = cfg.n_contexts * n_conditions
    G, C, K = cfg.n_genes, cfg.n_contexts, cfg.n_background_factors

    assert run.X_train.shape == (n_cells, G)
    assert run.cell_context.shape == (n_cells,)
    assert run.cell_condition.shape == (n_cells,)
    assert len(run.cell_ids) == n_cells
    assert run.latents.shape == (n_cells, K)
    assert run.noise.shape == (n_cells, G)
    assert run.gene_baseline.shape == (G,)
    assert run.background_loadings.shape == (G, K)
    assert run.latent_means.shape == (C, K)
    assert run.latent_covariances.shape == (C, K, K)
    assert run.context_effects.shape == (C, G)
    assert run.delta_by_condition.shape == (n_conditions, G)
    assert run.q_offsets.shape == (C, n_conditions, K)
    assert len(run.targets) == n_targets

    oracle = run.oracle
    assert set(oracle) == set(ORACLE_KEYS)
    assert oracle["control_mean"].shape == (C, G)
    for key in ("target_mean", "true_delta", "signal_mask", "invariant_mask",
                "interaction_delta", "omega_mask"):
        assert oracle[key].shape == (n_targets, G), key
    assert oracle["background_loadings"].shape == (G, K)
    assert oracle["context_effects"].shape == (C, G)
    assert oracle["gene_ids"].shape == (G,)
    assert oracle["context_ids"].shape == (C,)
    assert oracle["target_context"].shape == (n_targets,)
    assert oracle["target_condition"].shape == (n_targets,)

    for name, arr in [("X_train", run.X_train), *oracle.items()]:
        if np.issubdtype(arr.dtype, np.number):
            assert np.all(np.isfinite(arr)), name

    # Each (context, train condition) block has exactly cells_per_condition cells.
    for c in range(C):
        for cid in (CONTROL_CONDITION_ID, *_single_ids(run)):
            p = run.condition_ids.index(cid)
            count = int(np.sum((run.cell_context == c) & (run.cell_condition == p)))
            assert count == cfg.n_cells_per_context_condition


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_target_coverage_and_train_isolation(preset: Preset) -> None:
    run = _run(preset)
    expected = {
        (ctx, cid)
        for ctx in run.manifest.context_ids
        for cid in run.condition_ids
    }
    actual = {(t.context_id, t.condition_id) for t in run.targets}
    assert actual == expected

    combos = set(_combo_ids(run))
    assert len(combos) == 6  # all pairs of 4 singles
    for t in run.targets:
        if t.condition_id in combos:
            expected_split = (
                SplitKind.OOD_INTERACTION
                if preset is Preset.INTERACTION_OOD
                else SplitKind.OOD_ADDITIVE
            )
            assert t.split is expected_split
        else:
            assert t.split is SplitKind.EVAL

    # Combinations are targets only: no train cells (T003 brief).
    train_conditions = {run.condition_ids[i] for i in np.unique(run.cell_condition)}
    assert train_conditions == {CONTROL_CONDITION_ID, *_single_ids(run)}
    assert run.manifest.split_definition.train_condition_ids == (
        CONTROL_CONDITION_ID,
        *_single_ids(run),
    )


# --- BOOK 7.1 truth decomposition, recomputed from returned components ---


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_oracle_recomputed_from_components(preset: Preset) -> None:
    run = _run(preset)
    oracle = run.oracle
    mu, B, m, h = (
        run.gene_baseline,
        run.background_loadings,
        run.latent_means,
        run.context_effects,
    )
    # mu0[c,g] = mu[g] + B[g].m_c + h[c,g]
    expected_control = mu[None, :] + m @ B.T + h
    assert np.array_equal(oracle["control_mean"], expected_control)
    # true_delta = Delta + Gamma + Omega; target_mean = mu0 + true_delta
    main = run.delta_by_condition[oracle["target_condition"]]
    expected_delta = main + run.gamma_by_target + run.omega_by_target
    assert np.array_equal(oracle["true_delta"], expected_delta)
    assert np.array_equal(
        oracle["interaction_delta"], run.gamma_by_target + run.omega_by_target
    )
    assert np.array_equal(
        oracle["target_mean"],
        oracle["control_mean"][oracle["target_context"]] + expected_delta,
    )
    # signal_mask is the injected Delta+Gamma(+Omega) support; invariant is its complement.
    expected_mask = (main != 0) | (run.gamma_by_target != 0) | (run.omega_by_target != 0)
    assert np.array_equal(oracle["signal_mask"], expected_mask)
    assert np.array_equal(oracle["invariant_mask"], ~expected_mask)
    assert np.array_equal(oracle["omega_mask"], run.omega_by_target != 0)
    # No cancellation: injected support equals the nonzero support of true_delta,
    # and every support gene clears tau_pred (BOOK 8 exact-oracle F1 gate).
    assert np.array_equal(oracle["signal_mask"], oracle["true_delta"] != 0)
    support_values = np.abs(oracle["true_delta"][oracle["signal_mask"]])
    assert support_values.size > 0
    assert float(support_values.min()) >= run.config.tau_pred
    # CTRL targets: zero delta, empty support, target_mean == control_mean.
    for t, target in enumerate(run.targets):
        if target.condition_id == CONTROL_CONDITION_ID:
            assert np.all(oracle["true_delta"][t] == 0)
            assert not oracle["signal_mask"][t].any()
            c = int(oracle["target_context"][t])
            assert np.array_equal(oracle["target_mean"][t], oracle["control_mean"][c])


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_train_cells_recomputed_from_components(preset: Preset) -> None:
    """x = mu + B.z + h[c] + Delta[p] + Gamma[c,p] + eps (BOOK 7.1)."""
    run = _run(preset)
    gamma_by_cell = np.zeros_like(run.X_train)
    for c, ctx in enumerate(run.manifest.context_ids):
        for cid in _single_ids(run):
            t = _target_index(run, ctx, cid)
            mask = (run.cell_context == c) & (
                run.cell_condition == run.condition_ids.index(cid)
            )
            gamma_by_cell[mask] = run.gamma_by_target[t]
    recomputed = (
        run.gene_baseline[None, :]
        + run.latents @ run.background_loadings.T
        + run.context_effects[run.cell_context]
        + run.delta_by_condition[run.cell_condition]
        + gamma_by_cell
        + run.noise
    )
    assert np.allclose(run.X_train, recomputed, rtol=0, atol=1e-12)


# --- q confounding: shifts observed cells, never enters true_delta ---


def test_context_confounded_q_excluded_from_true_delta() -> None:
    run = _run(Preset.CONTEXT_CONFOUNDED)
    assert run.config.confounding_strength == 0.8
    # q is zero for CTRL and 0.8 on the first factor for perturbed conditions.
    ctrl_idx = run.condition_ids.index(CONTROL_CONDITION_ID)
    assert np.all(run.q_offsets[:, ctrl_idx] == 0)
    for cid in _single_ids(run):
        p = run.condition_ids.index(cid)
        assert np.all(run.q_offsets[:, p, 0] == 0.8)
        assert np.all(run.q_offsets[:, p, 1:] == 0)
    # true_delta is exactly Delta + Gamma (Gamma = 0 here): q absent.
    main = run.delta_by_condition[run.oracle["target_condition"]]
    assert np.array_equal(run.oracle["true_delta"], main)
    # Observed train shift (perturbed mean - CTRL mean) differs from true_delta
    # by approximately B.q: correlated with B.q and far from zero.
    B = run.background_loadings
    for c, ctx in enumerate(run.manifest.context_ids):
        ctrl_mask = (run.cell_context == c) & (run.cell_condition == ctrl_idx)
        ctrl_mean = run.X_train[ctrl_mask].mean(axis=0)
        for cid in _single_ids(run):
            p = run.condition_ids.index(cid)
            pert_mask = (run.cell_context == c) & (run.cell_condition == p)
            observed_shift = run.X_train[pert_mask].mean(axis=0) - ctrl_mean
            t = _target_index(run, ctx, cid)
            residual = observed_shift - run.oracle["true_delta"][t]
            bq = B @ run.q_offsets[c, p]
            assert np.mean(np.abs(residual)) > 0.2
            corr = float(np.corrcoef(residual, bq)[0, 1])
            assert corr > 0.7


def test_q_zero_outside_confounded_preset() -> None:
    for preset in ALL_PRESETS:
        if preset is Preset.CONTEXT_CONFOUNDED:
            continue
        run = _run(preset)
        assert np.all(run.q_offsets == 0), preset


# --- Combination truth: additive identity and Omega (BOOK 7.2) ---


@pytest.mark.parametrize("preset", [Preset.ADDITIVE_OOD, Preset.SPARSE_SIGNAL,
                                    Preset.SIGN_FLIP, Preset.BACKGROUND_DOMINANT,
                                    Preset.CONTEXT_CONFOUNDED])
def test_additive_combination_identity_exact(preset: Preset) -> None:
    run = _run(preset)
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    for ctx in run.manifest.context_ids:
        for cid in _combo_ids(run):
            a, b = catalog[cid].components
            combo = run.oracle["true_delta"][_target_index(run, ctx, cid)]
            expected = (
                run.oracle["true_delta"][_target_index(run, ctx, a)]
                + run.oracle["true_delta"][_target_index(run, ctx, b)]
            )
            assert np.array_equal(combo, expected), (preset, ctx, cid)
            assert np.all(run.omega_by_target[_target_index(run, ctx, cid)] == 0)


def test_interaction_omega_only_on_omega_mask() -> None:
    run = _run(Preset.INTERACTION_OOD)
    assert run.learnable_interaction is False  # ADR-13
    catalog = {c.condition_id: c for c in run.manifest.condition_catalog}
    expected_omega_size = round(run.config.interaction_sparsity * run.config.n_genes)
    for ctx in run.manifest.context_ids:
        for cid in _combo_ids(run):
            t = _target_index(run, ctx, cid)
            omega = run.omega_by_target[t]
            mask = run.oracle["omega_mask"][t]
            assert int(mask.sum()) == expected_omega_size
            assert np.all(omega[~mask] == 0)
            assert np.all(omega[mask] != 0)
            # Omega support is disjoint from the component union.
            a, b = catalog[cid].components
            union = (
                run.oracle["signal_mask"][_target_index(run, ctx, a)]
                | run.oracle["signal_mask"][_target_index(run, ctx, b)]
            )
            assert not np.any(mask & union)
            # Combo truth = sum of singles + Omega, exactly.
            expected = (
                run.oracle["true_delta"][_target_index(run, ctx, a)]
                + run.oracle["true_delta"][_target_index(run, ctx, b)]
                + omega
            )
            assert np.array_equal(run.oracle["true_delta"][t], expected)
    # Singles and CTRL carry no Omega.
    for t, target in enumerate(run.targets):
        if target.condition_id not in _combo_ids(run):
            assert np.all(run.omega_by_target[t] == 0)
            assert not run.oracle["omega_mask"][t].any()


# --- sign_flip: Gamma flips Delta in CTX_B (ADR-9) ---


def test_sign_flip_opposite_signs_across_contexts() -> None:
    run = _run(Preset.SIGN_FLIP)
    ctx_a, ctx_b = run.manifest.context_ids
    for cid in _single_ids(run):
        ta = _target_index(run, ctx_a, cid)
        tb = _target_index(run, ctx_b, cid)
        delta_a = run.oracle["true_delta"][ta]
        delta_b = run.oracle["true_delta"][tb]
        support = run.oracle["signal_mask"][ta]
        assert np.array_equal(support, run.oracle["signal_mask"][tb])
        assert np.array_equal(delta_b, -delta_a)
        assert np.all(np.sign(delta_a[support]) == -np.sign(delta_b[support]))
        # Gamma[CTX_A] = 0 and Gamma[CTX_B] = -2 * Delta.
        main = run.delta_by_condition[run.condition_ids.index(cid)]
        assert np.all(run.gamma_by_target[ta] == 0)
        assert np.array_equal(run.gamma_by_target[tb], -2.0 * main)


# --- background_dominant: background energy exceeds signal energy ---


def _background_energy(run: GeneratedRun) -> float:
    B, m, h = run.background_loadings, run.latent_means, run.context_effects
    mean_part = float(np.mean((m @ B.T + h) ** 2))
    # E[(B.z)^2] latent-variance contribution, averaged over contexts/genes.
    var_part = float(
        np.mean([np.sum(B**2 * np.diag(run.latent_covariances[c])[None, :], axis=1)
                 for c in range(m.shape[0])])
    )
    return mean_part + var_part


def _signal_energy(run: GeneratedRun) -> float:
    non_ctrl = [
        t for t, target in enumerate(run.targets)
        if target.condition_id != CONTROL_CONDITION_ID
    ]
    return float(np.mean(run.oracle["true_delta"][non_ctrl] ** 2))


def test_background_dominant_energy_and_baseline_witness() -> None:
    dominant = _run(Preset.BACKGROUND_DOMINANT)
    sparse = _run(Preset.SPARSE_SIGNAL)
    assert _background_energy(dominant) > _signal_energy(dominant)
    assert _background_energy(dominant) > _background_energy(sparse)
    # BOOK 8 baseline-only witness: predicting the control mean still gives
    # raw-expression R2 >= 0.90 on oracle target means.
    target_mean = dominant.oracle["target_mean"]
    prediction = dominant.oracle["control_mean"][dominant.oracle["target_context"]]
    ss_res = float(np.sum((target_mean - prediction) ** 2))
    ss_tot = float(np.sum((target_mean - target_mean.mean()) ** 2))
    assert 1.0 - ss_res / ss_tot >= 0.90


# --- ADR-9 preset table and manifest schema ---


def test_preset_config_matches_adr9() -> None:
    expected_bg = {
        Preset.SPARSE_SIGNAL: 1.0,
        Preset.BACKGROUND_DOMINANT: 3.0,
        Preset.CONTEXT_CONFOUNDED: 1.5,
        Preset.ADDITIVE_OOD: 1.0,
        Preset.INTERACTION_OOD: 1.0,
        Preset.SIGN_FLIP: 1.0,
    }
    for preset in ALL_PRESETS:
        cfg = preset_config(preset)
        assert cfg.n_genes == 200
        assert cfg.n_contexts == 2
        assert cfg.n_single_perturbations == 4
        assert cfg.n_cells_per_context_condition == 60
        assert cfg.n_background_factors == 5
        assert cfg.signal_sparsity == 0.05
        assert cfg.effect_magnitude == 1.2
        assert cfg.noise_scale == 0.35
        assert cfg.background_scale == expected_bg[preset]
    assert preset_config(Preset.CONTEXT_CONFOUNDED).confounding_strength == 0.8
    assert preset_config(Preset.INTERACTION_OOD).interaction_sparsity == 0.03


@pytest.mark.parametrize("preset", ALL_PRESETS)
def test_manifest_validates_against_schema(preset: Preset) -> None:
    run = _run(preset)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.validate(run.manifest.to_dict(), schema)
    roundtripped = Manifest.from_dict(run.manifest.to_dict())
    assert roundtripped == run.manifest
    assert run.manifest.seed == run.config.seed
    assert run.manifest.thresholds.tau_pred == run.config.tau_pred
    assert run.manifest.gene_ids[0] == "G0001"
    assert run.manifest.context_ids == ("CTX_A", "CTX_B")


# --- Fail-closed preset misuse and custom configs ---


def test_preset_mechanism_fail_closed() -> None:
    with pytest.raises(ValueError, match="sign_flip"):
        generate(preset_config(Preset.SIGN_FLIP, n_contexts=1))
    with pytest.raises(ValueError, match="confounding_strength"):
        generate(GeneratorConfig(preset=Preset.CONTEXT_CONFOUNDED))
    with pytest.raises(ValueError, match="interaction_sparsity"):
        generate(preset_config(Preset.INTERACTION_OOD, interaction_sparsity=0.0))


def test_custom_small_config_respected() -> None:
    cfg = preset_config(
        Preset.SPARSE_SIGNAL,
        n_genes=40,
        n_single_perturbations=3,
        n_cells_per_context_condition=5,
        n_background_factors=2,
    )
    run = generate(cfg)
    assert run.X_train.shape == (2 * 4 * 5, 40)
    assert len(_combo_ids(run)) == 3
    assert run.manifest.generator_config == cfg
    assert np.all(np.isfinite(run.X_train))


# --- T014/F6 generator calibration invariant (fail closed) ----------------------------


def test_generator_rejects_impossible_disjoint_supports():
    with pytest.raises(ValueError, match="disjoint"):
        generate(preset_config(Preset.SPARSE_SIGNAL, n_genes=1))
    with pytest.raises(ValueError, match="disjoint"):
        generate(preset_config(Preset.SPARSE_SIGNAL, signal_sparsity=1.0))


def test_generator_rejects_zero_effect_magnitude():
    with pytest.raises(ValueError, match="signal_mask|calibration"):
        generate(preset_config(Preset.SPARSE_SIGNAL, effect_magnitude=0.0))


def test_generator_rejects_sub_tau_effects():
    with pytest.raises(ValueError, match="calibration invariant"):
        generate(preset_config(Preset.SPARSE_SIGNAL, effect_magnitude=0.1))


def test_all_presets_satisfy_calibration_invariant():
    for preset in Preset:
        run = generate(preset_config(preset))
        mask = run.oracle["signal_mask"]
        assert mask.any()
        assert float(np.min(np.abs(run.oracle["true_delta"][mask]))) >= 0.25
