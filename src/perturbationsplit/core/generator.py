"""Deterministic synthetic generator for PerturbationSplit (T003).

Implements PROJECT_BOOK.md section 7.1 exactly:

    x[i,c,p,g] = mu[g] + B[g] . z[i,c,p] + h[c,g] + Delta[p,g]
                 + Gamma[c,p,g] + eps[i,c,p,g],
    z[i,c,p] ~ N(m_c + q[c,p], Sigma_c).

Oracle counterfactuals (BOOK 7.1): mu0[c,g] = mu[g] + B[g].m_c + h[c,g];
mu1[c,p,g] = mu0[c,g] + Delta[p,g] + Gamma[c,p,g]; the causal truth is
true_delta = Delta + Gamma (plus Omega for interaction combinations,
BOOK 7.2). The confounding offset q shifts the *observed* latent mean of
perturbed cells only; it never enters true_delta.

Preset numbers are frozen by ADR-9 (handoff/ADR_S0_DECISIONS.md). Use
``preset_config()`` to obtain an ADR-9 configuration; ``generate()``
respects the supplied ``GeneratorConfig`` verbatim for every numeric
field (the bare ``GeneratorConfig()`` defaults in core/types.py are the
T002 provisional placeholders, not the ADR-9 presets). The preset value
selects structural behaviour: sign-flip Gamma, interaction Omega, and
the OOD split label of combinations. Two presets fail closed when their
defining mechanism is switched off by the config (context_confounded
with confounding_strength == 0, interaction_ood with
interaction_sparsity == 0), so a preset name can never silently lie.

Design choices where the BOOK/ADR fix symbols but not distributions
(recorded here, not hidden):

* B entries ~ N(0, background_scale**2 / K), so background_scale is the
  per-gene standard deviation of B.z for unit-variance latents.
* mu[g] ~ N(0, 1); m_c ~ N(0, 1)^K; h[c,g] ~ N(0, context_effect_scale);
  Sigma_c = diag(v_c) with v_c[k] ~ Uniform(0.7, 1.3).
* Each single perturbation gets exactly round(signal_sparsity * G)
  support genes (at least 1). Supports are disjoint across singles
  (true for every ADR-9 preset), so additive combinations never
  cancel on overlapping genes. Configs where disjointness is
  impossible (S * support_size > G) fail closed with ValueError
  (T014/F6): overlapping supports could cancel in combinations and
  break the |true_delta| >= tau_pred calibration premise below.
* Delta magnitudes are effect_magnitude * Uniform(0.5, 1.5) with random
  signs, bounded away from zero. Together with disjoint supports and
  Omega supports drawn disjoint from the component union, every
  signal_mask gene satisfies |true_delta| >= 0.5 * min(effect,
  omega scale), which keeps the BOOK section 8 Exact-Oracle F1 = 1
  gate attainable at tau_pred = 0.25.
* Gamma is zero except in sign_flip, where Gamma[0] = 0 and
  Gamma[c >= 1] = -2 * Delta, so true_delta flips sign exactly across
  contexts (ADR-9). Combination Gamma is the sum of component Gammas,
  preserving the additive identity per context.
* Omega (interaction_ood only) is context-independent per BOOK 7.2's
  Omega_{a,b} notation: round(interaction_sparsity * G) genes per
  combination, magnitudes OMEGA_SCALE * Uniform(0.5, 1.5), random
  signs. learnable_interaction is False (ADR-13): no training cells
  carry interaction structure, so interaction combinations are
  INTERACTION_UNIDENTIFIABLE downstream.
* q[c,p] = confounding_strength * e_0 for perturbed p, 0 for CTRL:
  a shift on the first latent factor. q is available for any preset
  via confounding_strength; preset_config sets it only for
  context_confounded (ADR-9: q = 0.8).

Determinism: SeedSequence(config.seed).spawn(5) yields child streams
(background, delta, gamma, noise, latents); each stream feeds one
numpy Generator (PCG64). Same seed + config => byte-identical arrays
and manifest JSON.

Oracle arrays use exactly the ADR-17 keys. target_context /
target_condition are int64 index arrays into manifest.context_ids /
manifest.condition_catalog order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    DEFAULT_SEED,
    ConditionKind,
    ConditionSpec,
    GeneratorConfig,
    Manifest,
    Preset,
    SplitDefinition,
    SplitKind,
    TargetSpec,
    Thresholds,
)

# BOOK 7.1 symbols without BOOK numbers: fixed generator constants.
MU_SD = 1.0  # sd of gene baselines mu[g]
LATENT_MEAN_SD = 1.0  # sd of context latent means m_c[k]
LATENT_VAR_LOW = 0.7  # Sigma_c diagonal variances ~ Uniform(low, high)
LATENT_VAR_HIGH = 1.3
MAGNITUDE_LOW = 0.5  # effect magnitudes: scale * Uniform(low, high)
MAGNITUDE_HIGH = 1.5
OMEGA_SCALE = 1.0  # ADR-9: interaction Omega scale 1.0

# ADR-17 frozen oracle_truth.npz keys, in ADR order.
ORACLE_KEYS = (
    "control_mean",
    "target_mean",
    "true_delta",
    "signal_mask",
    "invariant_mask",
    "background_loadings",
    "context_effects",
    "interaction_delta",
    "omega_mask",
    "gene_ids",
    "context_ids",
    "target_context",
    "target_condition",
)

# ADR-9 preset parameter table. Common values first, then the
# preset-defining overrides. Field names are GeneratorConfig fields;
# ADR-9 names map as: cells_per_condition -> n_cells_per_context_condition,
# K -> n_background_factors, sparsity -> signal_sparsity,
# signal_scale -> effect_magnitude, noise_sd -> noise_scale,
# q -> confounding_strength, Omega sparsity -> interaction_sparsity.
ADR9_COMMON: dict[str, Any] = {
    "n_genes": 200,
    "n_contexts": 2,
    "n_single_perturbations": 4,
    "n_cells_per_context_condition": 60,
    "n_background_factors": 5,
    "signal_sparsity": 0.05,
    "effect_magnitude": 1.2,
    "noise_scale": 0.35,
    "context_effect_scale": 0.5,  # ADR-9 silent; T002 provisional kept
    "confounding_strength": 0.0,
    "interaction_sparsity": 0.0,
    "background_scale": 1.0,
}

ADR9_PRESET_OVERRIDES: dict[Preset, dict[str, Any]] = {
    Preset.SPARSE_SIGNAL: {"background_scale": 1.0},
    Preset.BACKGROUND_DOMINANT: {"background_scale": 3.0},
    Preset.CONTEXT_CONFOUNDED: {"background_scale": 1.5, "confounding_strength": 0.8},
    Preset.ADDITIVE_OOD: {"background_scale": 1.0},
    Preset.INTERACTION_OOD: {"background_scale": 1.0, "interaction_sparsity": 0.03},
    Preset.SIGN_FLIP: {"background_scale": 1.0},
}


def preset_config(
    preset: Preset, seed: int = DEFAULT_SEED, **overrides: Any
) -> GeneratorConfig:
    """Return the ADR-9 GeneratorConfig for ``preset``.

    Keyword overrides replace individual fields after the ADR-9 table
    is applied (e.g. a smaller n_genes for a fast test).
    """
    if not isinstance(preset, Preset):
        raise ValueError("preset must be a Preset")
    params = dict(ADR9_COMMON)
    params.update(ADR9_PRESET_OVERRIDES[preset])
    params.update(overrides)
    return GeneratorConfig(preset=preset, seed=seed, **params)


@dataclass(frozen=True, eq=False)
class GeneratedRun:
    """One generated run: train cells, targets, oracle truth, components.

    ``oracle`` holds exactly the ADR-17 keys. The component arrays are
    the generator's injected truth decomposition (BOOK FR-02); tests and
    the independent Oracle (T004) recompute expectations from them.
    """

    config: GeneratorConfig
    manifest: Manifest
    X_train: NDArray[np.float64]  # [n_cells, n_genes]
    cell_ids: tuple[str, ...]
    cell_context: NDArray[np.int64]  # index into manifest.context_ids
    cell_condition: NDArray[np.int64]  # index into manifest.condition_catalog
    targets: tuple[TargetSpec, ...]
    oracle: dict[str, NDArray[Any]]
    # Injected components (BOOK 7.1 symbols).
    gene_baseline: NDArray[np.float64]  # mu [G]
    background_loadings: NDArray[np.float64]  # B [G, K]
    latent_means: NDArray[np.float64]  # m_c [C, K]
    latent_covariances: NDArray[np.float64]  # Sigma_c [C, K, K]
    context_effects: NDArray[np.float64]  # h [C, G]
    delta_by_condition: NDArray[np.float64]  # main Delta [n_conditions, G]
    gamma_by_target: NDArray[np.float64]  # Gamma [n_targets, G]
    omega_by_target: NDArray[np.float64]  # Omega [n_targets, G]
    q_offsets: NDArray[np.float64]  # q [C, n_conditions, K]
    latents: NDArray[np.float64]  # z per train cell [n_cells, K]
    noise: NDArray[np.float64]  # eps per train cell [n_cells, G]
    condition_ids: tuple[str, ...]  # catalog order
    learnable_interaction: bool  # ADR-13; False for every T003 preset

    def manifest_json(self) -> str:
        """Deterministic manifest JSON (sorted keys, fixed separators)."""
        return json.dumps(self.manifest.to_dict(), sort_keys=True, separators=(",", ":"))


def _context_ids(n_contexts: int) -> tuple[str, ...]:
    ids = []
    for i in range(n_contexts):
        ids.append(f"CTX_{chr(ord('A') + i)}" if i < 26 else f"CTX_{i}")
    return tuple(ids)


def _single_ids(n_singles: int) -> tuple[str, ...]:
    ids = []
    for i in range(n_singles):
        ids.append(f"PERT_{chr(ord('A') + i)}" if i < 26 else f"PERT_{i}")
    return tuple(ids)


def _catalog(single_ids: tuple[str, ...]) -> tuple[ConditionSpec, ...]:
    catalog = [ConditionSpec(CONTROL_CONDITION_ID, ConditionKind.CONTROL, ())]
    catalog += [ConditionSpec(s, ConditionKind.SINGLE, (s,)) for s in single_ids]
    for a, b in combinations(single_ids, 2):
        catalog.append(ConditionSpec(f"{a}+{b}", ConditionKind.COMBINATION, (a, b)))
    return tuple(catalog)


def generate(config: GeneratorConfig, *, run_id: str | None = None) -> GeneratedRun:
    """Generate one deterministic run from ``config`` (BOOK 7.1/7.2).

    Fail-closed calibration invariant (T014/F6): the BOOK section 8
    Exact-Oracle gate (F1 = 1 at tau_pred) presumes every
    signal_mask gene satisfies |true_delta| >= tau_pred. Generation
    raises ValueError when disjoint single supports are impossible
    (n_singles * support_size > n_genes) or when the generated
    truth violates min|true_delta[signal_mask]| >= tau_pred -- so
    ``effect_magnitude=0`` (and any effect scale too small to clear
    tau_pred) raises instead of producing an uncalibratable run.
    """
    if not isinstance(config, GeneratorConfig):
        raise ValueError("config must be a GeneratorConfig")
    preset = config.preset
    if preset is Preset.SIGN_FLIP and config.n_contexts < 2:
        raise ValueError("sign_flip preset requires n_contexts >= 2 (BOOK 7.5.6)")
    if preset is Preset.CONTEXT_CONFOUNDED and config.confounding_strength <= 0:
        raise ValueError(
            "context_confounded preset requires confounding_strength > 0 "
            "(ADR-9 q = 0.8); use preset_config() or set it explicitly"
        )
    if preset is Preset.INTERACTION_OOD and config.interaction_sparsity <= 0:
        raise ValueError(
            "interaction_ood preset requires interaction_sparsity > 0 "
            "(ADR-9 Omega sparsity 0.03); use preset_config() or set it explicitly"
        )

    G = config.n_genes
    C = config.n_contexts
    S = config.n_single_perturbations
    K = config.n_background_factors
    ncell = config.n_cells_per_context_condition

    gene_ids = tuple(f"G{i + 1:04d}" for i in range(G))
    context_ids = _context_ids(C)
    single_ids = _single_ids(S)
    catalog = _catalog(single_ids)
    condition_ids = tuple(c.condition_id for c in catalog)
    cond_index = {cid: i for i, cid in enumerate(condition_ids)}
    n_cond = len(catalog)

    # --- Deterministic streams (BOOK 11.1: SeedSequence / PCG64) ---
    children = np.random.SeedSequence(config.seed).spawn(5)
    rng_background = np.random.default_rng(children[0])
    rng_delta = np.random.default_rng(children[1])
    rng_gamma = np.random.default_rng(children[2])
    rng_noise = np.random.default_rng(children[3])
    rng_latents = np.random.default_rng(children[4])

    # --- Background stream: mu, B, m_c, h, Sigma_c diagonals ---
    mu = rng_background.normal(0.0, MU_SD, size=G)
    b_sd = config.background_scale / np.sqrt(K)
    B = rng_background.normal(0.0, b_sd, size=(G, K))
    m = rng_background.normal(0.0, LATENT_MEAN_SD, size=(C, K))
    h = rng_background.normal(0.0, config.context_effect_scale, size=(C, G))
    latent_var = rng_background.uniform(LATENT_VAR_LOW, LATENT_VAR_HIGH, size=(C, K))
    Sigma = np.zeros((C, K, K))
    for c in range(C):
        Sigma[c] = np.diag(latent_var[c])

    # --- Delta stream: disjoint sparse supports + bounded magnitudes ---
    support_size = max(1, int(round(config.signal_sparsity * G)))
    if S * support_size > G:
        raise ValueError(
            f"disjoint perturbation supports are impossible: "
            f"n_single_perturbations ({S}) * support_size ({support_size}) "
            f"> n_genes ({G}); overlapping supports could cancel in "
            f"combinations and break the |true_delta| >= tau_pred "
            f"calibration invariant (BOOK section 8). Reduce "
            f"signal_sparsity or n_single_perturbations, or increase n_genes."
        )
    delta_singles = np.zeros((S, G))
    permutation = rng_delta.permutation(G)
    supports = [permutation[s * support_size:(s + 1) * support_size] for s in range(S)]
    for s in range(S):
        signs = rng_delta.choice(np.array([-1.0, 1.0]), size=support_size)
        magnitudes = config.effect_magnitude * rng_delta.uniform(
            MAGNITUDE_LOW, MAGNITUDE_HIGH, size=support_size
        )
        delta_singles[s, supports[s]] = signs * magnitudes

    delta_by_condition = np.zeros((n_cond, G))
    for s, sid in enumerate(single_ids):
        delta_by_condition[cond_index[sid]] = delta_singles[s]
    combo_pairs: list[tuple[int, int, int]] = []  # (cond_idx, single_a, single_b)
    for spec in catalog:
        if spec.kind is ConditionKind.COMBINATION:
            a = single_ids.index(spec.components[0])
            b = single_ids.index(spec.components[1])
            delta_by_condition[cond_index[spec.condition_id]] = (
                delta_singles[a] + delta_singles[b]
            )
            combo_pairs.append((cond_index[spec.condition_id], a, b))

    # --- Gamma stream: sign-flip Gamma and interaction Omega ---
    gamma_single = np.zeros((C, S, G))  # Gamma[c, s, g]
    if preset is Preset.SIGN_FLIP:
        gamma_single[1:] = -2.0 * delta_singles[None, :, :]

    omega_by_condition = np.zeros((n_cond, G))
    omega_mask_by_condition = np.zeros((n_cond, G), dtype=bool)
    if preset is Preset.INTERACTION_OOD:
        omega_size = max(1, int(round(config.interaction_sparsity * G)))
        for cond_idx, a, b in combo_pairs:
            union = (delta_singles[a] != 0) | (delta_singles[b] != 0)
            complement = np.flatnonzero(~union)
            size = min(omega_size, complement.size)
            chosen = rng_gamma.choice(complement, size=size, replace=False)
            signs = rng_gamma.choice(np.array([-1.0, 1.0]), size=size)
            magnitudes = OMEGA_SCALE * rng_gamma.uniform(
                MAGNITUDE_LOW, MAGNITUDE_HIGH, size=size
            )
            omega_by_condition[cond_idx, chosen] = signs * magnitudes
            omega_mask_by_condition[cond_idx, chosen] = True

    # --- Targets: CTRL + singles (EVAL) and combinations (OOD) per context ---
    targets: list[TargetSpec] = []
    for ctx in context_ids:
        for spec in catalog:
            if spec.kind is ConditionKind.COMBINATION:
                split = (
                    SplitKind.OOD_INTERACTION
                    if preset is Preset.INTERACTION_OOD
                    else SplitKind.OOD_ADDITIVE
                )
            else:
                split = SplitKind.EVAL
            targets.append(TargetSpec(ctx, spec.condition_id, split))
    n_targets = len(targets)
    target_context = np.array(
        [context_ids.index(t.context_id) for t in targets], dtype=np.int64
    )
    target_condition = np.array(
        [cond_index[t.condition_id] for t in targets], dtype=np.int64
    )

    # --- Per-target truth decomposition: true_delta = Delta + Gamma + Omega ---
    gamma_by_target = np.zeros((n_targets, G))
    omega_by_target = np.zeros((n_targets, G))
    omega_mask = np.zeros((n_targets, G), dtype=bool)
    for t, target in enumerate(targets):
        c = int(target_context[t])
        spec = catalog[int(target_condition[t])]
        if spec.kind is ConditionKind.SINGLE:
            gamma_by_target[t] = gamma_single[c, single_ids.index(spec.condition_id)]
        elif spec.kind is ConditionKind.COMBINATION:
            a = single_ids.index(spec.components[0])
            b = single_ids.index(spec.components[1])
            gamma_by_target[t] = gamma_single[c, a] + gamma_single[c, b]
            omega_by_target[t] = omega_by_condition[int(target_condition[t])]
            omega_mask[t] = omega_mask_by_condition[int(target_condition[t])]
    main_by_target = delta_by_condition[target_condition]
    true_delta = main_by_target + gamma_by_target + omega_by_target
    interaction_delta = gamma_by_target + omega_by_target
    signal_mask = (main_by_target != 0) | (gamma_by_target != 0) | omega_mask
    invariant_mask = ~signal_mask

    # T014/F6 calibration invariant: every signal gene must clear
    # tau_pred, or the BOOK section 8 Exact-Oracle F1 = 1 premise is
    # unattainable on this config. effect_magnitude=0 lands here
    # (empty signal mask).
    if not np.any(signal_mask):
        raise ValueError(
            "generated run has an empty signal_mask: no perturbation "
            "effect clears zero (effect_magnitude=0?), so the BOOK "
            "section 8 Exact-Oracle calibration premise cannot hold"
        )
    min_signal = float(np.min(np.abs(true_delta[signal_mask])))
    if min_signal < config.tau_pred:
        raise ValueError(
            f"generated truth violates the calibration invariant: "
            f"min|true_delta[signal_mask]| = {min_signal:.6g} < "
            f"tau_pred = {config.tau_pred:.6g}; the Exact Oracle "
            f"could not reach F1 = 1 (BOOK section 8). Increase "
            f"effect_magnitude or lower tau_pred."
        )

    control_mean = mu[None, :] + m @ B.T + h  # mu0[c,g], BOOK 7.1
    target_mean = control_mean[target_context] + true_delta

    # --- q offsets: perturbed conditions only; never enter true_delta ---
    q_offsets = np.zeros((C, n_cond, K))
    if config.confounding_strength > 0:
        for spec in catalog:
            if spec.kind is not ConditionKind.CONTROL:
                q_offsets[:, cond_index[spec.condition_id], 0] = (
                    config.confounding_strength
                )

    # --- Train cells: CTRL + singles per context (combinations are targets only) ---
    train_condition_ids = (CONTROL_CONDITION_ID,) + single_ids
    n_cells = C * len(train_condition_ids) * ncell
    cell_context = np.empty(n_cells, dtype=np.int64)
    cell_condition = np.empty(n_cells, dtype=np.int64)
    latents = np.empty((n_cells, K))
    row = 0
    for c in range(C):
        for cid in train_condition_ids:
            p = cond_index[cid]
            z_mean = m[c] + q_offsets[c, p]
            block = rng_latents.normal(0.0, 1.0, size=(ncell, K))
            latents[row:row + ncell] = z_mean[None, :] + block * np.sqrt(latent_var[c])[None, :]
            cell_context[row:row + ncell] = c
            cell_condition[row:row + ncell] = p
            row += ncell
    noise = rng_noise.normal(0.0, config.noise_scale, size=(n_cells, G))

    # Cell-level causal delta: Delta[p] + Gamma[c,p] (train p are CTRL/singles).
    cell_delta = delta_by_condition[cell_condition].copy()
    for c in range(C):
        for s, sid in enumerate(single_ids):
            mask = (cell_context == c) & (cell_condition == cond_index[sid])
            cell_delta[mask] += gamma_single[c, s]
    X_train = (
        mu[None, :]
        + latents @ B.T
        + h[cell_context]
        + cell_delta
        + noise
    )

    for name, arr in (
        ("X_train", X_train), ("true_delta", true_delta), ("target_mean", target_mean),
        ("control_mean", control_mean), ("latents", latents), ("noise", noise),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"generated {name} contains non-finite values")

    cell_ids = tuple(f"C{i + 1:05d}" for i in range(n_cells))

    oracle: dict[str, NDArray[Any]] = {
        "control_mean": control_mean,
        "target_mean": target_mean,
        "true_delta": true_delta,
        "signal_mask": signal_mask,
        "invariant_mask": invariant_mask,
        "background_loadings": B,
        "context_effects": h,
        "interaction_delta": interaction_delta,
        "omega_mask": omega_mask,
        "gene_ids": np.array(gene_ids),
        "context_ids": np.array(context_ids),
        "target_context": target_context,
        "target_condition": target_condition,
    }

    split_definition = SplitDefinition(
        targets=tuple(targets),
        train_condition_ids=train_condition_ids,
        eval_condition_ids=condition_ids,
    )
    manifest = Manifest(
        run_id=run_id or f"p058-{preset.value}-seed{config.seed}",
        generator_config=config,
        gene_ids=gene_ids,
        context_ids=context_ids,
        condition_catalog=catalog,
        split_definition=split_definition,
        seed=config.seed,
        expression_scale=config.expression_scale,
        thresholds=Thresholds(tau_pred=config.tau_pred),
        learnable_interaction=False,  # ADR-13: no current preset is learnable
    )

    return GeneratedRun(
        config=config,
        manifest=manifest,
        X_train=X_train,
        cell_ids=cell_ids,
        cell_context=cell_context,
        cell_condition=cell_condition,
        targets=tuple(targets),
        oracle=oracle,
        gene_baseline=mu,
        background_loadings=B,
        latent_means=m,
        latent_covariances=Sigma,
        context_effects=h,
        delta_by_condition=delta_by_condition,
        gamma_by_target=gamma_by_target,
        omega_by_target=omega_by_target,
        q_offsets=q_offsets,
        latents=latents,
        noise=noise,
        condition_ids=condition_ids,
        learnable_interaction=False,
    )
