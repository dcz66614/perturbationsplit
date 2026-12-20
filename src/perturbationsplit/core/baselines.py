"""Adversarial baseline prediction builders (P058-T006).

Each builder takes a generated run (``GeneratedRun`` or a mapping
with ``oracle``/``targets``) and returns predicted means as a float64
array ``[n_targets, n_genes]`` aligned to ``run.targets``, ready for
``core.audit.evaluate_run``. The builders are the BOOK section 8
calibration witnesses:

* ``baseline_only`` — the control mean everywhere: raw-expression R2
  stays high on ``background_dominant`` while signal F1 collapses
  (BACKGROUND_DOMINATED / PERTURBATION_SIGNAL_MISSED witness).
* ``exact_oracle`` — the oracle target means (F1 = 1, FPR = 0).
* ``additive_composer`` — the BOOK 8 built-in additive baseline: it
  composes held-out combinations from single-condition information
  only (single deltas computed from the singles' target means, never
  from combination truth), so it must reach OOD r >= 0.90 on
  ``additive_ood`` and must miss Omega on ``interaction_ood``.
* ``background_leaky`` — exact oracle plus a controlled injected
  delta on invariant genes, sized so pooled background FPR > 0.05
  (BACKGROUND_LEAKAGE witness).
* ``sign_flipped`` — control minus the true delta: support recovered,
  every direction wrong (SIGN_FLIP witness).
* ``near_oracle`` — target means plus small deterministic Gaussian
  noise, the preset low-error calibration prediction of BOOK 8
  (pooled F1 >= 0.95, FPR <= 0.05).
* ``context_blind`` — one context-independent perturbation effect
  applied to every context (BOOK 7.5.6 witness): perfect on presets
  whose effects are context-independent, sign-flipped on the
  non-reference contexts of ``sign_flip``.

All builders fail closed with ``ValueError`` on structurally invalid
runs (missing oracle arrays, shape mismatches, non-finite values,
missing component target rows). Randomised builders derive their
streams from ``numpy.random.SeedSequence(seed)`` (BOOK 11.1), so a
fixed seed reproduces byte-identical predictions.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.types import CONTROL_CONDITION_ID, DEFAULT_SEED

__all__ = [
    "LEAK_MAGNITUDE",
    "additive_composer",
    "background_leaky",
    "baseline_only",
    "context_blind",
    "exact_oracle",
    "near_oracle",
    "sign_flipped",
]

# Injected leak magnitude at leak_scale=1.0: |leak| = 0.5 on invariant
# genes, twice tau_pred (0.25), so every leaked invariant gene counts
# as predicted support (BOOK 7.4).
LEAK_MAGNITUDE = 0.5

_SEED_MAX_EXCLUSIVE = 2**128


@dataclass(frozen=True)
class _RunArrays:
    keys: tuple[tuple[str, str], ...]
    index: dict[tuple[str, str], int]
    target_mean: NDArray[np.float64]
    true_delta: NDArray[np.float64]
    control_per_target: NDArray[np.float64]
    signal_mask: NDArray[np.bool_] | None
    invariant_mask: NDArray[np.bool_] | None
    components: dict[str, tuple[str, ...]]
    context_ids: tuple[str, ...]


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an int")
    seed = int(seed)
    if not 0 <= seed < _SEED_MAX_EXCLUSIVE:
        raise ValueError("seed must satisfy 0 <= seed < 2**128")
    return seed


def _validate_nonnegative(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    out = float(value)
    if not np.isfinite(out) or out < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return out


def _float_array(values: Any, name: str) -> NDArray[np.float64]:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _mask_array(values: Any, name: str) -> NDArray[np.bool_]:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {arr.shape}")
    if arr.dtype.kind == "b":
        return arr.astype(bool, copy=False)
    if arr.dtype.kind in "iu" and np.all((arr == 0) | (arr == 1)):
        return arr.astype(bool)
    raise ValueError(f"{name} must be a boolean (or 0/1) mask")


def _target_key(target: Any) -> tuple[str, str]:
    if isinstance(target, Mapping):
        return str(target["context_id"]), str(target["condition_id"])
    if hasattr(target, "context_id") and hasattr(target, "condition_id"):
        return str(target.context_id), str(target.condition_id)
    try:
        return str(target[0]), str(target[1])
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(f"cannot read target row: {target!r}") from exc


def _extract(run: Any) -> _RunArrays:
    if run is None:
        raise ValueError("run must not be None")
    if isinstance(run, Mapping):
        if "true_delta" in run and "oracle" not in run:
            raise ValueError(
                "baseline builders need run targets; a bare oracle dict "
                "does not carry target alignment")
        oracle = run.get("oracle")
        targets = run.get("targets")
        manifest = run.get("manifest")
        catalog_raw = run.get("condition_catalog")
    else:
        oracle = getattr(run, "oracle", None)
        targets = getattr(run, "targets", None)
        manifest = getattr(run, "manifest", None)
        catalog_raw = getattr(run, "condition_catalog", None)
    if not isinstance(oracle, Mapping):
        raise ValueError("run.oracle must be a mapping of oracle arrays")
    if targets is None:
        raise ValueError("run.targets is required for baseline alignment")
    targets = list(targets)
    if not targets:
        raise ValueError("run.targets must be non-empty")
    if catalog_raw is None and manifest is not None:
        catalog_raw = getattr(manifest, "condition_catalog", None)

    for required in ("target_mean", "true_delta"):
        if required not in oracle:
            raise ValueError(f"oracle is missing required array {required!r}")
    target_mean = _float_array(oracle["target_mean"], "oracle['target_mean']")
    true_delta = _float_array(oracle["true_delta"], "oracle['true_delta']")
    if target_mean.shape != true_delta.shape:
        raise ValueError(
            f"shape mismatch: target_mean {target_mean.shape} vs "
            f"true_delta {true_delta.shape}")
    if target_mean.shape[0] != len(targets):
        raise ValueError(
            f"oracle arrays have {target_mean.shape[0]} rows for "
            f"{len(targets)} targets")

    keys = tuple(_target_key(t) for t in targets)
    if len(set(keys)) != len(keys):
        raise ValueError("targets contain duplicate (context, condition) rows")
    index = {key: i for i, key in enumerate(keys)}
    context_ids = tuple(dict.fromkeys(key[0] for key in keys))
    if manifest is not None and getattr(manifest, "context_ids", None):
        context_ids = tuple(str(c) for c in manifest.context_ids)
    elif "context_ids" in oracle:
        context_ids = tuple(str(c) for c in np.asarray(oracle["context_ids"]).tolist())

    # Per-target control mean: oracle control_mean[target_context]
    # when available, else target_mean - true_delta (identical by
    # BOOK 7.1: mu1 = mu0 + true_delta).
    if "control_mean" in oracle and "target_context" in oracle:
        control_mean = _float_array(oracle["control_mean"], "oracle['control_mean']")
        target_context = np.asarray(oracle["target_context"])
        if target_context.shape != (len(targets),):
            raise ValueError("oracle['target_context'] must align with targets")
        if control_mean.shape[1] != target_mean.shape[1]:
            raise ValueError("oracle['control_mean'] gene count mismatch")
        if target_context.size and (
            int(target_context.min()) < 0
            or int(target_context.max()) >= control_mean.shape[0]
        ):
            raise ValueError("oracle['target_context'] index out of range")
        control_per_target = control_mean[target_context.astype(np.int64)]
        derived = target_mean - true_delta
        if not np.allclose(control_per_target, derived, rtol=0, atol=1e-9):
            raise ValueError(
                "oracle control_mean/target_context inconsistent with "
                "target_mean - true_delta (BOOK 7.1)")
    else:
        control_per_target = target_mean - true_delta

    signal_mask = (
        _mask_array(oracle["signal_mask"], "oracle['signal_mask']")
        if "signal_mask" in oracle else None
    )
    invariant_mask = (
        _mask_array(oracle["invariant_mask"], "oracle['invariant_mask']")
        if "invariant_mask" in oracle else None
    )
    for name, mask in (("signal_mask", signal_mask), ("invariant_mask", invariant_mask)):
        if mask is not None and mask.shape != target_mean.shape:
            raise ValueError(f"oracle['{name}'] shape mismatch")
    if signal_mask is not None and invariant_mask is not None:
        if not np.array_equal(invariant_mask, ~signal_mask):
            raise ValueError("oracle invariant_mask must be the complement of signal_mask")

    components: dict[str, tuple[str, ...]] = {}
    if catalog_raw is not None:
        for spec in catalog_raw:
            if isinstance(spec, Mapping):
                condition_id = str(spec["condition_id"])
                raw = spec.get("components", ())
            else:
                condition_id = str(spec.condition_id)
                raw = getattr(spec, "components", ())
            components[condition_id] = tuple(str(c) for c in raw)
    for _, condition_id in keys:
        if condition_id not in components:
            if condition_id == CONTROL_CONDITION_ID:
                components[condition_id] = ()
            else:
                # ADR-11: combination IDs join components with '+'.
                components[condition_id] = tuple(
                    part for part in condition_id.split("+") if part)

    return _RunArrays(
        keys=keys,
        index=index,
        target_mean=target_mean,
        true_delta=true_delta,
        control_per_target=np.array(control_per_target, dtype=np.float64, copy=True),
        signal_mask=signal_mask,
        invariant_mask=invariant_mask,
        components=components,
        context_ids=context_ids,
    )


def _is_combination(arrays: _RunArrays, condition_id: str) -> bool:
    return len(arrays.components.get(condition_id, ())) >= 2


# --- Builders -------------------------------------------------------------------


def baseline_only(run: Any) -> NDArray[np.float64]:
    """Control mean for every target (BOOK 8 baseline-only witness).

    The matched-control predicted delta is identically zero, so
    signal F1 is 0 while raw-expression R2 remains high wherever
    background energy dominates.
    """
    arrays = _extract(run)
    return np.array(arrays.control_per_target, dtype=np.float64, copy=True)


def exact_oracle(run: Any) -> NDArray[np.float64]:
    """Oracle target means (BOOK 8: RMSE 0, F1 = 1, FPR = 0)."""
    arrays = _extract(run)
    return np.array(arrays.target_mean, dtype=np.float64, copy=True)


def additive_composer(run: Any) -> NDArray[np.float64]:
    """Compose combinations from single-condition information only.

    CTRL and single targets predict their target means; a combination
    predicts ``control + sum of component single deltas``, where each
    single delta is computed from that single's target mean minus the
    same-context control mean — exactly the information a model that
    learned the singles could use. Combination truth (including any
    Omega) is never read, so on ``interaction_ood`` this baseline
    misses the interaction term by construction.
    """
    arrays = _extract(run)
    out = np.array(arrays.target_mean, dtype=np.float64, copy=True)
    single_delta: dict[tuple[str, str], NDArray[np.float64]] = {}
    for (context_id, condition_id), row in arrays.index.items():
        if not _is_combination(arrays, condition_id):
            single_delta[(context_id, condition_id)] = (
                arrays.target_mean[row] - arrays.control_per_target[row])
    for (context_id, condition_id), row in arrays.index.items():
        if not _is_combination(arrays, condition_id):
            continue
        composed = np.array(arrays.control_per_target[row], copy=True)
        for component in arrays.components[condition_id]:
            key = (context_id, component)
            if key not in single_delta:
                raise ValueError(
                    f"combination {condition_id!r} component {component!r} "
                    f"has no single target row in context {context_id!r}")
            composed = composed + single_delta[key]
        out[row] = composed
    return out


def background_leaky(
    run: Any,
    leak_scale: float = 1.0,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.float64]:
    """Exact oracle plus a controlled leak on invariant genes.

    ``leak = leak_scale * 0.5 * sign`` with a deterministic sign
    pattern from ``SeedSequence(seed)``, added on invariant-mask
    genes of perturbed targets. CTRL targets stay clean: the
    matched-control delta (BOOK 7.3) subtracts the predicted CTRL
    row, so leaking there would cancel the witness. At the default
    scale every invariant gene of every perturbed cell clears
    ``tau_pred``, driving pooled background FPR far above 0.05.
    """
    leak_scale = _validate_nonnegative(leak_scale, "leak_scale")
    seed = _validate_seed(seed)
    arrays = _extract(run)
    invariant = arrays.invariant_mask
    if invariant is None:
        if arrays.signal_mask is None:
            raise ValueError(
                "background_leaky requires oracle invariant_mask or signal_mask")
        invariant = ~arrays.signal_mask
    out = np.array(arrays.target_mean, dtype=np.float64, copy=True)
    if leak_scale == 0.0:
        return out
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    signs = rng.choice(np.array([-1.0, 1.0]), size=out.shape)
    perturbed = np.array(
        [condition_id != CONTROL_CONDITION_ID for _, condition_id in arrays.keys])
    leak_mask = invariant & perturbed[:, None]
    out = out + (leak_scale * LEAK_MAGNITUDE * signs) * leak_mask
    return out


def sign_flipped(run: Any) -> NDArray[np.float64]:
    """Control minus the true delta: support kept, direction reversed."""
    arrays = _extract(run)
    return arrays.control_per_target - arrays.true_delta


def near_oracle(
    run: Any,
    noise_sd: float = 0.05,
    seed: int = DEFAULT_SEED,
) -> NDArray[np.float64]:
    """Target means plus deterministic Gaussian noise (BOOK 8).

    Noise is added to every target row including CTRL, so the
    matched-control delta carries the difference of two noise draws
    (sd ``noise_sd * sqrt(2)``). At the default ``noise_sd=0.05``
    this keeps pooled F1 >= 0.95 and FPR <= 0.05 on the default
    presets (verified in tests), the calibration behaviour T010's
    1000-case gate relies on.
    """
    noise_sd = _validate_nonnegative(noise_sd, "noise_sd")
    seed = _validate_seed(seed)
    arrays = _extract(run)
    out = np.array(arrays.target_mean, dtype=np.float64, copy=True)
    if noise_sd == 0.0:
        return out
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    return out + rng.normal(0.0, noise_sd, size=out.shape)


def context_blind(run: Any) -> NDArray[np.float64]:
    """One context-independent effect applied to every context.

    The shared effect for each condition is the reference (first)
    context's perturbation effect, ``target_mean[ref, cond] -
    control[ref]``, predicted on top of each context's own control
    mean. This is the model of BOOK 7.5.6 that treats a single
    cross-context effect as universal: exact wherever true effects
    are context-independent, and sign-flipped on every
    non-reference context of ``sign_flip``.

    A symmetric average of the two opposite sign-flip effects would
    collapse to the identically-zero delta of ``baseline_only``,
    which ADR-12A explicitly does not count as a sign flip (a
    directionless prediction has no direction to flip); the
    reference-context shared effect is therefore the adversarial
    witness that exercises the SIGN_FLIP trigger.
    """
    arrays = _extract(run)
    reference_context = arrays.context_ids[0]
    shared_effect: dict[str, NDArray[np.float64]] = {}
    for (context_id, condition_id), row in arrays.index.items():
        if context_id == reference_context:
            shared_effect[condition_id] = (
                arrays.target_mean[row] - arrays.control_per_target[row])
    out = np.empty_like(arrays.target_mean)
    for (context_id, condition_id), row in arrays.index.items():
        if condition_id not in shared_effect:
            raise ValueError(
                f"condition {condition_id!r} has no target row in reference "
                f"context {reference_context!r}")
        out[row] = arrays.control_per_target[row] + shared_effect[condition_id]
    return out
