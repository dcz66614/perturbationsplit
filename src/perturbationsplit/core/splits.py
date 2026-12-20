"""OOD split construction and validation (P058-T006).

Implements the split semantics of PROJECT_BOOK.md sections 7.2, 7.5
and 9.2-9.3 under the S0 ADR rulings (handoff/ADR_S0_DECISIONS.md):

* ADR-10: ``TRAIN`` conditions are the conditions present in the
  training cells; ``EVAL`` targets are the seen singles (including one
  CTRL target row per context, the matched-control baseline of
  BOOK 7.3); ``OOD_ADDITIVE`` / ``OOD_INTERACTION`` targets are the
  held-out combinations.
* BOOK 7.2: an additive held-out combination satisfies
  ``true_delta[a+b] == true_delta[a] + true_delta[b]`` exactly; an
  interaction combination satisfies
  ``true_delta[a+b] == true_delta[a] + true_delta[b] + Omega[a,b]``
  and, when the interaction is not learnable from training data
  (ADR-13, ``learnable_interaction=False``), carries the
  ``INTERACTION_UNIDENTIFIABLE`` expectation instead of being scored
  as an ordinary OOD failure.
* ADR-19: every split summary carries ``n_targets``,
  ``n_train_conditions``, ``n_eval_targets``, ``n_ood_additive`` and
  ``n_ood_interaction`` (the same keys ``core.audit.evaluate_run``
  reports).

``validate_split`` fails closed: any combination condition leaking
into the training cells (or into the declared train condition list),
any broken additive/interaction identity, or any combination whose
components were not seen as singles yields ``ok=False`` with the
responsible check named. Structural problems (missing oracle arrays,
shape mismatches, unknown targets) are reported as failed checks
rather than raised, so a malformed run can never validate by
accident.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    ConditionKind,
    MetricStatus,
    Preset,
    SplitKind,
)

__all__ = [
    "ADDITIVE_TOLERANCE",
    "SPLIT_SUMMARY_KEYS",
    "SplitCheck",
    "SplitValidation",
    "build_split_summary",
    "expected_cell_status",
    "held_out_combos",
    "validate_split",
]

# BOOK 7.2 identities are exact in the generator; validation allows
# only floating-point summation noise (T006 brief: tolerance 1e-12).
ADDITIVE_TOLERANCE = 1e-12

# ADR-19 split_summary keys, in ADR order.
SPLIT_SUMMARY_KEYS = (
    "n_targets",
    "n_train_conditions",
    "n_eval_targets",
    "n_ood_additive",
    "n_ood_interaction",
)

_OOD_SPLITS = (SplitKind.OOD_ADDITIVE, SplitKind.OOD_INTERACTION)
_EVAL_SPLITS = (SplitKind.TRAIN, SplitKind.EVAL)


@dataclass(frozen=True)
class SplitCheck:
    """One named split-validation check with its evidence."""

    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class SplitValidation:
    """Structured outcome of ``validate_split`` (fail-closed).

    ``ok`` is True only when every check passed. ``checks`` names
    each verified property; ``summary`` is the ADR-19 split summary;
    ``interaction_unidentifiable_targets`` lists the (context,
    condition) targets that carry the INTERACTION_UNIDENTIFIABLE
    expectation under ADR-13 (interaction combinations when
    ``learnable_interaction`` is False).
    """

    ok: bool
    checks: tuple[SplitCheck, ...]
    summary: dict[str, int]
    interaction_unidentifiable_targets: tuple[tuple[str, str], ...] = ()

    @property
    def failed_checks(self) -> tuple[SplitCheck, ...]:
        return tuple(check for check in self.checks if not check.passed)

    def check(self, name: str) -> SplitCheck | None:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checks": [check.to_dict() for check in self.checks],
            "split_summary": dict(self.summary),
            "interaction_unidentifiable_targets": [
                list(key) for key in self.interaction_unidentifiable_targets
            ],
        }


# --- Target / catalog extraction (TargetSpec, mapping, or tuple forms) -------


def _target_parts(target: Any) -> tuple[str, str, SplitKind | None]:
    """(context_id, condition_id, split-or-None) for a target-like row."""
    if isinstance(target, Mapping):
        context_id, condition_id = target["context_id"], target["condition_id"]
        raw_split = target.get("split")
    elif hasattr(target, "context_id") and hasattr(target, "condition_id"):
        context_id, condition_id = target.context_id, target.condition_id
        raw_split = getattr(target, "split", None)
    else:
        try:
            context_id, condition_id = target[0], target[1]
            raw_split = target[2] if len(target) > 2 else None
        except (TypeError, IndexError, KeyError) as exc:
            raise ValueError(f"cannot read target row: {target!r}") from exc
    if raw_split is None:
        split = None
    elif isinstance(raw_split, SplitKind):
        split = raw_split
    else:
        try:
            split = SplitKind(str(raw_split))
        except ValueError as exc:
            raise ValueError(f"unknown target split: {raw_split!r}") from exc
    return str(context_id), str(condition_id), split


def _catalog_components(catalog: Any) -> dict[str, tuple[str, ...]]:
    components: dict[str, tuple[str, ...]] = {}
    if catalog is None:
        return components
    for spec in catalog:
        if isinstance(spec, Mapping):
            condition_id = spec["condition_id"]
            raw = spec.get("components", ())
        else:
            condition_id = spec.condition_id
            raw = getattr(spec, "components", ())
        components[str(condition_id)] = tuple(str(c) for c in raw)
    return components


def _catalog_kinds(catalog: Any) -> dict[str, ConditionKind]:
    kinds: dict[str, ConditionKind] = {}
    if catalog is None:
        return kinds
    for spec in catalog:
        if isinstance(spec, Mapping):
            condition_id, raw_kind = spec["condition_id"], spec.get("kind")
        else:
            condition_id, raw_kind = spec.condition_id, getattr(spec, "kind", None)
        if raw_kind is None:
            continue
        kinds[str(condition_id)] = (
            raw_kind if isinstance(raw_kind, ConditionKind)
            else ConditionKind(str(raw_kind))
        )
    return kinds


def _components_of(
    condition_id: str, catalog: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    if condition_id in catalog:
        return catalog[condition_id]
    if condition_id == CONTROL_CONDITION_ID:
        return ()
    # ADR-11: combination IDs join component IDs with '+'.
    return tuple(part for part in condition_id.split("+") if part)


def _is_combination(
    condition_id: str,
    catalog: Mapping[str, tuple[str, ...]],
    kinds: Mapping[str, ConditionKind] | None = None,
) -> bool:
    if kinds is not None and condition_id in kinds:
        return kinds[condition_id] is ConditionKind.COMBINATION
    return len(_components_of(condition_id, catalog)) >= 2


def _resolved_split(
    condition_id: str,
    split: SplitKind | None,
    catalog: Mapping[str, tuple[str, ...]],
    kinds: Mapping[str, ConditionKind] | None = None,
) -> SplitKind:
    """Explicit split when carried; otherwise combos are OOD_ADDITIVE."""
    if split is not None:
        return split
    if _is_combination(condition_id, catalog, kinds):
        return SplitKind.OOD_ADDITIVE
    return SplitKind.EVAL


def _as_targets(targets: Any) -> list[Any]:
    """Accept a target sequence or a run-like object carrying targets."""
    if targets is None:
        raise ValueError("targets must not be None")
    if isinstance(targets, Mapping) and "targets" in targets:
        return list(targets["targets"])
    carried = getattr(targets, "targets", None)
    if carried is not None and not isinstance(targets, (str, bytes)):
        return list(carried)
    return list(targets)


# --- Split summary (ADR-19) ----------------------------------------------------


def build_split_summary(
    targets: Any,
    train_condition_ids: Sequence[str] | None = None,
    *,
    condition_catalog: Any = None,
) -> dict[str, int]:
    """ADR-19 split summary for ``targets``.

    ``n_eval_targets`` counts TRAIN+EVAL targets (the audit layer's
    convention); ``n_train_conditions`` is the number of distinct
    train conditions. When ``train_condition_ids`` is not supplied it
    is derived as the distinct non-combination conditions among the
    EVAL/TRAIN targets, which for ADR-10 runs is exactly CTRL plus
    the seen singles (the train conditions). Pass the manifest's
    ``split_definition.train_condition_ids`` to pin it explicitly;
    the result then matches ``evaluate_run``'s ``split_summary``.
    """
    rows = _as_targets(targets)
    if not rows:
        raise ValueError("targets must be non-empty")
    catalog = _catalog_components(condition_catalog)
    kinds = _catalog_kinds(condition_catalog)

    n_eval = 0
    n_ood_additive = 0
    n_ood_interaction = 0
    derived_train: set[str] = set()
    for target in rows:
        _, condition_id, raw_split = _target_parts(target)
        split = _resolved_split(condition_id, raw_split, catalog, kinds)
        if split in _EVAL_SPLITS:
            n_eval += 1
            if not _is_combination(condition_id, catalog, kinds):
                derived_train.add(condition_id)
        elif split is SplitKind.OOD_ADDITIVE:
            n_ood_additive += 1
        else:
            n_ood_interaction += 1

    if train_condition_ids is not None:
        n_train_conditions = len({str(c) for c in train_condition_ids})
    else:
        n_train_conditions = len(derived_train)

    return {
        "n_targets": len(rows),
        "n_train_conditions": n_train_conditions,
        "n_eval_targets": n_eval,
        "n_ood_additive": n_ood_additive,
        "n_ood_interaction": n_ood_interaction,
    }


def held_out_combos(targets: Any, *, condition_catalog: Any = None) -> tuple[Any, ...]:
    """The held-out combination targets (OOD splits), in target order."""
    rows = _as_targets(targets)
    catalog = _catalog_components(condition_catalog)
    kinds = _catalog_kinds(condition_catalog)
    held_out = []
    for target in rows:
        _, condition_id, raw_split = _target_parts(target)
        split = _resolved_split(condition_id, raw_split, catalog, kinds)
        if split in _OOD_SPLITS:
            held_out.append(target)
    return tuple(held_out)


def expected_cell_status(
    target: Any,
    learnable_interaction: bool = False,
    *,
    condition_catalog: Any = None,
) -> MetricStatus:
    """Expected cell status for a target under ADR-13.

    Interaction combinations with ``learnable_interaction=False`` are
    INTERACTION_UNIDENTIFIABLE (BOOK 7.2); every other target is
    evaluated normally (OK). INVALID_INPUT is an import-layer status
    (BOOK 9.3) and is never an expectation here.
    """
    catalog = _catalog_components(condition_catalog)
    kinds = _catalog_kinds(condition_catalog)
    _, condition_id, raw_split = _target_parts(target)
    split = _resolved_split(condition_id, raw_split, catalog, kinds)
    if split is SplitKind.OOD_INTERACTION and not learnable_interaction:
        return MetricStatus.INTERACTION_UNIDENTIFIABLE
    return MetricStatus.OK


# --- Whole-run validation -------------------------------------------------------


@dataclass
class _RunParts:
    targets: list[Any]
    oracle: Mapping[str, Any]
    catalog: dict[str, tuple[str, ...]]
    kinds: dict[str, ConditionKind]
    condition_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    train_condition_ids: tuple[str, ...] | None
    cell_context: np.ndarray | None
    cell_condition: np.ndarray | None
    preset: Preset | None
    learnable_interaction: bool
    omega_by_target: np.ndarray | None


def _get(run: Any, name: str, default: Any = None) -> Any:
    if isinstance(run, Mapping):
        return run.get(name, default)
    return getattr(run, name, default)


def _extract(run: Any) -> _RunParts:
    if run is None:
        raise ValueError("run must not be None")
    oracle = _get(run, "oracle")
    if oracle is None and isinstance(run, Mapping) and "true_delta" in run:
        oracle = run
    if not isinstance(oracle, Mapping):
        raise ValueError("run.oracle must be a mapping of oracle arrays")
    targets_raw = _get(run, "targets")
    if targets_raw is None:
        raise ValueError("run.targets is required for split validation")
    targets = list(targets_raw)

    manifest = _get(run, "manifest")
    catalog_raw = _get(run, "condition_catalog")
    if catalog_raw is None and manifest is not None:
        catalog_raw = getattr(manifest, "condition_catalog", None)
    catalog = _catalog_components(catalog_raw)
    kinds = _catalog_kinds(catalog_raw)

    condition_ids_raw = _get(run, "condition_ids")
    if condition_ids_raw is None and catalog_raw is not None:
        condition_ids_raw = tuple(catalog)
    if condition_ids_raw is None:
        condition_ids_raw = tuple(
            dict.fromkeys(_target_parts(t)[1] for t in targets)
        )
    condition_ids = tuple(str(c) for c in condition_ids_raw)

    context_ids_raw = None
    if manifest is not None:
        context_ids_raw = getattr(manifest, "context_ids", None)
    if context_ids_raw is None and "context_ids" in oracle:
        context_ids_raw = tuple(str(c) for c in np.asarray(oracle["context_ids"]).tolist())
    if context_ids_raw is None:
        context_ids_raw = tuple(dict.fromkeys(_target_parts(t)[0] for t in targets))
    context_ids = tuple(str(c) for c in context_ids_raw)

    train_condition_ids = _get(run, "train_condition_ids")
    if train_condition_ids is None and manifest is not None:
        split_definition = getattr(manifest, "split_definition", None)
        if split_definition is not None:
            train_condition_ids = getattr(split_definition, "train_condition_ids", None)
    train_tuple = (
        None if train_condition_ids is None
        else tuple(str(c) for c in train_condition_ids)
    )

    def _cells(name: str) -> np.ndarray | None:
        raw = _get(run, name)
        if raw is None:
            return None
        return np.asarray(raw)

    config = _get(run, "config")
    if config is None and manifest is not None:
        config = getattr(manifest, "generator_config", None)
    preset_raw = getattr(config, "preset", None) if config is not None else None
    preset = preset_raw if isinstance(preset_raw, Preset) else None

    learnable_raw = _get(run, "learnable_interaction")
    if learnable_raw is None and manifest is not None:
        learnable_raw = getattr(manifest, "learnable_interaction", None)
    learnable = bool(learnable_raw) if learnable_raw is not None else False

    omega_raw = _get(run, "omega_by_target")
    if omega_raw is None:
        omega_raw = oracle.get("omega_by_target")
    omega = None if omega_raw is None else np.asarray(omega_raw, dtype=np.float64)

    return _RunParts(
        targets=targets,
        oracle=oracle,
        catalog=catalog,
        kinds=kinds,
        condition_ids=condition_ids,
        context_ids=context_ids,
        train_condition_ids=train_tuple,
        cell_context=_cells("cell_context"),
        cell_condition=_cells("cell_condition"),
        preset=preset,
        learnable_interaction=learnable,
        omega_by_target=omega,
    )


def _fail(name: str, detail: str) -> SplitCheck:
    return SplitCheck(name=name, passed=False, detail=detail)


def _pass(name: str, detail: str) -> SplitCheck:
    return SplitCheck(name=name, passed=True, detail=detail)


def validate_split(run: Any) -> SplitValidation:
    """Validate a generated run's OOD split (fail-closed, BOOK 7.2).

    Checks, in order: run structure; CTRL present per context; split
    labels consistent with ADR-10 and the preset; train conditions
    exactly CTRL+singles per context; no combination leakage into
    train cells (``no_combo_train_cells``); every combination's
    components seen as singles; the additive identity for additive
    combinations; the singles+Omega identity for interaction
    combinations; the INTERACTION_UNIDENTIFIABLE expectation under
    ADR-13; and ADR-19 summary consistency. ``ok`` requires every
    check to pass.
    """
    checks: list[SplitCheck] = []
    iu_targets: tuple[tuple[str, str], ...] = ()
    summary: dict[str, int] = {key: 0 for key in SPLIT_SUMMARY_KEYS}

    try:
        parts = _extract(run)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        checks.append(_fail("run_structure", f"cannot extract run parts: {exc}"))
        return SplitValidation(ok=False, checks=tuple(checks), summary=summary)

    targets = parts.targets
    catalog, kinds = parts.catalog, parts.kinds

    # --- Structure ---------------------------------------------------------
    structure_problems: list[str] = []
    keys: list[tuple[str, str]] = []
    splits: list[SplitKind] = []
    try:
        for target in targets:
            context_id, condition_id, raw_split = _target_parts(target)
            keys.append((context_id, condition_id))
            splits.append(_resolved_split(condition_id, raw_split, catalog, kinds))
    except ValueError as exc:
        structure_problems.append(str(exc))
    if not targets:
        structure_problems.append("targets is empty")
    if len(set(keys)) != len(keys):
        structure_problems.append("duplicate (context, condition) target rows")
    known_conditions = set(parts.condition_ids) | set(catalog)
    for context_id, condition_id in keys:
        if context_id not in parts.context_ids:
            structure_problems.append(f"target context {context_id!r} not in context_ids")
        if condition_id not in known_conditions:
            structure_problems.append(
                f"target condition {condition_id!r} not in condition catalog")
    ctrls = [c for c in known_conditions if c == CONTROL_CONDITION_ID]
    if len(ctrls) != 1:
        structure_problems.append("condition catalog must contain exactly one CTRL")

    true_delta: np.ndarray | None = None
    if "true_delta" not in parts.oracle:
        structure_problems.append("oracle is missing 'true_delta'")
    else:
        try:
            true_delta = np.asarray(parts.oracle["true_delta"], dtype=np.float64)
            if true_delta.ndim != 2:
                structure_problems.append(
                    f"oracle true_delta must be 2-D, got shape {true_delta.shape}")
                true_delta = None
            elif true_delta.shape[0] != len(targets):
                structure_problems.append(
                    f"oracle true_delta has {true_delta.shape[0]} rows for "
                    f"{len(targets)} targets")
                true_delta = None
            elif not np.all(np.isfinite(true_delta)):
                structure_problems.append("oracle true_delta contains non-finite values")
                true_delta = None
        except (ValueError, TypeError) as exc:
            structure_problems.append(f"oracle true_delta unreadable: {exc}")

    if (parts.cell_context is None) != (parts.cell_condition is None):
        structure_problems.append("cell_context/cell_condition must be supplied together")
    if parts.cell_context is not None and parts.cell_condition is not None:
        if parts.cell_context.shape != parts.cell_condition.shape:
            structure_problems.append("cell_context/cell_condition shape mismatch")
        elif parts.cell_condition.size:
            if int(parts.cell_condition.min()) < 0 or int(parts.cell_condition.max()) >= len(parts.condition_ids):
                structure_problems.append("cell_condition index out of catalog range")
            if int(parts.cell_context.min()) < 0 or int(parts.cell_context.max()) >= len(parts.context_ids):
                structure_problems.append("cell_context index out of context range")

    if structure_problems:
        checks.append(_fail("run_structure", "; ".join(sorted(set(structure_problems)))))
    else:
        checks.append(_pass(
            "run_structure",
            f"{len(targets)} targets, {len(parts.context_ids)} contexts, "
            f"{len(known_conditions)} catalog conditions; oracle aligned and finite"))

    index = {key: i for i, key in enumerate(keys)}
    singles = {
        cid for cid in known_conditions
        if not _is_combination(cid, catalog, kinds) and cid != CONTROL_CONDITION_ID
    }
    combos = {cid for cid in known_conditions if _is_combination(cid, catalog, kinds)}
    expected_train = {CONTROL_CONDITION_ID} | singles

    # --- CTRL per context (BOOK 7.3/9.3) -----------------------------------
    missing_ctrl = [
        ctx for ctx in parts.context_ids if (ctx, CONTROL_CONDITION_ID) not in index
    ]
    if missing_ctrl:
        checks.append(_fail(
            "ctrl_present_per_context",
            f"contexts without a CTRL target: {missing_ctrl}"))
    else:
        checks.append(_pass(
            "ctrl_present_per_context",
            f"CTRL target present in all {len(parts.context_ids)} contexts"))

    # --- Split labels (ADR-10) ----------------------------------------------
    label_problems: list[str] = []
    for (context_id, condition_id), split in zip(keys, splits):
        is_combo = _is_combination(condition_id, catalog, kinds)
        if is_combo and split not in _OOD_SPLITS:
            label_problems.append(
                f"{context_id}/{condition_id}: combination labelled {split.value}")
        if not is_combo and split in _OOD_SPLITS:
            label_problems.append(
                f"{context_id}/{condition_id}: non-combination labelled {split.value}")
        if is_combo and parts.preset is Preset.INTERACTION_OOD \
                and split is not SplitKind.OOD_INTERACTION:
            label_problems.append(
                f"{context_id}/{condition_id}: interaction_ood combination "
                f"labelled {split.value}, expected OOD_INTERACTION")
        if is_combo and parts.preset is not None \
                and parts.preset is not Preset.INTERACTION_OOD \
                and split is not SplitKind.OOD_ADDITIVE:
            label_problems.append(
                f"{context_id}/{condition_id}: additive-preset combination "
                f"labelled {split.value}, expected OOD_ADDITIVE")
    if label_problems:
        checks.append(_fail("split_labels_consistent", "; ".join(label_problems[:6])))
    else:
        checks.append(_pass(
            "split_labels_consistent",
            "CTRL/singles are EVAL/TRAIN targets; combinations are OOD targets "
            "matching the preset (ADR-10)"))

    # --- Train conditions exactly CTRL+singles ------------------------------
    train_problems: list[str] = []
    train_sources = 0
    if parts.train_condition_ids is not None:
        train_sources += 1
        declared = set(parts.train_condition_ids)
        if declared != expected_train:
            train_problems.append(
                f"declared train_condition_ids {sorted(declared)} != "
                f"CTRL+singles {sorted(expected_train)}")
    cell_train_by_context: dict[str, set[str]] = {}
    if parts.cell_context is not None and parts.cell_condition is not None \
            and not structure_problems:
        train_sources += 1
        for c_idx, ctx in enumerate(parts.context_ids):
            rows = parts.cell_condition[parts.cell_context == c_idx]
            cell_train_by_context[ctx] = {
                parts.condition_ids[int(i)] for i in np.unique(rows)
            }
            if cell_train_by_context[ctx] != expected_train:
                train_problems.append(
                    f"context {ctx}: train cell conditions "
                    f"{sorted(cell_train_by_context[ctx])} != CTRL+singles "
                    f"{sorted(expected_train)}")
    if train_sources == 0:
        train_problems.append(
            "no train evidence: neither train_condition_ids nor train cells supplied")
    if train_problems:
        checks.append(_fail(
            "train_conditions_exact_ctrl_plus_singles", "; ".join(train_problems[:6])))
    else:
        checks.append(_pass(
            "train_conditions_exact_ctrl_plus_singles",
            f"train conditions are exactly {sorted(expected_train)} in every context"))

    # --- No combination leakage into train ----------------------------------
    leaked: list[str] = []
    if parts.train_condition_ids is not None:
        leaked += sorted(set(parts.train_condition_ids) & combos)
    if parts.cell_condition is not None and not structure_problems:
        cell_conditions = {
            parts.condition_ids[int(i)] for i in np.unique(parts.cell_condition)
        }
        leaked += sorted(cell_conditions & combos)
    leaked = sorted(set(leaked))
    if leaked:
        checks.append(_fail(
            "no_combo_train_cells",
            f"LEAKAGE: held-out combination(s) present in training data: {leaked}"))
    elif train_sources == 0:
        checks.append(_fail(
            "no_combo_train_cells",
            "cannot verify leakage: no train condition evidence supplied"))
    else:
        checks.append(_pass(
            "no_combo_train_cells",
            "no held-out combination condition appears in train cells or the "
            "declared train condition list"))

    # --- Combination components are seen singles -----------------------------
    seen_train: set[str] = set()
    if parts.train_condition_ids is not None:
        seen_train |= set(parts.train_condition_ids)
    for ctx_conditions in cell_train_by_context.values():
        seen_train |= ctx_conditions
    component_problems: list[str] = []
    combo_targets = [
        (key, split) for key, split in zip(keys, splits)
        if _is_combination(key[1], catalog, kinds)
    ]
    for (context_id, condition_id), _split in combo_targets:
        components = _components_of(condition_id, catalog)
        if len(components) < 2:
            component_problems.append(
                f"{context_id}/{condition_id}: fewer than 2 components")
            continue
        for component in components:
            if component not in singles:
                component_problems.append(
                    f"{context_id}/{condition_id}: component {component!r} "
                    "is not a catalog single")
            elif seen_train and component not in seen_train:
                component_problems.append(
                    f"{context_id}/{condition_id}: component {component!r} "
                    "was not seen in training")
            if (context_id, component) not in index:
                component_problems.append(
                    f"{context_id}/{condition_id}: component {component!r} "
                    f"has no target row in context {context_id}")
    if component_problems:
        checks.append(_fail(
            "combo_components_seen_singles", "; ".join(component_problems[:6])))
    else:
        checks.append(_pass(
            "combo_components_seen_singles",
            f"all {len(combo_targets)} combination targets decompose into "
            "singles seen in training with same-context target rows"))

    # --- Additive identity (BOOK 7.2) ----------------------------------------
    additive_targets = [
        key for key, split in zip(keys, splits) if split is SplitKind.OOD_ADDITIVE
    ]
    if true_delta is None:
        checks.append(_fail(
            "additive_identity", "not evaluated: oracle true_delta unavailable"))
    elif not additive_targets:
        checks.append(_pass(
            "additive_identity", "no additive combinations in this split"))
    else:
        worst = 0.0
        worst_key: tuple[str, str] | None = None
        identity_problems: list[str] = []
        for context_id, condition_id in additive_targets:
            components = _components_of(condition_id, catalog)
            if any((context_id, c) not in index for c in components):
                identity_problems.append(
                    f"{context_id}/{condition_id}: missing component target row")
                continue
            expected = np.sum(
                [true_delta[index[(context_id, c)]] for c in components], axis=0)
            diff = float(np.max(np.abs(true_delta[index[(context_id, condition_id)]] - expected)))
            if diff > worst:
                worst, worst_key = diff, (context_id, condition_id)
        if identity_problems:
            checks.append(_fail("additive_identity", "; ".join(identity_problems[:6])))
        elif worst <= ADDITIVE_TOLERANCE:
            checks.append(_pass(
                "additive_identity",
                f"true_delta[a+b] == true_delta[a] + true_delta[b] for "
                f"{len(additive_targets)} additive combinations "
                f"(max abs diff {worst:.3e} <= {ADDITIVE_TOLERANCE:.0e})"))
        else:
            checks.append(_fail(
                "additive_identity",
                f"{worst_key}: max abs diff {worst:.3e} exceeds "
                f"{ADDITIVE_TOLERANCE:.0e}"))

    # --- Interaction identity: singles + Omega (BOOK 7.2) ---------------------
    interaction_targets = [
        key for key, split in zip(keys, splits) if split is SplitKind.OOD_INTERACTION
    ]
    omega_mask = None
    if "omega_mask" in parts.oracle:
        try:
            omega_mask = np.asarray(parts.oracle["omega_mask"], dtype=bool)
        except (ValueError, TypeError):
            omega_mask = None
    interaction_delta = None
    if "interaction_delta" in parts.oracle:
        try:
            interaction_delta = np.asarray(
                parts.oracle["interaction_delta"], dtype=np.float64)
        except (ValueError, TypeError):
            interaction_delta = None

    if true_delta is None:
        checks.append(_fail(
            "interaction_identity", "not evaluated: oracle true_delta unavailable"))
    elif not interaction_targets:
        checks.append(_pass(
            "interaction_identity", "no interaction combinations in this split"))
    else:
        worst = 0.0
        worst_key = None
        interaction_problems: list[str] = []
        for context_id, condition_id in interaction_targets:
            row = index[(context_id, condition_id)]
            components = _components_of(condition_id, catalog)
            if any((context_id, c) not in index for c in components):
                interaction_problems.append(
                    f"{context_id}/{condition_id}: missing component target row")
                continue
            singles_sum = np.sum(
                [true_delta[index[(context_id, c)]] for c in components], axis=0)
            if parts.omega_by_target is not None:
                if parts.omega_by_target.shape != true_delta.shape:
                    interaction_problems.append(
                        "omega_by_target shape does not match true_delta")
                    continue
                omega = parts.omega_by_target[row]
            elif interaction_delta is not None and interaction_delta.shape == true_delta.shape:
                # interaction_delta = Gamma + Omega and Gamma composes
                # additively, so the residual interaction is Omega.
                omega = interaction_delta[row] - np.sum(
                    [interaction_delta[index[(context_id, c)]] for c in components],
                    axis=0)
            else:
                interaction_problems.append(
                    f"{context_id}/{condition_id}: no Omega source "
                    "(omega_by_target / interaction_delta) to verify against")
                continue
            if not np.any(omega != 0):
                interaction_problems.append(
                    f"{context_id}/{condition_id}: Omega is identically zero; "
                    "an interaction combination must carry a known Omega")
                continue
            if omega_mask is not None and omega_mask.shape == true_delta.shape:
                if not np.array_equal(omega != 0, omega_mask[row]):
                    interaction_problems.append(
                        f"{context_id}/{condition_id}: Omega support != omega_mask")
                    continue
            diff = float(np.max(np.abs(true_delta[row] - singles_sum - omega)))
            if diff > worst:
                worst, worst_key = diff, (context_id, condition_id)
        if interaction_problems:
            checks.append(_fail(
                "interaction_identity", "; ".join(interaction_problems[:6])))
        elif worst <= ADDITIVE_TOLERANCE:
            checks.append(_pass(
                "interaction_identity",
                f"true_delta[a+b] == true_delta[a] + true_delta[b] + Omega[a,b] "
                f"for {len(interaction_targets)} interaction combinations "
                f"(max abs diff {worst:.3e} <= {ADDITIVE_TOLERANCE:.0e})"))
        else:
            checks.append(_fail(
                "interaction_identity",
                f"{worst_key}: max abs diff {worst:.3e} exceeds "
                f"{ADDITIVE_TOLERANCE:.0e}"))

    # --- INTERACTION_UNIDENTIFIABLE expectation (ADR-13) ----------------------
    iu_targets = tuple(
        key for key, split in zip(keys, splits)
        if split is SplitKind.OOD_INTERACTION and not parts.learnable_interaction
    )
    iu_problems: list[str] = []
    if parts.preset is Preset.INTERACTION_OOD and not parts.learnable_interaction:
        expected_iu = {key for key in keys if _is_combination(key[1], catalog, kinds)}
        if set(iu_targets) != expected_iu:
            iu_problems.append(
                "interaction_ood with learnable_interaction=False must mark "
                "every combination INTERACTION_UNIDENTIFIABLE")
    for target, key in zip(targets, keys):
        status = expected_cell_status(
            target, parts.learnable_interaction,
            condition_catalog=_catalog_as_specs(catalog, kinds))
        is_iu = key in set(iu_targets)
        if (status is MetricStatus.INTERACTION_UNIDENTIFIABLE) != is_iu:
            iu_problems.append(f"{key}: expected status {status.value} inconsistent")
            break
    if iu_problems:
        checks.append(_fail(
            "interaction_unidentifiable_expectation", "; ".join(iu_problems[:6])))
    elif parts.learnable_interaction:
        checks.append(_pass(
            "interaction_unidentifiable_expectation",
            "learnable_interaction=True: interaction combinations are evaluated "
            "as ordinary OOD targets (ADR-13)"))
    else:
        checks.append(_pass(
            "interaction_unidentifiable_expectation",
            f"{len(iu_targets)} interaction combination target(s) carry the "
            "INTERACTION_UNIDENTIFIABLE expectation and are excluded from "
            "OOD_FAIL (ADR-13)"))

    # --- ADR-19 summary consistency -------------------------------------------
    try:
        summary = build_split_summary(
            targets, parts.train_condition_ids,
            condition_catalog=_catalog_as_specs(catalog, kinds))
        total = (
            summary["n_eval_targets"] + summary["n_ood_additive"]
            + summary["n_ood_interaction"])
        summary_problems: list[str] = []
        if total != summary["n_targets"]:
            summary_problems.append(
                f"eval+ood counts {total} != n_targets {summary['n_targets']}")
        if train_sources and summary["n_train_conditions"] != len(expected_train):
            summary_problems.append(
                f"n_train_conditions {summary['n_train_conditions']} != "
                f"CTRL+singles count {len(expected_train)}")
        if summary_problems:
            checks.append(_fail(
                "split_summary_consistent", "; ".join(summary_problems)))
        else:
            checks.append(_pass(
                "split_summary_consistent",
                f"ADR-19 summary {summary} is internally consistent"))
    except ValueError as exc:
        checks.append(_fail("split_summary_consistent", f"summary failed: {exc}"))

    ok = all(check.passed for check in checks)
    return SplitValidation(
        ok=ok,
        checks=tuple(checks),
        summary=summary,
        interaction_unidentifiable_targets=iu_targets,
    )


def _catalog_as_specs(
    catalog: Mapping[str, tuple[str, ...]],
    kinds: Mapping[str, ConditionKind],
) -> list[dict[str, Any]]:
    """Re-express extracted catalog data in the mapping spec form."""
    return [
        {
            "condition_id": condition_id,
            "kind": kinds.get(condition_id, ConditionKind.SINGLE).value
            if condition_id in kinds else None,
            "components": list(components),
        }
        for condition_id, components in catalog.items()
    ]
