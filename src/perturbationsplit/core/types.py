"""Frozen S0 contracts for PerturbationSplit (T002).

This module defines data contracts only: enums, threshold constants, and
dataclasses mirroring PROJECT_BOOK.md sections 7-9. It contains no
generator math and no metric computation; those are owned by T003/T005
and must implement the definitions frozen here.

Every numeric default below traces to a PROJECT_BOOK.md section, cited
inline. Where the BOOK defines a symbol but no number (e.g. generator
dimensions in section 7.1), the default is marked PROVISIONAL and needs
an ADR before the owning task freezes it; S0 does not silently resolve
such ambiguities.

PROVISIONAL DENOMINATOR POLICIES (ADR required before T005; the BOOK
does not define these cases, see section 7.4):
  * Zero-denominator precision/recall/FPR/R2/Pearson -> UNDEFINED
    (value None), never 0 and never PASS. Pearson UNDEFINED for
    <5 genes or zero variance is BOOK-frozen (section 7.4).
  * F1 is computed from counts as 2TP/(2TP+FP+FN), so F1 = 0 when
    TP = 0 and the true support is non-empty even if precision is
    UNDEFINED; F1 is UNDEFINED only when 2TP+FP+FN = 0.
  * A predicted delta of exactly 0 on a true-support gene counts as
    sign-incorrect (zero has no direction; support membership uses
    |delta| >= tau_pred, section 7.4).
  * Aggregation of per-cell metrics into aggregate_metrics (macro vs
    pooled/micro) and of OOD Pearson across combinations/contexts is
    not defined by the BOOK and remains ADR-pending; the report schema
    only fixes the field shape.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# --- Schema / scale identifiers -------------------------------------------------

# PROJECT_BOOK.md header: frozen specification version. The run
# manifest carries schema_version (below); SPEC_VERSION pins the
# document version the contracts were frozen under (T007 I/O checks).
SPEC_VERSION = "1.0.0"
# BOOK section 9.2: manifest schema identifier.
SCHEMA_VERSION_MANIFEST = "perturbation_split/v1"
# BOOK section 9.4: report schema identifier.
SCHEMA_VERSION_REPORT = "perturbationsplit.report/v1"
# BOOK section 7.1 (standardized log-expression) + IMPLEMENTATION_PLAN
# section 0.1 item 4: the single frozen expression scale. Raw counts are
# rejected at import (BOOK section 7.3).
EXPRESSION_SCALE = "synthetic_log_expression"
# BOOK sections 7.3 and 9.3: every context carries a CTRL prediction.
CONTROL_CONDITION_ID = "CTRL"
# BOOK section 10.1 example and IMPLEMENTATION_PLAN T003: fixed seed.
DEFAULT_SEED = 20261129
# BOOK section 7.4: default predicted-support threshold, frozen per run
# in the manifest before results are seen.
TAU_PRED_DEFAULT = 0.25
# BOOK section 7.4: Background Leakage Ratio denominator stabilizer.
BLR_EPSILON = 1e-12

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
# numpy SeedSequence accepts non-negative ints below 2**128 (BOOK 11.1).
_SEED_MAX_EXCLUSIVE = 2**128


class Preset(StrEnum):
    """Fixed synthetic scenarios (BOOK section 7.5, in BOOK order)."""

    SPARSE_SIGNAL = "sparse_signal"  # 7.5.1 sparse, identifiable signal
    BACKGROUND_DOMINANT = "background_dominant"  # 7.5.2 background >> signal
    CONTEXT_CONFOUNDED = "context_confounded"  # 7.5.3 q confounding (7.1)
    ADDITIVE_OOD = "additive_ood"  # 7.5.4 additive held-out combos (7.2)
    INTERACTION_OOD = "interaction_ood"  # 7.5.5 known interaction Omega (7.2)
    SIGN_FLIP = "sign_flip"  # 7.5.6 opposite effects across contexts


class FailureFlag(StrEnum):
    """Report failure flags (BOOK sections 5 FR-08, 8, 10.3).

    Trigger thresholds frozen by the BOOK: BACKGROUND_LEAKAGE when
    background FPR > 0.05 (section 8); BACKGROUND_DOMINATED /
    PERTURBATION_SIGNAL_MISSED for the baseline-only counterexample
    (raw R2 >= 0.90 and signal F1 <= 0.05, sections 8 and 10.3).
    Precise triggers for SIGN_FLIP and OOD_FAIL (e.g. OOD r < 0.90,
    section 8) are PROVISIONAL and need an ADR before T005/T006.
    """

    BACKGROUND_DOMINATED = "BACKGROUND_DOMINATED"
    PERTURBATION_SIGNAL_MISSED = "PERTURBATION_SIGNAL_MISSED"
    BACKGROUND_LEAKAGE = "BACKGROUND_LEAKAGE"
    SIGN_FLIP = "SIGN_FLIP"
    OOD_FAIL = "OOD_FAIL"


class MetricStatus(StrEnum):
    """Status carried by every metric / cell / report (BOOK 7.2, 7.4, 9.3-9.4).

    OK: a finite numeric value is present.
    UNDEFINED: the metric is not defined for this input (BOOK 7.4:
    OOD Pearson with <5 valid genes or zero variance; zero denominators
    per the provisional policy in the module docstring). UNDEFINED is
    never a PASS.
    INTERACTION_UNIDENTIFIABLE: held-out interaction cannot be inferred
    from training information (BOOK 7.2); not an ordinary OOD failure.
    INVALID_INPUT: prediction input failed validation (BOOK 9.3:
    missing/duplicate/mismatched records, NaN/Inf, missing CTRL).
    """

    OK = "OK"
    UNDEFINED = "UNDEFINED"
    INTERACTION_UNIDENTIFIABLE = "INTERACTION_UNIDENTIFIABLE"
    INVALID_INPUT = "INVALID_INPUT"


class ConditionKind(StrEnum):
    """Condition catalog kinds. PROVISIONAL S0 shape (ADR-pending):
    BOOK sections 7.2/9.3 distinguish CTRL, single perturbations and
    combinations (e.g. PERT_A+PERT_B) but do not enumerate a kind field.
    """

    CONTROL = "CONTROL"
    SINGLE = "SINGLE"
    COMBINATION = "COMBINATION"


class SplitKind(StrEnum):
    """Prediction-target split labels. PROVISIONAL S0 values
    (ADR-pending): BOOK section 9.2 names a ``split`` column in
    prediction_targets.csv without enumerating its values; T006 owns
    the final split semantics.
    """

    TRAIN = "TRAIN"
    EVAL = "EVAL"
    OOD_ADDITIVE = "OOD_ADDITIVE"
    OOD_INTERACTION = "OOD_INTERACTION"


# Per-cell metric names (BOOK section 7.4). ood_pearson_r is defined
# only for additive held-out combinations (sections 7.2/7.4).
CELL_METRIC_NAMES = (
    "signal_precision",
    "signal_recall",
    "signal_f1",
    "background_fpr",
    "background_leakage_ratio",
    "delta_rmse",
    "sign_accuracy",
    "raw_expression_r2",
)
CELL_OPTIONAL_METRIC_NAMES = ("ood_pearson_r",)
# Aggregate metric names (BOOK sections 7.4, 9.4, 10.3).
AGGREGATE_METRIC_NAMES = (
    "raw_expression_r2",
    "signal_precision",
    "signal_recall",
    "signal_f1",
    "background_fpr",
    "background_leakage_ratio",
    "delta_rmse",
    "sign_accuracy",
    "ood_additive_pearson_r",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_seed(seed: int) -> None:
    _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be an int")
    _require(0 <= seed < _SEED_MAX_EXCLUSIVE, "seed must satisfy 0 <= seed < 2**128")


def _validate_finite(name: str, value: float) -> None:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be a number")
    _require(math.isfinite(float(value)), f"{name} must be finite")


def _exact_keys(data: Any, expected: Any, label: str) -> dict[str, Any]:
    """T014/F9 strict key-set validation for from_dict parsers.

    Unknown keys are rejected (nothing unvalidated may ride along
    into a re-serialized manifest) and missing keys are rejected
    (no silent default-filling); the error names the offenders.
    """
    _require(isinstance(data, dict), f"{label} must be a dict, got {type(data).__name__}")
    expected_set = set(expected)
    missing = sorted(expected_set - set(data))
    unknown = sorted(set(data) - expected_set)
    _require(
        not missing and not unknown,
        f"{label} key mismatch: missing={missing} unknown={unknown}",
    )
    return data


@dataclass(frozen=True)
class Thresholds:
    """Frozen acceptance / calibration thresholds (BOOK sections 7.4, 8).

    These are software-calibration gates, not claims about real models
    (BOOK section 8). A run manifest freezes its thresholds before
    results are seen (BOOK section 7.4 for tau_pred).
    """

    tau_pred: float = TAU_PRED_DEFAULT  # BOOK 7.4: |delta_hat| >= tau_pred
    blr_epsilon: float = BLR_EPSILON  # BOOK 7.4: BLR denominator + 1e-12
    ood_min_genes: int = 5  # BOOK 7.4: OOD Pearson needs >= 5 valid genes
    exact_oracle_rmse_max: float = 1e-10  # BOOK 8: Exact Oracle RMSE <= 1e-10
    exact_oracle_f1: float = 1.0  # BOOK 8: Exact Oracle F1 = 1
    exact_oracle_fpr: float = 0.0  # BOOK 8: Exact Oracle FPR = 0
    near_oracle_f1_min: float = 0.95  # BOOK 8: near-Oracle F1 >= 0.95
    background_fpr_max: float = 0.05  # BOOK 8: background FPR <= 0.05
    ood_pearson_r_min: float = 0.90  # BOOK 8: additive OOD r >= 0.90
    baseline_only_r2_min: float = 0.90  # BOOK 8: baseline-only raw R2 >= 0.90
    baseline_only_f1_max: float = 0.05  # BOOK 8: baseline-only signal F1 <= 0.05

    def __post_init__(self) -> None:
        _validate_finite("tau_pred", self.tau_pred)
        _require(self.tau_pred > 0, "tau_pred must be > 0")
        _validate_finite("blr_epsilon", self.blr_epsilon)
        _require(self.blr_epsilon > 0, "blr_epsilon must be > 0")
        _require(isinstance(self.ood_min_genes, int) and self.ood_min_genes >= 1,
                 "ood_min_genes must be an int >= 1")
        for name in ("exact_oracle_rmse_max", "exact_oracle_f1", "exact_oracle_fpr",
                     "near_oracle_f1_min", "background_fpr_max", "baseline_only_f1_max"):
            _validate_finite(name, getattr(self, name))
            _require(getattr(self, name) >= 0, f"{name} must be >= 0")
        for name in ("exact_oracle_f1", "exact_oracle_fpr", "near_oracle_f1_min",
                     "background_fpr_max", "baseline_only_f1_max"):
            _require(getattr(self, name) <= 1, f"{name} must be <= 1")
        _validate_finite("ood_pearson_r_min", self.ood_pearson_r_min)
        _require(-1 <= self.ood_pearson_r_min <= 1, "ood_pearson_r_min must be in [-1, 1]")
        _validate_finite("baseline_only_r2_min", self.baseline_only_r2_min)
        _require(self.baseline_only_r2_min <= 1, "baseline_only_r2_min must be <= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau_pred": self.tau_pred,
            "blr_epsilon": self.blr_epsilon,
            "ood_min_genes": self.ood_min_genes,
            "exact_oracle_rmse_max": self.exact_oracle_rmse_max,
            "exact_oracle_f1": self.exact_oracle_f1,
            "exact_oracle_fpr": self.exact_oracle_fpr,
            "near_oracle_f1_min": self.near_oracle_f1_min,
            "background_fpr_max": self.background_fpr_max,
            "ood_pearson_r_min": self.ood_pearson_r_min,
            "baseline_only_r2_min": self.baseline_only_r2_min,
            "baseline_only_f1_max": self.baseline_only_f1_max,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Thresholds":
        _exact_keys(data, cls().to_dict(), "Thresholds")
        return cls(**data)


@dataclass(frozen=True)
class GeneratorConfig:
    """Synthetic generator configuration (BOOK section 7.1 symbols).

    BOOK-frozen values: expression_scale, tau_pred default, seed
    handling via numpy SeedSequence/PCG64 (BOOK 11.1; derivation of
    per-case seeds for the 1000-case gate is ADR-pending, Plan T010).
    Dimension/scale defaults are PROVISIONAL S0 placeholders: BOOK 7.1
    defines mu_g, B (G x K), z, h, Delta, Gamma, epsilon, q but no
    numeric defaults, and section 7.5 defines presets qualitatively.
    T003 must freeze preset parameters by ADR; changing a provisional
    default is not a threshold change.
    """

    preset: Preset = Preset.SPARSE_SIGNAL  # BOOK 7.5.1; default preset is PROVISIONAL
    seed: int = DEFAULT_SEED  # BOOK 10.1 / Plan T003 fixed seed
    expression_scale: str = EXPRESSION_SCALE  # BOOK 7.1; Plan 0.1.4
    tau_pred: float = TAU_PRED_DEFAULT  # BOOK 7.4; frozen into the manifest
    # --- PROVISIONAL dimensions/scales (BOOK 7.1 symbols, no BOOK numbers) ---
    n_genes: int = 200  # G in BOOK 7.1 (PROVISIONAL)
    n_contexts: int = 2  # number of contexts c (PROVISIONAL; sign_flip needs >= 2)
    n_single_perturbations: int = 4  # single perturbations (PROVISIONAL; combos need >= 2, BOOK 7.2)
    n_cells_per_context_condition: int = 50  # cells i per (c, p) (PROVISIONAL)
    n_background_factors: int = 4  # K in B in R^(G x K), BOOK 7.1 (PROVISIONAL)
    signal_sparsity: float = 0.05  # fraction of genes in support S (PROVISIONAL)
    effect_magnitude: float = 1.0  # scale of Delta_{p,g} (PROVISIONAL)
    background_scale: float = 1.0  # scale of B_g^T z (PROVISIONAL)
    context_effect_scale: float = 0.5  # scale of h_{c,g} (PROVISIONAL)
    noise_scale: float = 0.3  # scale of epsilon (PROVISIONAL)
    interaction_sparsity: float = 0.02  # sparsity of Gamma/Omega (PROVISIONAL)
    confounding_strength: float = 0.0  # scale of q_{c,p}, BOOK 7.1 (PROVISIONAL; >0 for context_confounded)

    def __post_init__(self) -> None:
        _require(isinstance(self.preset, Preset), "preset must be a Preset")
        _validate_seed(self.seed)
        _require(self.expression_scale == EXPRESSION_SCALE,
                 f"expression_scale must be {EXPRESSION_SCALE!r} (BOOK 7.1/7.3)")
        _validate_finite("tau_pred", self.tau_pred)
        _require(self.tau_pred > 0, "tau_pred must be > 0")
        for name in ("n_genes", "n_contexts", "n_cells_per_context_condition", "n_background_factors"):
            _require(isinstance(getattr(self, name), int) and getattr(self, name) >= 1,
                     f"{name} must be an int >= 1")
        _require(isinstance(self.n_single_perturbations, int) and self.n_single_perturbations >= 2,
                 "n_single_perturbations must be an int >= 2 (combinations, BOOK 7.2)")
        _validate_finite("signal_sparsity", self.signal_sparsity)
        _require(0 < self.signal_sparsity <= 1, "signal_sparsity must be in (0, 1]")
        _validate_finite("interaction_sparsity", self.interaction_sparsity)
        _require(0 <= self.interaction_sparsity <= 1, "interaction_sparsity must be in [0, 1]")
        for name in ("effect_magnitude", "background_scale", "context_effect_scale",
                     "noise_scale", "confounding_strength"):
            _validate_finite(name, getattr(self, name))
            _require(getattr(self, name) >= 0, f"{name} must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset.value,
            "seed": self.seed,
            "expression_scale": self.expression_scale,
            "tau_pred": self.tau_pred,
            "n_genes": self.n_genes,
            "n_contexts": self.n_contexts,
            "n_single_perturbations": self.n_single_perturbations,
            "n_cells_per_context_condition": self.n_cells_per_context_condition,
            "n_background_factors": self.n_background_factors,
            "signal_sparsity": self.signal_sparsity,
            "effect_magnitude": self.effect_magnitude,
            "background_scale": self.background_scale,
            "context_effect_scale": self.context_effect_scale,
            "noise_scale": self.noise_scale,
            "interaction_sparsity": self.interaction_sparsity,
            "confounding_strength": self.confounding_strength,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GeneratorConfig":
        _exact_keys(data, cls().to_dict(), "GeneratorConfig")
        kwargs = dict(data)
        kwargs["preset"] = Preset(kwargs["preset"])
        return cls(**kwargs)


@dataclass(frozen=True)
class ConditionSpec:
    """One entry of the manifest condition_catalog (BOOK section 9.2).

    Field shape is PROVISIONAL S0 (ADR-pending): the BOOK names the
    catalog and the CTRL / PERT_A / PERT_A+PERT_B examples (9.3) but
    does not enumerate catalog fields. ``components`` lists constituent
    single-perturbation IDs (empty for CTRL; the condition itself for
    SINGLE; >= 2 for COMBINATION, BOOK 7.2).
    """

    condition_id: str
    kind: ConditionKind
    components: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require(isinstance(self.condition_id, str) and bool(self.condition_id),
                 "condition_id must be a non-empty string")
        _require(isinstance(self.kind, ConditionKind), "kind must be a ConditionKind")
        components = tuple(self.components)
        object.__setattr__(self, "components", components)
        _require(all(isinstance(c, str) and c for c in components),
                 "components must be non-empty strings")
        _require(len(set(components)) == len(components), "components must be unique")
        if self.kind is ConditionKind.CONTROL:
            _require(self.condition_id == CONTROL_CONDITION_ID,
                     "CONTROL condition_id must be 'CTRL' (BOOK 9.3)")
            _require(components == (), "CONTROL must have no components")
        elif self.kind is ConditionKind.SINGLE:
            if not components:
                object.__setattr__(self, "components", (self.condition_id,))
            else:
                _require(components == (self.condition_id,),
                         "SINGLE components must be exactly (condition_id,)")
        else:  # COMBINATION
            _require(len(components) >= 2, "COMBINATION needs >= 2 components (BOOK 7.2)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "kind": self.kind.value,
            "components": list(self.components),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConditionSpec":
        _exact_keys(data, ("condition_id", "kind", "components"), "ConditionSpec")
        return cls(
            condition_id=data["condition_id"],
            kind=ConditionKind(data["kind"]),
            components=tuple(data["components"]),
        )


@dataclass(frozen=True)
class TargetSpec:
    """One prediction target: a prediction_targets.csv row (BOOK 9.2:
    ``context_id,condition_id,split``). Split values are PROVISIONAL
    (see SplitKind); T006 owns final split semantics.
    """

    context_id: str
    condition_id: str
    split: SplitKind

    def __post_init__(self) -> None:
        _require(isinstance(self.context_id, str) and bool(self.context_id),
                 "context_id must be a non-empty string")
        _require(isinstance(self.condition_id, str) and bool(self.condition_id),
                 "condition_id must be a non-empty string")
        _require(isinstance(self.split, SplitKind), "split must be a SplitKind")

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "condition_id": self.condition_id,
            "split": self.split.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TargetSpec":
        _exact_keys(data, ("context_id", "condition_id", "split"), "TargetSpec")
        return cls(
            context_id=data["context_id"],
            condition_id=data["condition_id"],
            split=SplitKind(data["split"]),
        )


@dataclass(frozen=True)
class SplitDefinition:
    """Manifest split_definition (BOOK section 9.2 names the field only).

    PROVISIONAL S0 shape (ADR-pending, T006 owns semantics): explicit
    target list plus train/eval condition ID lists. OOD additive vs
    interaction membership is carried by each target's split label
    (BOOK 7.2 keeps the two apart).
    """

    targets: tuple[TargetSpec, ...]
    train_condition_ids: tuple[str, ...] = ()
    eval_condition_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        targets = tuple(self.targets)
        object.__setattr__(self, "targets", targets)
        object.__setattr__(self, "train_condition_ids", tuple(self.train_condition_ids))
        object.__setattr__(self, "eval_condition_ids", tuple(self.eval_condition_ids))
        _require(len(targets) >= 1, "split_definition.targets must be non-empty")
        keys = [(t.context_id, t.condition_id) for t in targets]
        _require(len(set(keys)) == len(keys), "targets must be unique per (context, condition)")

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_condition_ids": list(self.train_condition_ids),
            "eval_condition_ids": list(self.eval_condition_ids),
            "targets": [t.to_dict() for t in self.targets],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SplitDefinition":
        _exact_keys(
            data,
            ("train_condition_ids", "eval_condition_ids", "targets"),
            "SplitDefinition",
        )
        return cls(
            targets=tuple(TargetSpec.from_dict(t) for t in data["targets"]),
            train_condition_ids=tuple(data["train_condition_ids"]),
            eval_condition_ids=tuple(data["eval_condition_ids"]),
        )


@dataclass(frozen=True)
class Manifest:
    """Run manifest, perturbation_split/v1 (BOOK section 9.2 core fields:
    schema_version, run_id, seed, expression_scale, generator_config,
    gene_ids, context_ids, condition_catalog, split_definition,
    thresholds).

    S0 consistency rules (PROVISIONAL where the BOOK is silent): the
    catalog contains exactly one CTRL condition (BOOK 9.3 requires CTRL
    per context); manifest seed equals generator_config.seed and
    thresholds.tau_pred equals generator_config.tau_pred, so the run
    freezes one seed and one tau_pred (BOOK 7.4). Canonical ownership
    of tau_pred (generator_config vs thresholds) is ADR-pending.
    """

    run_id: str
    generator_config: GeneratorConfig
    gene_ids: tuple[str, ...]
    context_ids: tuple[str, ...]
    condition_catalog: tuple[ConditionSpec, ...]
    split_definition: SplitDefinition
    seed: int = DEFAULT_SEED
    expression_scale: str = EXPRESSION_SCALE
    thresholds: Thresholds = field(default_factory=Thresholds)
    # ADR-13/T014-F13: whether held-out interaction combinations are
    # learnable from training structure. Persisted in the manifest
    # (pre-release format addition, ADR-24); False for every current
    # preset.
    learnable_interaction: bool = False
    schema_version: str = SCHEMA_VERSION_MANIFEST

    def __post_init__(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION_MANIFEST,
                 f"schema_version must be {SCHEMA_VERSION_MANIFEST!r}")
        _require(isinstance(self.run_id, str) and bool(self.run_id),
                 "run_id must be a non-empty string")
        _validate_seed(self.seed)
        _require(self.expression_scale == EXPRESSION_SCALE,
                 f"expression_scale must be {EXPRESSION_SCALE!r}")
        _require(self.seed == self.generator_config.seed,
                 "manifest seed must equal generator_config.seed (S0 rule)")
        _require(self.thresholds.tau_pred == self.generator_config.tau_pred,
                 "thresholds.tau_pred must equal generator_config.tau_pred (BOOK 7.4)")
        _require(isinstance(self.learnable_interaction, bool),
                 "learnable_interaction must be a bool (ADR-13)")
        for name in ("gene_ids", "context_ids"):
            ids = tuple(getattr(self, name))
            object.__setattr__(self, name, ids)
            _require(len(ids) >= 1, f"{name} must be non-empty")
            _require(all(isinstance(i, str) and i for i in ids),
                     f"{name} must be non-empty strings")
            _require(len(set(ids)) == len(ids), f"{name} must be unique")
        catalog = tuple(self.condition_catalog)
        object.__setattr__(self, "condition_catalog", catalog)
        _require(len(catalog) >= 1, "condition_catalog must be non-empty")
        cond_ids = [c.condition_id for c in catalog]
        _require(len(set(cond_ids)) == len(cond_ids), "condition IDs must be unique")
        ctrls = [c for c in catalog if c.kind is ConditionKind.CONTROL]
        _require(len(ctrls) == 1 and ctrls[0].condition_id == CONTROL_CONDITION_ID,
                 "condition_catalog must contain exactly one CTRL (BOOK 9.3)")
        known_conds = set(cond_ids)
        known_ctx = set(self.context_ids)
        for target in self.split_definition.targets:
            _require(target.context_id in known_ctx,
                     f"target context {target.context_id!r} not in context_ids")
            _require(target.condition_id in known_conds,
                     f"target condition {target.condition_id!r} not in condition_catalog")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "seed": self.seed,
            "expression_scale": self.expression_scale,
            "generator_config": self.generator_config.to_dict(),
            "gene_ids": list(self.gene_ids),
            "context_ids": list(self.context_ids),
            "condition_catalog": [c.to_dict() for c in self.condition_catalog],
            "split_definition": self.split_definition.to_dict(),
            "thresholds": self.thresholds.to_dict(),
            "learnable_interaction": self.learnable_interaction,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Manifest":
        _exact_keys(
            data,
            (
                "schema_version",
                "run_id",
                "seed",
                "expression_scale",
                "generator_config",
                "gene_ids",
                "context_ids",
                "condition_catalog",
                "split_definition",
                "thresholds",
                "learnable_interaction",
            ),
            "Manifest",
        )
        return cls(
            run_id=data["run_id"],
            generator_config=GeneratorConfig.from_dict(data["generator_config"]),
            gene_ids=tuple(data["gene_ids"]),
            context_ids=tuple(data["context_ids"]),
            condition_catalog=tuple(ConditionSpec.from_dict(c) for c in data["condition_catalog"]),
            split_definition=SplitDefinition.from_dict(data["split_definition"]),
            seed=data["seed"],
            expression_scale=data["expression_scale"],
            thresholds=Thresholds.from_dict(data["thresholds"]),
            learnable_interaction=data["learnable_interaction"],
            schema_version=data["schema_version"],
        )


@dataclass(frozen=True)
class MetricResult:
    """One metric outcome: a finite value iff status is OK (BOOK 7.4:
    UNDEFINED results carry no value and never count as PASS).
    """

    status: MetricStatus
    value: float | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.status, MetricStatus), "status must be a MetricStatus")
        if self.status is MetricStatus.OK:
            _require(self.value is not None, "OK MetricResult requires a value")
            _validate_finite("value", self.value)  # type: ignore[arg-type]
            object.__setattr__(self, "value", float(self.value))  # type: ignore[arg-type]
        else:
            _require(self.value is None, f"{self.status.value} MetricResult must have value None")

    @classmethod
    def ok(cls, value: float) -> "MetricResult":
        return cls(status=MetricStatus.OK, value=value)

    @classmethod
    def undefined(cls) -> "MetricResult":
        return cls(status=MetricStatus.UNDEFINED)

    @classmethod
    def interaction_unidentifiable(cls) -> "MetricResult":
        return cls(status=MetricStatus.INTERACTION_UNIDENTIFIABLE)

    @classmethod
    def invalid_input(cls) -> "MetricResult":
        return cls(status=MetricStatus.INVALID_INPUT)

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "status": self.status.value}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetricResult":
        return cls(status=MetricStatus(data["status"]), value=data.get("value"))


@dataclass(frozen=True)
class ContextConditionMetrics:
    """Metrics for one (context, condition) cell (BOOK 9.4:
    metrics_by_context_condition). Cell status is OK when the cell was
    evaluated; INTERACTION_UNIDENTIFIABLE marks interaction-challenge
    cells whose Omega cannot be inferred (BOOK 7.2); INVALID_INPUT
    marks cells rejected at import (BOOK 9.3).
    """

    context_id: str
    condition_id: str
    metrics: dict[str, MetricResult]
    status: MetricStatus = MetricStatus.OK

    def __post_init__(self) -> None:
        _require(isinstance(self.context_id, str) and bool(self.context_id),
                 "context_id must be a non-empty string")
        _require(isinstance(self.condition_id, str) and bool(self.condition_id),
                 "condition_id must be a non-empty string")
        _require(isinstance(self.status, MetricStatus), "status must be a MetricStatus")
        missing = [n for n in CELL_METRIC_NAMES if n not in self.metrics]
        _require(not missing, f"cell metrics missing required names: {missing}")
        unknown = [n for n in self.metrics
                   if n not in CELL_METRIC_NAMES and n not in CELL_OPTIONAL_METRIC_NAMES]
        _require(not unknown, f"cell metrics contain unknown names: {unknown}")
        _require(all(isinstance(v, MetricResult) for v in self.metrics.values()),
                 "cell metrics values must be MetricResult")

    def to_dict(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "condition_id": self.condition_id,
            "status": self.status.value,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ContextConditionMetrics":
        return cls(
            context_id=data["context_id"],
            condition_id=data["condition_id"],
            metrics={k: MetricResult.from_dict(v) for k, v in data["metrics"].items()},
            status=MetricStatus(data["status"]),
        )


@dataclass(frozen=True)
class AggregateMetrics:
    """Run-level aggregate metrics (BOOK 9.4 aggregate_metrics; names
    include the BOOK 10.3 illustrative keys raw_expression_r2,
    signal_f1, background_fpr, ood_additive_pearson_r). Aggregation
    method across cells is ADR-pending (module docstring); defaults
    are UNDEFINED so an uncomputed aggregate can never read as 0/PASS.
    """

    raw_expression_r2: MetricResult = field(default_factory=MetricResult.undefined)
    signal_precision: MetricResult = field(default_factory=MetricResult.undefined)
    signal_recall: MetricResult = field(default_factory=MetricResult.undefined)
    signal_f1: MetricResult = field(default_factory=MetricResult.undefined)
    background_fpr: MetricResult = field(default_factory=MetricResult.undefined)
    background_leakage_ratio: MetricResult = field(default_factory=MetricResult.undefined)
    delta_rmse: MetricResult = field(default_factory=MetricResult.undefined)
    sign_accuracy: MetricResult = field(default_factory=MetricResult.undefined)
    ood_additive_pearson_r: MetricResult = field(default_factory=MetricResult.undefined)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name).to_dict() for name in AGGREGATE_METRIC_NAMES}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AggregateMetrics":
        return cls(**{name: MetricResult.from_dict(data[name])
                      for name in AGGREGATE_METRIC_NAMES if name in data})


@dataclass(frozen=True)
class Report:
    """Evaluation report, perturbationsplit.report/v1 (BOOK 9.4:
    schema_version, run_id, seed, model_label, input_sha256,
    thresholds, split_summary, metrics_by_context_condition,
    aggregate_metrics, failure_flags, warnings, limitations, plus
    explicit UNDEFINED / INTERACTION_UNIDENTIFIABLE / INVALID_INPUT
    status expression).

    S0 encodings (PROVISIONAL, ADR-pending): top-level ``status`` is
    the run-level status; each metric is a {value, status} object so
    UNDEFINED cannot be confused with 0 (BOOK 10.3 shows bare numbers
    in an explicitly illustrative fragment only). ``input_sha256`` is
    the SHA-256 of the predictions.csv bytes (BOOK 9.4 names the field
    without fixing the hashed scope). INVALID_INPUT reports must carry
    at least one warning explaining the rejection (BOOK 9.3
    fail-closed). split_summary shape is S0-provisional.
    """

    run_id: str
    seed: int
    model_label: str
    input_sha256: str
    thresholds: Thresholds
    split_summary: dict[str, int]
    metrics_by_context_condition: tuple[ContextConditionMetrics, ...]
    aggregate_metrics: AggregateMetrics
    # ADR-23 (T014/F4): optional macro aggregates + OOD defined
    # counts; None for pre-amendment reports.
    aggregate_metrics_macro: AggregateMetrics | None = None
    ood_defined_counts: dict[str, int] | None = None
    status: MetricStatus = MetricStatus.OK
    failure_flags: tuple[FailureFlag, ...] = ()
    warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = (
        "Synthetic-data-only audit: results do not establish real biological validity (BOOK 13).",
    )
    schema_version: str = SCHEMA_VERSION_REPORT

    def __post_init__(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION_REPORT,
                 f"schema_version must be {SCHEMA_VERSION_REPORT!r}")
        _require(isinstance(self.run_id, str) and bool(self.run_id),
                 "run_id must be a non-empty string")
        _validate_seed(self.seed)
        _require(isinstance(self.model_label, str) and bool(self.model_label),
                 "model_label must be a non-empty string")
        _require(isinstance(self.input_sha256, str) and bool(_SHA256_RE.match(self.input_sha256)),
                 "input_sha256 must be 64 lowercase hex chars")
        _require(isinstance(self.status, MetricStatus), "status must be a MetricStatus")
        if self.ood_defined_counts is not None:
            _require(
                set(self.ood_defined_counts) == {"n_defined", "n_total"},
                "ood_defined_counts must have exactly n_defined/n_total (ADR-23)",
            )
            for key, val in self.ood_defined_counts.items():
                _require(
                    isinstance(val, int) and not isinstance(val, bool) and val >= 0,
                    f"ood_defined_counts[{key!r}] must be an int >= 0",
                )
        _require(isinstance(self.split_summary, dict), "split_summary must be a dict")
        _require("n_targets" in self.split_summary, "split_summary requires n_targets (S0 shape)")
        for key, val in self.split_summary.items():
            _require(isinstance(val, int) and not isinstance(val, bool) and val >= 0,
                     f"split_summary[{key!r}] must be an int >= 0")
        cells = tuple(self.metrics_by_context_condition)
        object.__setattr__(self, "metrics_by_context_condition", cells)
        if self.status is MetricStatus.OK:
            _require(len(cells) >= 1, "OK report requires >= 1 evaluated cell")
        if self.status is MetricStatus.INVALID_INPUT:
            _require(len(self.warnings) >= 1,
                     "INVALID_INPUT report requires >= 1 warning (BOOK 9.3 fail-closed)")
        flags = tuple(self.failure_flags)
        object.__setattr__(self, "failure_flags", flags)
        _require(all(isinstance(f, FailureFlag) for f in flags),
                 "failure_flags must be FailureFlag values")
        _require(len(set(flags)) == len(flags), "failure_flags must be unique")
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "limitations", tuple(self.limitations))
        _require(len(self.limitations) >= 1, "report requires >= 1 limitation (BOOK 9.4/13)")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "seed": self.seed,
            "model_label": self.model_label,
            "input_sha256": self.input_sha256,
            "status": self.status.value,
            "thresholds": self.thresholds.to_dict(),
            "split_summary": dict(self.split_summary),
            "metrics_by_context_condition": [c.to_dict() for c in self.metrics_by_context_condition],
            "aggregate_metrics": self.aggregate_metrics.to_dict(),
            "failure_flags": [f.value for f in self.failure_flags],
            "warnings": list(self.warnings),
            "limitations": list(self.limitations),
        }
        if self.aggregate_metrics_macro is not None:
            out["aggregate_metrics_macro"] = self.aggregate_metrics_macro.to_dict()
        if self.ood_defined_counts is not None:
            out["ood_defined_counts"] = dict(self.ood_defined_counts)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Report":
        return cls(
            run_id=data["run_id"],
            seed=data["seed"],
            model_label=data["model_label"],
            input_sha256=data["input_sha256"],
            thresholds=Thresholds.from_dict(data["thresholds"]),
            split_summary=dict(data["split_summary"]),
            metrics_by_context_condition=tuple(
                ContextConditionMetrics.from_dict(c) for c in data["metrics_by_context_condition"]
            ),
            aggregate_metrics=AggregateMetrics.from_dict(data["aggregate_metrics"]),
            aggregate_metrics_macro=(
                AggregateMetrics.from_dict(data["aggregate_metrics_macro"])
                if "aggregate_metrics_macro" in data
                else None
            ),
            ood_defined_counts=(
                dict(data["ood_defined_counts"]) if "ood_defined_counts" in data else None
            ),
            status=MetricStatus(data["status"]),
            failure_flags=tuple(FailureFlag(f) for f in data.get("failure_flags", ())),
            warnings=tuple(data.get("warnings", ())),
            limitations=tuple(data.get("limitations", ())),
            schema_version=data["schema_version"],
        )
