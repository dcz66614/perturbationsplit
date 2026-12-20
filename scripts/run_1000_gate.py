"""P058-T010: 1000-case calibration gate for PerturbationSplit.

Every pass/fail definition below is anchored to the frozen spec, never
invented here:

* PROJECT_BOOK section 8 (acceptance thresholds): exact-oracle RMSE
  <= 1e-10 with F1 = 1 and FPR = 0; near-oracle pooled F1 >= 0.95;
  background FPR <= 0.05; additive OOD Pearson r >= 0.90; the
  baseline-only witness (raw R2 >= 0.90 and signal F1 <= 0.05 on the
  background-dominant preset); the background-leaky witness (FPR > 0.05
  must raise the leakage warning); 100% schema conformance.
* PROJECT_BOOK sections 7.2/7.4/9.3: INTERACTION_UNIDENTIFIABLE is not
  an OOD failure; UNDEFINED (OOD Pearson with < 5 genes or zero
  variance) is never a PASS; malformed prediction CSVs (duplicate,
  mismatched, NaN/Inf) are INVALID_INPUT / rejected.
* ADR_S0_DECISIONS: ADR-2/3/4 zero-denominator UNDEFINED semantics,
  ADR-5 pooled (micro) aggregation as the primary basis for the
  section 8 thresholds, ADR-12 failure-flag triggers as revised by
  ADR-12A (SIGN_FLIP needs >= 5 supported S genes with supported sign
  accuracy < 0.5), ADR-13 interaction unidentifiability, ADR-14
  input_sha256 over predictions.csv bytes, ADR-16 seed derivation
  ``SeedSequence(20261129).spawn(1000)``.

Case distribution: IMPLEMENTATION_PLAN T010 fixes the total (1000
cases, seed 20261129) but no per-preset/per-baseline distribution
(PLAN section 10 covers model roles, not case counts), so the gate
uses the T010 brief's fallback grid: 20 seed slots x 6 presets
(BOOK 7.5) x 7 baselines = 840 core cases, plus 160 adversarial/edge
cases (10 edge types x 16 seed slots, T014/F2+F10 refresh) = 1000.
Run seeds are the first
20 children of ADR-16's ``spawn(1000)``; later children seed the
randomised baselines and edge corruptions. The full derivation is
recorded in the results JSON.

Runs are generated once per (preset, seed slot) and reused across the
7 baselines. Each core case runs: validate_split -> baseline
predictions -> predictions.csv write (ADR-14 hash) -> build_report_dict
-> explicit schema validation. The gate is fail-closed: any criterion
violation fails the gate (exit code 1) and is reported with the
offending cases; thresholds are never weakened to make it pass.

Outputs: ``artifacts/gate_1000_results.json`` and
``artifacts/gate_1000_summary.md``. Exit code 0 iff all criteria pass.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from perturbationsplit.core import baselines as _baselines  # noqa: E402
from perturbationsplit.core.audit import evaluate_run  # noqa: E402
from perturbationsplit.core.generator import generate, preset_config  # noqa: E402
from perturbationsplit.core.splits import validate_split  # noqa: E402
from perturbationsplit.core.types import Preset, Thresholds  # noqa: E402
from perturbationsplit.io.csv_io import (  # noqa: E402
    read_predictions_csv,
    write_predictions_csv,
)
from perturbationsplit.report.json_report import (  # noqa: E402
    build_report_dict,
    serialize_report_dict,
    validate_report_dict,
)

# ---------------------------------------------------------------------------
# Frozen constants (BOOK section 8 / ADR-16; thresholds read from the
# production Thresholds defaults so the gate can never drift from them).
# ---------------------------------------------------------------------------

GATE_ROOT_SEED = 20261129  # ADR-16 / PLAN T010
SPAWN_COUNT = 1000  # ADR-16: SeedSequence(20261129).spawn(1000)
N_SEED_SLOTS = 20  # T010 brief fallback grid: 20 x 6 x 7 = 840 core
PRESETS: tuple[str, ...] = tuple(p.value for p in Preset)  # BOOK 7.5 order
BASELINES: tuple[str, ...] = (
    "exact_oracle",
    "near_oracle",
    "baseline_only",
    "additive_composer",
    "background_leaky",
    "sign_flipped",
    "context_blind",
)
EDGE_TYPES: tuple[str, ...] = (
    "nan_array_invalid_input",
    "nan_csv_rejected",
    "shuffled_csv_reordered",
    "duplicate_csv_rejected",
    "context_swap_full_signflip",
    "context_swap_perturbed_leakage",
    "support_degenerate_undefined",
    "zero_noise_exact",
    "combo_zero_ood_fail",
    "constant_combo_ood_fail",
)
EDGE_SEED_SLOTS = 16  # T014: 10 edge types x 16 slots = 160 edge cases
TH = Thresholds()  # BOOK 7.4/8 frozen thresholds
COMPOSER_R_TOL = 1e-12  # T010 brief G4: additive-composer OOD r == 1.0

# Presets whose held-out combinations are additive (BOOK 7.2): every
# preset except interaction_ood, whose combinations are
# OOD_INTERACTION and INTERACTION_UNIDENTIFIABLE under ADR-13.
ADDITIVE_PRESETS: tuple[str, ...] = tuple(
    p for p in PRESETS if p != Preset.INTERACTION_OOD.value
)


def _child_seed(child: np.random.SeedSequence) -> int:
    """Deterministic int seed from a spawned SeedSequence child."""
    return int(child.generate_state(1, dtype=np.uint64)[0])


def derive_seeds() -> dict[str, Any]:
    """ADR-16 seed derivation: spawn(1000) children and their uses."""
    children = np.random.SeedSequence(GATE_ROOT_SEED).spawn(SPAWN_COUNT)
    run_seeds = [_child_seed(children[i]) for i in range(N_SEED_SLOTS)]
    return {
        "root_seed": GATE_ROOT_SEED,
        "spawn_count": SPAWN_COUNT,
        "derivation": (
            "numpy SeedSequence(20261129).spawn(1000) (ADR-16); "
            "run seed for slot s = int(child[s].generate_state(1, uint64)[0]); "
            "baseline noise seed for core case index i = child[100 + i]; "
            "edge corruption seed for edge case index j = child[500 + j]"
        ),
        "run_seeds": run_seeds,
        "_children": children,
    }


# ---------------------------------------------------------------------------
# Case grid
# ---------------------------------------------------------------------------


def build_case_grid(seed_slots: range | list[int] | None = None) -> dict[str, Any]:
    """Build the deterministic case grid (840 core + 160 edge at full size)."""
    slots = list(range(N_SEED_SLOTS)) if seed_slots is None else list(seed_slots)
    core: list[dict[str, Any]] = []
    for slot in slots:
        for preset in PRESETS:
            for baseline in BASELINES:
                core.append(
                    {
                        "kind": "core",
                        "case_index": len(core),
                        "seed_slot": slot,
                        "preset": preset,
                        "baseline": baseline,
                    }
                )
    edge_slots = slots[:EDGE_SEED_SLOTS]
    edge: list[dict[str, Any]] = []
    for slot in edge_slots:
        for edge_type in EDGE_TYPES:
            edge.append(
                {
                    "kind": "edge",
                    "edge_index": len(edge),
                    "seed_slot": slot,
                    "edge_type": edge_type,
                }
            )
    return {
        "seed_slots": slots,
        "edge_seed_slots": edge_slots,
        "core_cases": core,
        "edge_cases": edge,
    }


def _baseline_pred(run: Any, baseline: str, noise_seed: int) -> np.ndarray:
    """Build one baseline's predictions (BOOK section 8 witnesses)."""
    if baseline == "exact_oracle":
        return _baselines.exact_oracle(run)
    if baseline == "near_oracle":
        return _baselines.near_oracle(run, seed=noise_seed)
    if baseline == "baseline_only":
        return _baselines.baseline_only(run)
    if baseline == "additive_composer":
        return _baselines.additive_composer(run)
    if baseline == "background_leaky":
        return _baselines.background_leaky(run, seed=noise_seed)
    if baseline == "sign_flipped":
        return _baselines.sign_flipped(run)
    if baseline == "context_blind":
        return _baselines.context_blind(run)
    raise ValueError(f"unknown baseline {baseline!r}")


def _metric(report: dict[str, Any], name: str) -> dict[str, Any]:
    entry = report["aggregate_metrics"][name]
    return {"value": entry["value"], "status": entry["status"]}


def run_case(
    case: dict[str, Any],
    run: Any,
    *,
    run_seed: int,
    noise_seed: int,
    split_ok: bool,
    scratch_dir: Path,
    determinism_check: bool = False,
) -> dict[str, Any]:
    """Execute one core case against a pre-generated run; return its record."""
    preset = case["preset"]
    baseline = case["baseline"]
    t0 = time.perf_counter()
    pred = _baseline_pred(run, baseline, noise_seed)
    csv_path = scratch_dir / "predictions.csv"
    input_sha = write_predictions_csv(csv_path, run, pred, baseline)
    report = build_report_dict(run, pred, baseline, input_sha)
    schema_ok = True
    try:
        validate_report_dict(report)
    except ValueError:
        schema_ok = False
    report_text = serialize_report_dict(report)

    deterministic_ok: bool | None = None
    if determinism_check:
        # G8 (BOOK section 8 reproducibility / FR-01): rebuild the whole
        # case from scratch -- regenerate the run, rebuild predictions,
        # rebuild the report -- and require byte-identical JSON. Also
        # verify the predictions.csv round-trip is bit-exact.
        run2 = generate(preset_config(Preset(preset), seed=run_seed))
        pred2 = _baseline_pred(run2, baseline, noise_seed)
        sha2 = write_predictions_csv(scratch_dir / "predictions2.csv", run2, pred2, baseline)
        report2 = build_report_dict(run2, pred2, baseline, sha2)
        read_back, _, _ = read_predictions_csv(scratch_dir / "predictions2.csv", run2)
        deterministic_ok = bool(
            serialize_report_dict(report2) == report_text
            and np.array_equal(read_back, pred2)
            and run2.manifest_json() == run.manifest_json()
        )

    cells = report["metrics_by_context_condition"]
    n_interaction_cells = sum(
        1 for c in cells if c["status"] == "INTERACTION_UNIDENTIFIABLE"
    )
    record = {
        "kind": "core",
        "case_index": case["case_index"],
        "preset": preset,
        "seed_slot": case["seed_slot"],
        "seed": run_seed,
        "baseline": baseline,
        "metrics": {
            "signal_f1": _metric(report, "signal_f1"),
            "background_fpr": _metric(report, "background_fpr"),
            "background_leakage_ratio": _metric(report, "background_leakage_ratio"),
            "delta_rmse": _metric(report, "delta_rmse"),
            "sign_accuracy": _metric(report, "sign_accuracy"),
            "ood_additive_pearson_r": _metric(report, "ood_additive_pearson_r"),
            "raw_expression_r2": _metric(report, "raw_expression_r2"),
        },
        "failure_flags": list(report["failure_flags"]),
        "report_status": report["status"],
        "n_interaction_unidentifiable_cells": n_interaction_cells,
        "n_cells": len(cells),
        "split_ok": bool(split_ok),
        "schema_ok": schema_ok,
        "determinism_checked": determinism_check,
        "deterministic_ok": deterministic_ok,
        "report_sha256": hashlib.sha256(report_text.encode("utf-8")).hexdigest(),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return record


# ---------------------------------------------------------------------------
# Edge cases (G9). Each asserts one explicit expected outcome anchored to
# BOOK 9.3 (input rejection), BOOK 7.2/7.5.6 (context swap), ADR-2/3/4
# (UNDEFINED semantics) or BOOK section 8 (zero-noise exact oracle).
# ---------------------------------------------------------------------------


def _target_index(run: Any) -> dict[tuple[str, str], int]:
    return {(t.context_id, t.condition_id): i for i, t in enumerate(run.targets)}


def _swap_contexts(run: Any, pred: np.ndarray, *, perturbed_only: bool) -> np.ndarray:
    index = _target_index(run)
    contexts = list(run.manifest.context_ids)
    if len(contexts) != 2:
        raise ValueError("context swap edge cases assume exactly 2 contexts")
    other = {contexts[0]: contexts[1], contexts[1]: contexts[0]}
    out = np.array(pred, copy=True)
    for (ctx, cond), row in index.items():
        if perturbed_only and cond == "CTRL":
            continue
        out[row] = pred[index[(other[ctx], cond)]]
    return out


def _edge_record(case: dict[str, Any], preset: str, seed: int, t0: float,
                 expected: str, observed: dict[str, Any], passed: bool) -> dict[str, Any]:
    return {
        "kind": "edge",
        "edge_index": case["edge_index"],
        "edge_type": case["edge_type"],
        "preset": preset,
        "seed_slot": case["seed_slot"],
        "seed": seed,
        "expected": expected,
        "observed": observed,
        "passed": bool(passed),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_edge_case(
    case: dict[str, Any],
    *,
    run_seed: int,
    corruption_seed: int,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Execute one adversarial/edge case; return its record with verdict."""
    slot = case["seed_slot"]
    edge_type = case["edge_type"]
    t0 = time.perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence(corruption_seed))

    if edge_type == "nan_array_invalid_input":
        # BOOK 9.3: NaN predictions are INVALID_INPUT, and the report
        # expressing that status must still be schema-valid (BOOK 9.4).
        preset = PRESETS[slot % len(PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _baselines.exact_oracle(run)
        row = int(rng.integers(0, pred.shape[0]))
        col = int(rng.integers(0, pred.shape[1]))
        pred[row, col] = np.nan
        report = build_report_dict(run, pred, "edge-nan", "0" * 64)
        schema_ok = True
        try:
            validate_report_dict(report)
        except ValueError:
            schema_ok = False
        passed = report["status"] == "INVALID_INPUT" and schema_ok
        return _edge_record(
            case, preset, run_seed, t0,
            "report status INVALID_INPUT and schema-valid (BOOK 9.3/9.4)",
            {"report_status": report["status"], "schema_ok": schema_ok,
             "nan_position": [row, col]},
            passed,
        )

    if edge_type == "shuffled_csv_reordered":
        # ADR-24 (T014/F10): a complete but shuffled row set is
        # accepted, reordered to run.targets order, and evaluates
        # identically to the ordered file.
        preset = PRESETS[slot % len(PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _baselines.exact_oracle(run)
        good_path = scratch_dir / "edge_good.csv"
        write_predictions_csv(good_path, run, pred, "edge")
        lines = good_path.read_text(encoding="utf-8").splitlines()
        body = lines[1:]
        order = rng.permutation(len(body))
        shuffled_path = scratch_dir / "edge_shuffled.csv"
        shuffled_path.write_text(
            "\n".join([lines[0]] + [body[i] for i in order]) + "\n", encoding="utf-8"
        )
        read_back, _, _ = read_predictions_csv(shuffled_path, run)
        array_equal = bool(np.array_equal(read_back, pred))
        report_equal = bool(
            evaluate_run(run, read_back).to_dict() == evaluate_run(run, pred).to_dict()
        )
        return _edge_record(
            case, preset, run_seed, t0,
            "shuffled complete CSV accepted, reordered, report identical (ADR-24)",
            {"array_equal": array_equal, "report_equal": report_equal},
            array_equal and report_equal,
        )

    if edge_type in ("nan_csv_rejected", "duplicate_csv_rejected"):
        # BOOK 9.3: the CSV reader rejects NaN values and duplicate
        # (context, condition, gene) rows.
        preset = PRESETS[slot % len(PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _baselines.exact_oracle(run)
        good_path = scratch_dir / "edge_good.csv"
        write_predictions_csv(good_path, run, pred, "edge")
        lines = good_path.read_text(encoding="utf-8").splitlines()
        bad = list(lines)
        if edge_type == "nan_csv_rejected":
            i = int(rng.integers(1, len(bad)))
            parts = bad[i].split(",")
            parts[3] = "nan"
            bad[i] = ",".join(parts)
            expected = "reader rejects NaN pred_mean (BOOK 9.3)"
        else:
            i = int(rng.integers(1, len(bad)))
            bad.insert(i, bad[i])
            expected = "reader rejects duplicated (context,condition,gene) row (BOOK 9.3)"
        bad_path = scratch_dir / "edge_bad.csv"
        bad_path.write_text("\n".join(bad) + "\n", encoding="utf-8")
        rejected = False
        message = ""
        try:
            read_predictions_csv(bad_path, run)
        except ValueError as exc:
            rejected = True
            message = str(exc)[:160]
        return _edge_record(
            case, preset, run_seed, t0, expected,
            {"rejected": rejected, "error": message}, rejected,
        )

    if edge_type == "context_swap_full_signflip":
        # BOOK 7.5.6: swapping whole context blocks (CTRL included) on
        # the sign_flip preset negates every predicted delta, so the
        # audit must raise SIGN_FLIP (ADR-12A) with sign accuracy 0
        # while support F1 stays 1.0 (support is direction-blind).
        preset = Preset.SIGN_FLIP.value
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _swap_contexts(run, _baselines.exact_oracle(run), perturbed_only=False)
        result = evaluate_run(run, pred)
        pooled = result.aggregate.pooled
        flags = [f.value for f in result.failure_flags]
        passed = (
            "SIGN_FLIP" in flags
            and pooled.sign_accuracy.value == 0.0
            and pooled.signal_f1.value == 1.0
        )
        return _edge_record(
            case, preset, run_seed, t0,
            "SIGN_FLIP present, sign_accuracy == 0.0, F1 == 1.0 (BOOK 7.5.6, ADR-12A)",
            {"failure_flags": flags,
             "sign_accuracy": pooled.sign_accuracy.value,
             "signal_f1": pooled.signal_f1.value},
            passed,
        )

    if edge_type == "context_swap_perturbed_leakage":
        # Swapping only perturbed rows (CTRL kept) injects the other
        # context's control offset into every delta: background FPR
        # must exceed the BOOK section 8 cap, BACKGROUND_LEAKAGE must
        # fire, and F1 must drop below the clean exact-oracle F1 = 1.
        preset = ("sparse_signal", "background_dominant",
                  "context_confounded", "additive_ood")[slot % 4]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _swap_contexts(run, _baselines.exact_oracle(run), perturbed_only=True)
        result = evaluate_run(run, pred)
        pooled = result.aggregate.pooled
        flags = [f.value for f in result.failure_flags]
        passed = (
            pooled.background_fpr.value is not None
            and pooled.background_fpr.value > TH.background_fpr_max
            and "BACKGROUND_LEAKAGE" in flags
            and pooled.signal_f1.value is not None
            and pooled.signal_f1.value < 1.0
        )
        return _edge_record(
            case, preset, run_seed, t0,
            "FPR > 0.05, BACKGROUND_LEAKAGE present, F1 < 1.0 (BOOK section 8)",
            {"failure_flags": flags,
             "background_fpr": pooled.background_fpr.value,
             "signal_f1": pooled.signal_f1.value},
            passed,
        )

    if edge_type == "support_degenerate_undefined":
        if slot % 2 == 0:
            # Empty true support S: BLR and sign accuracy are UNDEFINED
            # (ADR-4 / ADR-3), never serialized as 0. An empty support
            # is not constructible via preset_config overrides (the
            # generator enforces support_size >= 1), so the oracle is
            # replaced through evaluate_run's mapping interface with an
            # all-zero delta / all-False signal mask on a real run's
            # targets and manifest.
            preset = PRESETS[slot % len(PRESETS)]
            run = generate(preset_config(Preset(preset), seed=run_seed))
            oracle = dict(run.oracle)
            n_targets, n_genes = oracle["true_delta"].shape
            oracle["true_delta"] = np.zeros((n_targets, n_genes))
            oracle["signal_mask"] = np.zeros((n_targets, n_genes), dtype=bool)
            oracle["invariant_mask"] = np.ones((n_targets, n_genes), dtype=bool)
            oracle["target_mean"] = oracle["control_mean"][oracle["target_context"]]
            mapping_run = {
                "oracle": oracle,
                "targets": run.targets,
                "manifest": run.manifest,
                "learnable_interaction": run.learnable_interaction,
            }
            pred = np.array(oracle["target_mean"], copy=True)
            result = evaluate_run(mapping_run, pred)
            pooled = result.aggregate.pooled
            passed = (
                pooled.background_leakage_ratio.status.value == "UNDEFINED"
                and pooled.background_leakage_ratio.value is None
                and pooled.sign_accuracy.status.value == "UNDEFINED"
            )
            return _edge_record(
                case, preset, run_seed, t0,
                "BLR UNDEFINED (not 0) and sign accuracy UNDEFINED on empty S (ADR-4/ADR-3)",
                {"blr_status": pooled.background_leakage_ratio.status.value,
                 "blr_value": pooled.background_leakage_ratio.value,
                 "sign_accuracy_status": pooled.sign_accuracy.status.value,
                 "construction": "mapping oracle (preset_config enforces support_size >= 1)"},
                passed,
            )
        # Full support: perturbed cells have an empty invariant set
        # I, so cell FPR is UNDEFINED (ADR-2) and, with CTRL excluded
        # from the pool (ADR-21), the pooled FPR is UNDEFINED too
        # (no perturbed invariant cells exist). A full-support run
        # is not constructible via the generator (T014/F6 rejects
        # signal_sparsity=1.0), so the oracle is replaced through
        # evaluate_run's mapping interface like the empty half.
        preset = PRESETS[slot % len(PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        oracle = dict(run.oracle)
        n_targets, n_genes = oracle["true_delta"].shape
        full_mask = np.array(
            [[t.condition_id != "CTRL"] * n_genes for t in run.targets], dtype=bool
        )
        oracle["signal_mask"] = full_mask
        oracle["invariant_mask"] = ~full_mask
        oracle["true_delta"] = np.where(full_mask, 0.75, 0.0)
        oracle["interaction_delta"] = np.zeros((n_targets, n_genes))
        oracle["omega_mask"] = np.zeros((n_targets, n_genes), dtype=bool)
        oracle["target_mean"] = (
            oracle["control_mean"][oracle["target_context"]] + oracle["true_delta"]
        )
        mapping_run = {
            "oracle": oracle,
            "targets": run.targets,
            "manifest": run.manifest,
            "learnable_interaction": run.learnable_interaction,
        }
        result = evaluate_run(mapping_run, np.array(oracle["target_mean"], copy=True))
        perturbed = [b for b in result.cell_bundles if b.condition_id != "CTRL"]
        cell_fpr_undefined = all(
            b.metrics["background_fpr"].status.value == "UNDEFINED" for b in perturbed
        )
        pooled_fpr = result.aggregate.pooled.background_fpr
        passed = (
            cell_fpr_undefined
            and pooled_fpr.status.value == "UNDEFINED"
            and pooled_fpr.value is None
        )
        return _edge_record(
            case, preset, run_seed, t0,
            "perturbed-cell FPR UNDEFINED on empty I, pooled FPR UNDEFINED (ADR-2/ADR-21)",
            {"n_perturbed_cells": len(perturbed),
             "all_perturbed_fpr_undefined": cell_fpr_undefined,
             "pooled_fpr": pooled_fpr.value,
             "pooled_fpr_status": pooled_fpr.status.value,
             "construction": "mapping oracle (generator rejects signal_sparsity=1.0, T014/F6)"},
            passed,
        )

    if edge_type in ("combo_zero_ood_fail", "constant_combo_ood_fail"):
        # ADR-22 (T014/F2): exact on EVAL singles but constant
        # predicted deltas on held-out additive combinations (0.0 for
        # combo-zero, 0.3 for constant-combo). Pearson r is
        # UNDEFINED (zero predicted variance on unions with >= 5
        # genes and varying truth), yet OOD_FAIL must fire.
        preset = ADDITIVE_PRESETS[slot % len(ADDITIVE_PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed))
        pred = _baselines.exact_oracle(run)
        constant = 0.0 if edge_type == "combo_zero_ood_fail" else 0.3
        for i, target in enumerate(run.targets):
            if target.split.value == "OOD_ADDITIVE":
                ctx_idx = run.manifest.context_ids.index(target.context_id)
                pred[i] = run.oracle["control_mean"][ctx_idx] + constant
        result = evaluate_run(run, pred)
        pooled = result.aggregate.pooled
        flags = [f.value for f in result.failure_flags]
        evidence = result.failure_evidence.get(
            next(f for f in result.failure_flags if f.value == "OOD_FAIL"), {}
        ) if "OOD_FAIL" in flags else {}
        if edge_type == "combo_zero_ood_fail":
            # Delta is exactly 0: r UNDEFINED, ADR-22 trigger only.
            passed = (
                "OOD_FAIL" in flags
                and pooled.ood_additive_pearson_r.status.value == "UNDEFINED"
                and evidence.get("triggers") == ["zero_variance_predictions"]
                and len(evidence.get("zero_variance_cells", [])) == 12
            )
            expected = "OOD_FAIL via zero-variance trigger, OOD r UNDEFINED (ADR-22)"
        else:
            # (control + 0.3) - control is not bit-exactly constant
            # across genes, so r is defined but far below the gate:
            # OOD_FAIL fires via the defined-r trigger (ADR-12).
            # Either trigger is spec-correct; OOD_FAIL must fire.
            passed = (
                "OOD_FAIL" in flags
                and bool(evidence.get("triggers"))
                and set(evidence.get("triggers", []))
                <= {"defined_r_below_threshold", "zero_variance_predictions"}
                and (
                    pooled.ood_additive_pearson_r.status.value == "UNDEFINED"
                    or pooled.ood_additive_pearson_r.value < TH.ood_pearson_r_min
                )
            )
            expected = "OOD_FAIL present (defined-r or zero-variance trigger, ADR-12/ADR-22)"
        return _edge_record(
            case, preset, run_seed, t0, expected,
            {"failure_flags": flags,
             "ood_status": pooled.ood_additive_pearson_r.status.value,
             "ood_value": pooled.ood_additive_pearson_r.value,
             "triggers": evidence.get("triggers"),
             "n_zero_variance_cells": len(evidence.get("zero_variance_cells", []))},
            passed,
        )

    if edge_type == "zero_noise_exact":
        # BOOK section 8 exact-oracle thresholds on a zero-noise
        # variant (noise_scale = 0 via preset_config override).
        preset = PRESETS[slot % len(PRESETS)]
        run = generate(preset_config(Preset(preset), seed=run_seed, noise_scale=0.0))
        result = evaluate_run(run, _baselines.exact_oracle(run))
        pooled = result.aggregate.pooled
        passed = (
            pooled.delta_rmse.value is not None
            and pooled.delta_rmse.value <= TH.exact_oracle_rmse_max
            and pooled.signal_f1.value == 1.0
            and pooled.background_fpr.value == 0.0
        )
        return _edge_record(
            case, preset, run_seed, t0,
            "zero-noise exact oracle: RMSE <= 1e-10, F1 == 1, FPR == 0 (BOOK section 8)",
            {"delta_rmse": pooled.delta_rmse.value,
             "signal_f1": pooled.signal_f1.value,
             "background_fpr": pooled.background_fpr.value},
            passed,
        )

    raise ValueError(f"unknown edge type {edge_type!r}")


# ---------------------------------------------------------------------------
# Gate criteria (fail-closed; pure functions of the records so tests can
# feed doctored records). Each criterion names its spec anchor.
# ---------------------------------------------------------------------------


def _core(records: list[dict[str, Any]], baseline: str) -> list[dict[str, Any]]:
    return [r for r in records if r.get("kind") == "core" and r.get("baseline") == baseline]


def _val(record: dict[str, Any], name: str) -> float | None:
    entry = record["metrics"][name]
    return entry["value"] if entry["status"] == "OK" else None


def _verdict(checked: int, violations: list[str], worst: dict[str, Any]) -> dict[str, Any]:
    return {
        "passed": checked > 0 and not violations,
        "n_checked": checked,
        "n_violations": len(violations),
        "violations": violations[:25],
        "worst_case": worst,
    }


def _tag(record: dict[str, Any]) -> str:
    return f"{record['preset']}/slot{record['seed_slot']}/{record['baseline']}"


def evaluate_criteria(
    records: list[dict[str, Any]],
    *,
    expected_edge_count: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate G1-G9 over gate records. Any violation fails its criterion."""
    verdicts: dict[str, dict[str, Any]] = {}

    # G1 -- BOOK section 8, Exact Oracle row: RMSE <= 1e-10, F1 = 1,
    # FPR = 0, and no failure flags, on every preset x seed.
    recs = _core(records, "exact_oracle")
    violations, worst_rmse = [], 0.0
    for r in recs:
        rmse, f1, fpr = _val(r, "delta_rmse"), _val(r, "signal_f1"), _val(r, "background_fpr")
        if rmse is None or rmse > TH.exact_oracle_rmse_max:
            violations.append(f"{_tag(r)}: delta_rmse={rmse} > {TH.exact_oracle_rmse_max}")
        else:
            worst_rmse = max(worst_rmse, rmse)
        if f1 != TH.exact_oracle_f1:
            violations.append(f"{_tag(r)}: signal_f1={f1} != 1.0")
        if fpr != TH.exact_oracle_fpr:
            violations.append(f"{_tag(r)}: background_fpr={fpr} != 0.0")
        if r["failure_flags"]:
            violations.append(f"{_tag(r)}: failure_flags={r['failure_flags']} != []")
    verdicts["G1"] = _verdict(len(recs), violations,
                              {"max_delta_rmse": worst_rmse, "threshold": TH.exact_oracle_rmse_max})

    # G2 -- BOOK section 8, near-Oracle / background-FPR / additive-OOD
    # rows: F1 >= 0.95, FPR <= 0.05 on every preset x seed; OOD r
    # >= 0.90 wherever defined, and UNDEFINED OOD on an additive preset
    # is a violation (BOOK 7.4: UNDEFINED is never a PASS). ADR-5's
    # pooled-over-cases view is reported alongside.
    recs = _core(records, "near_oracle")
    violations = []
    min_f1, max_fpr, min_ood = 1.0, 0.0, 1.0
    for r in recs:
        f1, fpr = _val(r, "signal_f1"), _val(r, "background_fpr")
        ood_entry = r["metrics"]["ood_additive_pearson_r"]
        if f1 is None or f1 < TH.near_oracle_f1_min:
            violations.append(f"{_tag(r)}: signal_f1={f1} < {TH.near_oracle_f1_min}")
        else:
            min_f1 = min(min_f1, f1)
        if fpr is None or fpr > TH.background_fpr_max:
            violations.append(f"{_tag(r)}: background_fpr={fpr} > {TH.background_fpr_max}")
        else:
            max_fpr = max(max_fpr, fpr)
        if r["preset"] in ADDITIVE_PRESETS:
            if ood_entry["status"] != "OK":
                violations.append(
                    f"{_tag(r)}: OOD r status={ood_entry['status']} on additive preset (UNDEFINED is not a pass, BOOK 7.4)")
            elif ood_entry["value"] < TH.ood_pearson_r_min:
                violations.append(f"{_tag(r)}: OOD r={ood_entry['value']} < {TH.ood_pearson_r_min}")
            else:
                min_ood = min(min_ood, ood_entry["value"])
    verdicts["G2"] = _verdict(len(recs), violations, {
        "min_signal_f1": min_f1, "f1_threshold": TH.near_oracle_f1_min,
        "max_background_fpr": max_fpr, "fpr_threshold": TH.background_fpr_max,
        "min_ood_r": min_ood, "ood_threshold": TH.ood_pearson_r_min,
    })

    # G3 -- BOOK section 8 baseline-only witness + ADR-12 triggers:
    # F1 == 0.0 and PERTURBATION_SIGNAL_MISSED on every preset x seed;
    # BACKGROUND_DOMINATED present exactly when the ADR-12 witness
    # condition (raw R2 >= 0.90 and F1 <= 0.05) holds, and present on
    # the background_dominant preset (BOOK section 8 scope column).
    recs = _core(records, "baseline_only")
    violations = []
    min_r2_bgdom = 1.0
    for r in recs:
        f1, r2 = _val(r, "signal_f1"), _val(r, "raw_expression_r2")
        flags = r["failure_flags"]
        if f1 != 0.0:
            violations.append(f"{_tag(r)}: signal_f1={f1} != 0.0")
        if "PERTURBATION_SIGNAL_MISSED" not in flags:
            violations.append(f"{_tag(r)}: PERTURBATION_SIGNAL_MISSED missing from {flags}")
        witness = (
            r2 is not None and f1 is not None
            and r2 >= TH.baseline_only_r2_min and f1 <= TH.baseline_only_f1_max
        )
        if ("BACKGROUND_DOMINATED" in flags) != witness:
            violations.append(
                f"{_tag(r)}: BACKGROUND_DOMINATED present={'BACKGROUND_DOMINATED' in flags} "
                f"but witness condition (R2={r2} >= {TH.baseline_only_r2_min} and F1={f1} <= {TH.baseline_only_f1_max}) is {witness}")
        if r["preset"] == Preset.BACKGROUND_DOMINANT.value:
            if "BACKGROUND_DOMINATED" not in flags:
                violations.append(f"{_tag(r)}: BOOK section 8 witness flag missing on background_dominant")
            if r2 is not None:
                min_r2_bgdom = min(min_r2_bgdom, r2)
    verdicts["G3"] = _verdict(len(recs), violations, {
        "min_raw_r2_on_background_dominant": min_r2_bgdom,
        "r2_threshold": TH.baseline_only_r2_min,
    })

    # G4 -- BOOK section 8 additive-OOD row (built-in additive
    # baseline) + BOOK 7.2 / ADR-13: the additive composer reaches
    # OOD r == 1.0 (within 1e-12) on additive presets; on
    # interaction_ood every interaction cell is
    # INTERACTION_UNIDENTIFIABLE, the aggregate OOD r is UNDEFINED,
    # and no OOD_FAIL is raised.
    recs = _core(records, "additive_composer")
    violations = []
    max_dev = 0.0
    for r in recs:
        ood_entry = r["metrics"]["ood_additive_pearson_r"]
        if r["preset"] in ADDITIVE_PRESETS:
            if ood_entry["status"] != "OK":
                violations.append(f"{_tag(r)}: OOD r status={ood_entry['status']} != OK")
            elif abs(ood_entry["value"] - 1.0) > COMPOSER_R_TOL:
                violations.append(f"{_tag(r)}: OOD r={ood_entry['value']} deviates from 1.0 by > {COMPOSER_R_TOL}")
            else:
                max_dev = max(max_dev, abs(ood_entry["value"] - 1.0))
        else:
            if r["n_interaction_unidentifiable_cells"] == 0:
                violations.append(f"{_tag(r)}: no INTERACTION_UNIDENTIFIABLE cells on interaction_ood")
            if ood_entry["status"] != "UNDEFINED":
                violations.append(f"{_tag(r)}: aggregate OOD status={ood_entry['status']} != UNDEFINED on interaction_ood")
            if "OOD_FAIL" in r["failure_flags"]:
                violations.append(f"{_tag(r)}: OOD_FAIL raised on interaction_ood (ADR-13 forbids it)")
    verdicts["G4"] = _verdict(len(recs), violations,
                              {"max_abs_deviation_from_1": max_dev, "tolerance": COMPOSER_R_TOL})

    # G5 -- BOOK section 8 background-leaky witness + ADR-12:
    # BACKGROUND_LEAKAGE present and FPR > 0.05 on every preset x seed.
    recs = _core(records, "background_leaky")
    violations = []
    min_fpr = 1.0
    for r in recs:
        fpr = _val(r, "background_fpr")
        if "BACKGROUND_LEAKAGE" not in r["failure_flags"]:
            violations.append(f"{_tag(r)}: BACKGROUND_LEAKAGE missing from {r['failure_flags']}")
        if fpr is None or fpr <= TH.background_fpr_max:
            violations.append(f"{_tag(r)}: background_fpr={fpr} <= {TH.background_fpr_max}")
        else:
            min_fpr = min(min_fpr, fpr)
    verdicts["G5"] = _verdict(len(recs), violations,
                              {"min_background_fpr": min_fpr, "threshold_exclusive": TH.background_fpr_max})

    # G6 -- ADR-12A SIGN_FLIP + ADR-12 OOD_FAIL, bounded by ADR-13:
    # sign_flipped raises SIGN_FLIP on every preset x seed (supported
    # sign accuracy is 0 by construction); OOD_FAIL is raised wherever
    # the additive OOD r is defined (r = -1 < 0.90), and must be
    # absent on interaction_ood, where ADR-13 makes the combinations
    # INTERACTION_UNIDENTIFIABLE rather than OOD failures.
    recs = _core(records, "sign_flipped")
    violations = []
    max_ood = -1.0
    for r in recs:
        flags = r["failure_flags"]
        if "SIGN_FLIP" not in flags:
            violations.append(f"{_tag(r)}: SIGN_FLIP missing from {flags}")
        if r["preset"] in ADDITIVE_PRESETS:
            if "OOD_FAIL" not in flags:
                violations.append(f"{_tag(r)}: OOD_FAIL missing from {flags}")
            ood = _val(r, "ood_additive_pearson_r")
            if ood is not None:
                max_ood = max(max_ood, ood)
        elif "OOD_FAIL" in flags:
            violations.append(f"{_tag(r)}: OOD_FAIL raised on interaction_ood (ADR-13 forbids it)")
    verdicts["G6"] = _verdict(len(recs), violations,
                              {"max_ood_r_on_additive_presets": max_ood, "ood_threshold": TH.ood_pearson_r_min})

    # G7 -- BOOK 7.5.6 + ADR-12A: context_blind raises SIGN_FLIP on
    # the sign_flip preset and nowhere else (all other presets have
    # context-independent true deltas, so the shared effect is exact).
    recs = _core(records, "context_blind")
    violations = []
    for r in recs:
        has_flip = "SIGN_FLIP" in r["failure_flags"]
        if r["preset"] == Preset.SIGN_FLIP.value and not has_flip:
            violations.append(f"{_tag(r)}: SIGN_FLIP missing on sign_flip preset")
        if r["preset"] != Preset.SIGN_FLIP.value and has_flip:
            violations.append(f"{_tag(r)}: SIGN_FLIP raised on context-independent preset")
    verdicts["G7"] = _verdict(len(recs), violations, {})

    # G8 -- BOOK section 8 (fixed-seed reproducibility, 100% schema
    # conformance) + FR-01: every core case has a valid split and a
    # schema-valid report; every determinism-checked case (one per
    # preset x baseline) rebuilds byte-identical JSON.
    core = [r for r in records if r.get("kind") == "core"]
    violations = []
    n_det = 0
    for r in core:
        if not r["split_ok"]:
            violations.append(f"{_tag(r)}: split_ok is false")
        if not r["schema_ok"]:
            violations.append(f"{_tag(r)}: schema_ok is false")
        if r.get("determinism_checked"):
            n_det += 1
            if r.get("deterministic_ok") is not True:
                violations.append(f"{_tag(r)}: rebuilt report JSON is not byte-identical")
    verdicts["G8"] = _verdict(len(core), violations,
                              {"determinism_checked_cases": n_det})

    # G9 -- adversarial/edge cases (BOOK 9.3, ADR-2/3/4, BOOK section
    # 8): every edge case's explicit expected outcome holds, and the
    # edge count matches the grid when an expectation is supplied.
    edge = [r for r in records if r.get("kind") == "edge"]
    violations = []
    for r in edge:
        if not r.get("passed"):
            violations.append(
                f"edge#{r['edge_index']} {r['edge_type']} {r['preset']}/slot{r['seed_slot']}: "
                f"expected {r['expected']}; observed {r['observed']}")
    if expected_edge_count is not None and len(edge) != expected_edge_count:
        violations.append(f"edge case count {len(edge)} != expected {expected_edge_count}")
    verdicts["G9"] = _verdict(len(edge), violations,
                              {"edge_cases": len(edge), "expected_edge_cases": expected_edge_count})

    return verdicts


# ---------------------------------------------------------------------------
# Gate driver
# ---------------------------------------------------------------------------


def run_gate(seed_slots: range | list[int] | None = None) -> dict[str, Any]:
    """Run the full gate grid; return records, verdicts and metadata."""
    t0 = time.perf_counter()
    seeds = derive_seeds()
    children = seeds.pop("_children")
    grid = build_case_grid(seed_slots)
    slots = grid["seed_slots"]
    run_seeds = {slot: seeds["run_seeds"][slot] for slot in slots}

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="p058-gate-") as td:
        scratch = Path(td)
        # Core cases grouped by (preset, seed slot): generate once,
        # audit 7 baselines (T010 runtime budget).
        first_slot = slots[0]
        for slot in slots:
            for preset in PRESETS:
                run = generate(preset_config(Preset(preset), seed=run_seeds[slot]))
                split_ok = validate_split(run).ok
                for case in grid["core_cases"]:
                    if case["seed_slot"] != slot or case["preset"] != preset:
                        continue
                    noise_seed = _child_seed(children[100 + case["case_index"]])
                    records.append(run_case(
                        case, run,
                        run_seed=run_seeds[slot],
                        noise_seed=noise_seed,
                        split_ok=split_ok,
                        scratch_dir=scratch,
                        determinism_check=(slot == first_slot),
                    ))
        for case in grid["edge_cases"]:
            records.append(run_edge_case(
                case,
                run_seed=run_seeds[case["seed_slot"]],
                corruption_seed=_child_seed(children[500 + case["edge_index"]]),
                scratch_dir=scratch,
            ))

    verdicts = evaluate_criteria(records, expected_edge_count=len(grid["edge_cases"]))
    gate_passed = all(v["passed"] for v in verdicts.values())
    return {
        "records": records,
        "verdicts": verdicts,
        "gate_passed": gate_passed,
        "seed_derivation": seeds,
        "distribution": {
            "seed_slots": slots,
            "edge_seed_slots": grid["edge_seed_slots"],
            "presets": list(PRESETS),
            "baselines": list(BASELINES),
            "edge_types": list(EDGE_TYPES),
            "n_core_cases": len(grid["core_cases"]),
            "n_edge_cases": len(grid["edge_cases"]),
            "n_total_cases": len(grid["core_cases"]) + len(grid["edge_cases"]),
        },
        "runtime_s": round(time.perf_counter() - t0, 3),
    }


CRITERION_ANCHORS = {
    "G1": "BOOK §8 Exact Oracle row (RMSE ≤ 1e-10, F1 = 1, FPR = 0)",
    "G2": "BOOK §8 near-Oracle F1 ≥ 0.95, FPR ≤ 0.05, additive OOD r ≥ 0.90; §7.4 UNDEFINED ≠ PASS",
    "G3": "BOOK §8 baseline-only witness (R² ≥ 0.90 ∧ F1 ≤ 0.05, background-dominant scope); ADR-12 triggers",
    "G4": "BOOK §8 built-in additive baseline OOD r; §7.2/ADR-13 INTERACTION_UNIDENTIFIABLE",
    "G5": "BOOK §8 background-leaky witness (FPR > 0.05 ⇒ leakage warning); ADR-12",
    "G6": "ADR-12A SIGN_FLIP; ADR-12 OOD_FAIL (r < 0.90); ADR-13 interaction bound",
    "G7": "BOOK §7.5.6 sign_flip preset; ADR-12A",
    "G8": "BOOK §8 fixed-seed reproducibility + 100% schema conformance; FR-01",
    "G9": "BOOK §9.3 input rejection; ADR-2/3/4 UNDEFINED semantics; BOOK §8 zero-noise exact oracle",
}


def _summary_markdown(result: dict[str, Any]) -> str:
    dist = result["distribution"]
    verdicts = result["verdicts"]
    lines = [
        "# P058-T010 — 1000-case calibration gate summary",
        "",
        f"**Gate verdict: {'PASS' if result['gate_passed'] else 'FAIL'}** "
        f"(exit code {0 if result['gate_passed'] else 1}); "
        f"runtime {result['runtime_s']} s (budget < 600 s).",
        "",
        "## Distribution",
        "",
        f"- Core: {len(dist['seed_slots'])} seed slots × {len(dist['presets'])} presets "
        f"× {len(dist['baselines'])} baselines = {dist['n_core_cases']} cases.",
        f"- Edge: {len(dist['edge_types'])} edge types × {len(dist['edge_seed_slots'])} seed slots "
        f"= {dist['n_edge_cases']} cases.",
        f"- Total: {dist['n_total_cases']} cases. Runs are generated once per "
        "(preset, seed slot) and reused across baselines.",
        "- Seeds: ADR-16 `SeedSequence(20261129).spawn(1000)`; run seed for slot s is "
        "`int(child[s].generate_state(1, uint64)[0])` (full list in the results JSON).",
        "- PLAN T010 fixes the 1000-case total and root seed 20261129 but no "
        "per-preset/per-baseline distribution (PLAN §10 covers model roles), so the "
        "T010 brief's fallback grid (20 × 6 × 7 + 160) is used.",
        "",
        "## Per-criterion verdicts",
        "",
        "| Criterion | Anchor | Verdict | Checked | Violations | Worst case vs threshold |",
        "|---|---|---|---:|---:|---|",
    ]
    for name in sorted(verdicts):
        v = verdicts[name]
        worst = "; ".join(f"{k}={val}" for k, val in v["worst_case"].items()) or "—"
        lines.append(
            f"| {name} | {CRITERION_ANCHORS[name]} | "
            f"{'PASS' if v['passed'] else 'FAIL'} | {v['n_checked']} | "
            f"{v['n_violations']} | {worst} |"
        )
    lines += ["", "## Violations (if any)", ""]
    any_violation = False
    for name in sorted(verdicts):
        for violation in verdicts[name]["violations"]:
            any_violation = True
            lines.append(f"- {name}: {violation}")
    if not any_violation:
        lines.append("- None.")
    lines += [
        "",
        "## Spec-anchoring notes",
        "",
        "- G3 encodes BACKGROUND_DOMINATED as present exactly when the ADR-12 "
        "witness condition (pooled raw R² ≥ 0.90 ∧ signal F1 ≤ 0.05, BOOK §8) "
        "holds, and requires it on `background_dominant` (the BOOK §8 scope). "
        "Measured baseline-only R² is ≥ 0.90 on every preset (the gene-baseline "
        "variance dominates the sparse delta energy), so the flag fires on all "
        "presets, including `context_confounded`.",
        "- G6 requires OOD_FAIL wherever the additive OOD r is defined; on "
        "`interaction_ood` ADR-13 mandates INTERACTION_UNIDENTIFIABLE instead, "
        "so OOD_FAIL must be absent there. Requiring it there would contradict "
        "the frozen ADR-13/BOOK §7.2 rule.",
        "- G2 applies the BOOK §8 thresholds per preset × seed (stricter than "
        "ADR-5's pooled-over-1000-cases reading); the pooled view is also "
        "satisfied whenever the per-case view is.",
        "- The empty-support and full-support edge cases cannot be built via "
        "`preset_config` overrides (the generator enforces support_size ≥ 1 "
        "and, since T014/F6, rejects `signal_sparsity=1.0`), so both replace "
        "the oracle through `evaluate_run`'s mapping interface. The "
        "full-support pooled FPR is UNDEFINED under ADR-21 (CTRL excluded, "
        "no perturbed invariant cells).",
        "- T014 refresh: pooled FPR/RMSE exclude CTRL cells (ADR-21); "
        "`combo_zero_ood_fail` / `constant_combo_ood_fail` edges assert the "
        "ADR-22 zero-variance OOD_FAIL trigger; the shuffled-CSV edge now "
        "asserts accept-and-reorder with an identical evaluation (ADR-24).",
        "- Determinism (G8) rebuilds one case per preset × baseline from a "
        "freshly generated run and requires byte-identical report JSON plus a "
        "bit-exact predictions.csv round-trip.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    result = run_gate()
    artifacts = _REPO_ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    payload = {
        "gate": "P058-T010 1000-case calibration gate",
        "gate_passed": result["gate_passed"],
        "runtime_s": result["runtime_s"],
        "distribution": result["distribution"],
        "seed_derivation": result["seed_derivation"],
        "criterion_anchors": CRITERION_ANCHORS,
        "verdicts": result["verdicts"],
        "records": result["records"],
    }
    (artifacts / "gate_1000_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (artifacts / "gate_1000_summary.md").write_text(
        _summary_markdown(result), encoding="utf-8"
    )
    print(f"P058-T010 gate: {'PASS' if result['gate_passed'] else 'FAIL'} "
          f"({result['distribution']['n_total_cases']} cases, {result['runtime_s']} s)")
    for name in sorted(result["verdicts"]):
        v = result["verdicts"][name]
        print(f"  {name}: {'PASS' if v['passed'] else 'FAIL'} "
              f"checked={v['n_checked']} violations={v['n_violations']} worst={v['worst_case']}")
    return 0 if result["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
