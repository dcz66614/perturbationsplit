"""P058-T012: performance benchmark for PerturbationSplit.

Anchors: IMPLEMENTATION_PLAN T012 (repeatability, CPU use and
hashes on the final build; no GPU, no network, no OOM) and
PROJECT_BOOK section 11 (Python/NumPy/SciPy CPU stack, local-first
offline UI). The BOOK states no numeric latency budgets, so the
budgets below are the T012 brief's CPU-interactivity budgets,
stated here with their rationale and enforced fail-closed (exit
code 1 when any budget is exceeded; budgets are never relaxed to
make a run pass -- a breach routes to T014):

* single-preset generate < 5 s: generation is the entry action of
  every UI/CLI flow (BOOK section 4 step 2); ADR-9 presets are
  small (200 genes, 600 cells), so 5 s leaves two orders of
  magnitude of headroom while still catching pathological blowups.
* single evaluate_run < 2 s: the audit is the interactive core
  loop (BOOK section 4 steps 5-7); 2 s keeps preset/baseline
  switching responsive on CPU-only hardware.
* report build + serialize < 2 s: includes evaluate_run, schema
  validation and deterministic JSON serialization (BOOK 9.4).
* HTML render < 2 s: self-contained report rendering must not
  stall export (BOOK section 4 step 8).
* IO round-trip < 2 s: write_run+read_run and CSV write+read are
  the persistence path for every run (BOOK 9.1-9.3).
* validate_split < 2 s: split validation gates every audit
  (ADR-10); held to the same single-operation budget.
* full 6x7 audit grid < 60 s: all presets x all baselines is the
  calibration sweep behind the T010 gate; 60 s keeps it runnable
  as a pre-commit check on a laptop CPU.

Workload (deterministic, seed 20261129 per ADR-16): median of 3
``perf_counter`` timings for generate per preset (6),
evaluate_run per baseline (7 on background_dominant),
build_report_dict + JSON serialization, HTML render,
write_run+read_run round-trip, CSV write+read, validate_split,
and the full 6x7 grid; plus a scale probe at n_genes=2000 via
``preset_config`` override (timed generate + evaluate_run,
informational -- no budget is defined at that scale).

Randomised baselines (near_oracle, background_leaky) use the fixed
seed 20261129. evaluate_run timings exclude baseline construction
(predictions are built once, outside the timed region); the grid
timing includes generation, baseline construction and evaluation,
i.e. the full sweep cost.

Outputs: ``artifacts/benchmark_results.json`` and
``artifacts/benchmark_summary.md`` with machine info and medians.
Exit code 0 iff all budgets are met.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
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
from perturbationsplit.core.types import Preset  # noqa: E402
from perturbationsplit.io.csv_io import (  # noqa: E402
    read_predictions_csv,
    write_predictions_csv,
)
from perturbationsplit.io.run_store import read_run, write_run  # noqa: E402
from perturbationsplit.report.html_report import render_html_report  # noqa: E402
from perturbationsplit.report.json_report import (  # noqa: E402
    build_report_dict,
    serialize_report_dict,
)

SEED = 20261129  # ADR-16
REPEATS = 3
PRESETS: tuple[str, ...] = tuple(p.value for p in Preset)
BASELINES: tuple[str, ...] = (
    "exact_oracle",
    "near_oracle",
    "baseline_only",
    "additive_composer",
    "background_leaky",
    "sign_flipped",
    "context_blind",
)
BENCH_PRESET = Preset.BACKGROUND_DOMINANT.value
SCALE_N_GENES = 2000

# T012 brief budgets (seconds). See module docstring for rationale;
# BOOK section 11 fixes the CPU-only stack but no numeric budgets.
BUDGETS: dict[str, float] = {
    "generate_single_preset_s": 5.0,
    "evaluate_run_single_s": 2.0,
    "report_build_serialize_s": 2.0,
    "html_render_s": 2.0,
    "io_roundtrip_s": 2.0,
    "validate_split_s": 2.0,
    "full_grid_6x7_s": 60.0,
}

BUDGET_RATIONALE = (
    "BOOK §11 fixes a CPU-only, local-first stack with no numeric latency "
    "budgets; these are the T012 brief's interactivity budgets (generate <5s, "
    "evaluate/report/HTML/IO <2s, full 6x7 grid <60s), enforced fail-closed."
)


def _baseline_pred(run: Any, baseline: str) -> np.ndarray:
    if baseline == "exact_oracle":
        return _baselines.exact_oracle(run)
    if baseline == "near_oracle":
        return _baselines.near_oracle(run, seed=SEED)
    if baseline == "baseline_only":
        return _baselines.baseline_only(run)
    if baseline == "additive_composer":
        return _baselines.additive_composer(run)
    if baseline == "background_leaky":
        return _baselines.background_leaky(run, seed=SEED)
    if baseline == "sign_flipped":
        return _baselines.sign_flipped(run)
    if baseline == "context_blind":
        return _baselines.context_blind(run)
    raise ValueError(f"unknown baseline {baseline!r}")


def median_timing(fn: Callable[[], Any], repeats: int = REPEATS) -> dict[str, Any]:
    """Median-of-``repeats`` perf_counter timing of ``fn``."""
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return {
        "median_s": statistics.median(times),
        "min_s": min(times),
        "max_s": max(times),
        "times_s": times,
        "repeats": repeats,
    }


def quick_smoke_timing() -> dict[str, float]:
    """One live generate+evaluate timing (used by tests; not a median)."""
    t0 = time.perf_counter()
    run = generate(preset_config(Preset(BENCH_PRESET), seed=SEED))
    t_gen = time.perf_counter() - t0
    pred = _baseline_pred(run, "baseline_only")
    t0 = time.perf_counter()
    evaluate_run(run, pred)
    t_eval = time.perf_counter() - t0
    return {"generate_s": t_gen, "evaluate_s": t_eval, "combined_s": t_gen + t_eval}


def _full_grid() -> None:
    for preset_value in PRESETS:
        run = generate(preset_config(Preset(preset_value), seed=SEED))
        for baseline in BASELINES:
            pred = _baseline_pred(run, baseline)
            evaluate_run(run, pred)


def run_benchmark(repeats: int = REPEATS) -> dict[str, Any]:
    """Measure the full T012 workload; return the results payload."""
    measurements: dict[str, Any] = {}

    generate_by_preset: dict[str, Any] = {}
    for preset_value in PRESETS:
        generate_by_preset[preset_value] = median_timing(
            lambda p=preset_value: generate(preset_config(Preset(p), seed=SEED)),
            repeats,
        )
    measurements["generate_by_preset"] = generate_by_preset

    bench_run = generate(preset_config(Preset(BENCH_PRESET), seed=SEED))
    evaluate_by_baseline: dict[str, Any] = {}
    for baseline in BASELINES:
        pred = _baseline_pred(bench_run, baseline)
        evaluate_by_baseline[baseline] = median_timing(
            lambda pr=pred: evaluate_run(bench_run, pr), repeats
        )
    measurements["evaluate_by_baseline"] = evaluate_by_baseline
    measurements["evaluate_preset"] = BENCH_PRESET

    bench_pred = _baseline_pred(bench_run, "baseline_only")
    with tempfile.TemporaryDirectory(prefix="p058-bench-") as td:
        scratch = Path(td)
        input_sha = write_predictions_csv(
            scratch / "predictions.csv", bench_run, bench_pred, "baseline_only"
        )

        def _report() -> None:
            report = build_report_dict(
                bench_run, bench_pred, "baseline_only", input_sha
            )
            serialize_report_dict(report)

        measurements["report_build_serialize"] = median_timing(_report, repeats)
        report_dict = build_report_dict(
            bench_run, bench_pred, "baseline_only", input_sha
        )
        measurements["html_render"] = median_timing(
            lambda: render_html_report(report_dict, preset=BENCH_PRESET), repeats
        )

        counter = {"n": 0}

        def _run_roundtrip() -> None:
            counter["n"] += 1
            run_dir = scratch / f"run-{counter['n']}"
            write_run(run_dir, bench_run)
            read_run(run_dir)

        measurements["run_roundtrip"] = median_timing(_run_roundtrip, repeats)

        def _csv_roundtrip() -> None:
            csv_path = scratch / "roundtrip.csv"
            write_predictions_csv(csv_path, bench_run, bench_pred, "baseline_only")
            read_predictions_csv(csv_path, bench_run)

        measurements["csv_roundtrip"] = median_timing(_csv_roundtrip, repeats)

    measurements["validate_split"] = median_timing(
        lambda: validate_split(bench_run), repeats
    )
    measurements["full_grid_6x7"] = median_timing(_full_grid, repeats)

    # Scale probe: n_genes override through preset_config.
    scale_probe: dict[str, Any] = {
        "preset": BENCH_PRESET,
        "n_genes": SCALE_N_GENES,
        "override": "preset_config(..., n_genes=2000)",
    }
    try:
        big_config = preset_config(
            Preset(BENCH_PRESET), seed=SEED, n_genes=SCALE_N_GENES
        )
    except (ValueError, TypeError) as exc:
        scale_probe.update(
            {"supported": False, "reason": f"preset_config override rejected: {exc}"}
        )
    else:
        scale_probe["supported"] = True
        scale_probe["generate"] = median_timing(
            lambda: generate(big_config), repeats
        )
        big_run = generate(big_config)
        big_pred = _baseline_pred(big_run, "baseline_only")
        scale_probe["evaluate_baseline_only"] = median_timing(
            lambda: evaluate_run(big_run, big_pred), repeats
        )
        scale_probe["x_train_shape"] = list(big_run.X_train.shape)
        scale_probe["note"] = (
            "Informational: no budget is defined at n_genes=2000; "
            "ADR-9 default is n_genes=200."
        )
    measurements["scale_probe"] = scale_probe

    def _check(name: str, budget: float, observed: float, detail: str) -> dict[str, Any]:
        return {
            "name": name,
            "budget_s": budget,
            "observed_median_s": observed,
            "passed": observed < budget,
            "headroom_x": (budget / observed) if observed > 0 else None,
            "detail": detail,
        }

    gen_worst_preset = max(generate_by_preset, key=lambda p: generate_by_preset[p]["median_s"])
    eval_worst_baseline = max(
        evaluate_by_baseline, key=lambda b: evaluate_by_baseline[b]["median_s"]
    )
    budget_checks = [
        _check(
            "generate_single_preset",
            BUDGETS["generate_single_preset_s"],
            generate_by_preset[gen_worst_preset]["median_s"],
            f"worst preset {gen_worst_preset}; each of 6 presets must be < budget",
        ),
        _check(
            "evaluate_run_single",
            BUDGETS["evaluate_run_single_s"],
            evaluate_by_baseline[eval_worst_baseline]["median_s"],
            f"worst baseline {eval_worst_baseline} on {BENCH_PRESET}; "
            "each of 7 baselines must be < budget",
        ),
        _check(
            "report_build_serialize",
            BUDGETS["report_build_serialize_s"],
            measurements["report_build_serialize"]["median_s"],
            "build_report_dict + serialize_report_dict (background_dominant/baseline_only)",
        ),
        _check(
            "html_render",
            BUDGETS["html_render_s"],
            measurements["html_render"]["median_s"],
            "render_html_report on the same report dict",
        ),
        _check(
            "io_roundtrip_run",
            BUDGETS["io_roundtrip_s"],
            measurements["run_roundtrip"]["median_s"],
            "write_run + read_run round-trip",
        ),
        _check(
            "io_roundtrip_csv",
            BUDGETS["io_roundtrip_s"],
            measurements["csv_roundtrip"]["median_s"],
            "write_predictions_csv + read_predictions_csv round-trip",
        ),
        _check(
            "validate_split",
            BUDGETS["validate_split_s"],
            measurements["validate_split"]["median_s"],
            "validate_split on background_dominant",
        ),
        _check(
            "full_grid_6x7",
            BUDGETS["full_grid_6x7_s"],
            measurements["full_grid_6x7"]["median_s"],
            "6 generates + 42 baseline constructions + 42 evaluate_run calls",
        ),
    ]
    # Per-item generate/evaluate budgets must hold individually, not
    # only for the worst entry (worst-entry check implies this, but
    # record the full per-item verdicts explicitly).
    per_item_ok = all(
        t["median_s"] < BUDGETS["generate_single_preset_s"]
        for t in generate_by_preset.values()
    ) and all(
        t["median_s"] < BUDGETS["evaluate_run_single_s"]
        for t in evaluate_by_baseline.values()
    )
    budgets_met = all(c["passed"] for c in budget_checks) and per_item_ok

    try:
        import scipy

        scipy_version = scipy.__version__
    except Exception:  # pragma: no cover - scipy is a locked dependency
        scipy_version = "unavailable"

    return {
        "task": "P058-T012 performance benchmark",
        "seed": SEED,
        "repeats": repeats,
        "timing_method": "median of perf_counter timings",
        "budgets": BUDGETS,
        "budget_rationale": BUDGET_RATIONALE,
        "budget_checks": budget_checks,
        "per_item_budgets_ok": per_item_ok,
        "budgets_met": budgets_met,
        "measurements": measurements,
        "machine": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy_version,
            "cpu_count": os.cpu_count(),
        },
    }


def _fmt_s(value: float) -> str:
    return f"{value:.4f} s"


def _summary_markdown(payload: dict[str, Any]) -> str:
    m = payload["measurements"]
    machine = payload["machine"]
    lines = [
        "# P058-T012 — performance benchmark summary",
        "",
        f"**Verdict: {'PASS' if payload['budgets_met'] else 'FAIL'}** "
        f"(exit code {0 if payload['budgets_met'] else 1}); "
        f"seed {payload['seed']}, median of {payload['repeats']} "
        "`perf_counter` timings per workload.",
        "",
        f"Machine: {machine['platform']}; Python {machine['python_version']}; "
        f"NumPy {machine['numpy_version']}; SciPy {machine['scipy_version']}; "
        f"CPUs {machine['cpu_count']}.",
        "",
        f"Budgets: {payload['budget_rationale']}",
        "",
        "## Budget verdicts",
        "",
        "| Budget | Limit | Observed median | Headroom | Verdict | Detail |",
        "|---|---:|---:|---:|---|---|",
    ]
    for check in payload["budget_checks"]:
        headroom = (
            f"{check['headroom_x']:.1f}x" if check["headroom_x"] is not None else "—"
        )
        lines.append(
            f"| {check['name']} | < {check['budget_s']} s | "
            f"{_fmt_s(check['observed_median_s'])} | {headroom} | "
            f"{'PASS' if check['passed'] else 'FAIL'} | {check['detail']} |"
        )
    lines += ["", "## Generate per preset (median)", "",
              "| Preset | Median | Min | Max |", "|---|---:|---:|---:|"]
    for preset_value in PRESETS:
        t = m["generate_by_preset"][preset_value]
        lines.append(
            f"| {preset_value} | {_fmt_s(t['median_s'])} | "
            f"{_fmt_s(t['min_s'])} | {_fmt_s(t['max_s'])} |"
        )
    lines += ["", f"## evaluate_run per baseline on {m['evaluate_preset']} (median)",
              "", "| Baseline | Median | Min | Max |", "|---|---:|---:|---:|"]
    for baseline in BASELINES:
        t = m["evaluate_by_baseline"][baseline]
        lines.append(
            f"| {baseline} | {_fmt_s(t['median_s'])} | "
            f"{_fmt_s(t['min_s'])} | {_fmt_s(t['max_s'])} |"
        )
    lines += ["", "## Other workloads (median)", "",
              "| Workload | Median |", "|---|---:|"]
    for label, key in (
        ("build_report_dict + serialize", "report_build_serialize"),
        ("HTML render", "html_render"),
        ("write_run + read_run", "run_roundtrip"),
        ("CSV write + read", "csv_roundtrip"),
        ("validate_split", "validate_split"),
        ("full 6x7 grid", "full_grid_6x7"),
    ):
        lines.append(f"| {label} | {_fmt_s(m[key]['median_s'])} |")
    probe = m["scale_probe"]
    lines += ["", "## Scale probe", ""]
    if probe["supported"]:
        lines.append(
            f"- `preset_config(..., n_genes={probe['n_genes']})` is supported; "
            f"X_train shape {probe['x_train_shape']}; generate median "
            f"{_fmt_s(probe['generate']['median_s'])}; evaluate_run "
            f"(baseline_only) median "
            f"{_fmt_s(probe['evaluate_baseline_only']['median_s'])}. "
            f"{probe['note']}"
        )
    else:
        lines.append(f"- Scale probe skipped: {probe['reason']}")
    lines += [
        "",
        "Notes: evaluate_run timings exclude baseline construction; the grid "
        "timing includes generation, baseline construction and evaluation. "
        "Randomised baselines use fixed seed 20261129. Full timing arrays are "
        "in `benchmark_results.json`.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    payload = run_benchmark()
    artifacts = _REPO_ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "benchmark_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (artifacts / "benchmark_summary.md").write_text(
        _summary_markdown(payload), encoding="utf-8"
    )
    print(f"P058-T012 benchmark: {'PASS' if payload['budgets_met'] else 'FAIL'}")
    for check in payload["budget_checks"]:
        print(
            f"  {check['name']}: {'PASS' if check['passed'] else 'FAIL'} "
            f"median={check['observed_median_s']:.4f}s budget<{check['budget_s']}s"
        )
    probe = payload["measurements"]["scale_probe"]
    if probe["supported"]:
        print(
            f"  scale probe n_genes={probe['n_genes']}: "
            f"generate={probe['generate']['median_s']:.4f}s "
            f"evaluate={probe['evaluate_baseline_only']['median_s']:.4f}s"
        )
    return 0 if payload["budgets_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
