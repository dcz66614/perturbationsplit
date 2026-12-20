"""Command-line entry point (PROJECT_BOOK section 10).

Subcommands (thin wrappers over the existing core/io/report APIs):

* ``generate --preset <preset> --seed <int> --out <dir>`` (BOOK
  10.1): generate one ADR-9 preset run and write the BOOK 9.1 run
  directory. ``--model-input-zip <path>`` additionally exports the
  predictor-side ``model_input.zip`` bundle (BOOK section 4 step 3).
* ``evaluate --run <dir> --predictions <csv> --out <report.json>``
  (BOOK 10.2): load the run with its oracle, validate the
  predictions CSV, and write the JSON report plus a sibling HTML
  report (``report.json`` -> ``report.html``). ``--model-label``
  sets the report's ``model_label`` (default ``cli-evaluate``).
* ``verify``: run the 1000-case calibration gate
  (``scripts/run_1000_gate.py``) and exit 0 iff every criterion
  passes. ``--out <dir>`` chooses where the gate results JSON and
  summary are written (default: the repository ``artifacts/``
  directory, matching the gate script).

Errors (bad preset, missing files, malformed CSV, ...) print a
single clear message to stderr and exit nonzero; no traceback is
shown for expected usage errors.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

from perturbationsplit import __version__
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.types import Preset
from perturbationsplit.io.csv_io import read_predictions_csv
from perturbationsplit.io.run_store import export_model_input_zip, read_run, write_run
from perturbationsplit.report.html_report import write_html_report
from perturbationsplit.report.json_report import write_json_report

_PRESET_CHOICES = [p.value for p in Preset]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="perturbationsplit",
        description="PerturbationSplit (synthetic-data-only perturbation-signal audit bench).",
    )
    parser.add_argument("--version", action="version", version=f"perturbationsplit {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    generate_parser = subparsers.add_parser(
        "generate", help="generate one preset run directory (BOOK 10.1)"
    )
    generate_parser.add_argument("--preset", required=True, choices=_PRESET_CHOICES)
    generate_parser.add_argument("--seed", type=int, default=20261129)
    generate_parser.add_argument("--out", required=True, help="run directory to write")
    generate_parser.add_argument(
        "--model-input-zip",
        default=None,
        help="also export the predictor-side model_input.zip to this path",
    )

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="audit a predictions.csv against a run (BOOK 10.2)"
    )
    evaluate_parser.add_argument("--run", required=True, help="run directory")
    evaluate_parser.add_argument("--predictions", required=True, help="predictions.csv path")
    evaluate_parser.add_argument("--out", required=True, help="report.json output path")
    evaluate_parser.add_argument("--model-label", default="cli-evaluate")

    verify_parser = subparsers.add_parser(
        "verify", help="run the 1000-case calibration gate (exit 0 iff PASS)"
    )
    verify_parser.add_argument(
        "--out",
        default=None,
        help="directory for gate_1000_results.json / gate_1000_summary.md "
        "(default: repository artifacts/)",
    )
    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    out = Path(args.out)
    config = preset_config(Preset(args.preset), seed=args.seed)
    run = generate(config, run_id=out.name or None)
    write_run(out, run)
    print(f"generated run {run.manifest.run_id} at {out}")
    if args.model_input_zip:
        zip_path = export_model_input_zip(out, args.model_input_zip)
        print(f"model input bundle written to {zip_path}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    run = read_run(args.run, with_oracle=True)
    pred, _model_name, input_sha256 = read_predictions_csv(args.predictions, run)
    out = Path(args.out)
    report = write_json_report(out, run, pred, args.model_label, input_sha256)
    html_path = out.with_suffix(".html")
    write_html_report(
        html_path, report, preset=run.manifest.generator_config.preset.value
    )
    print(f"report written to {out} (status {report['status']})")
    print(f"html report written to {html_path}")
    if report["status"] != "OK":
        print(
            f"error: evaluation status is {report['status']}; see warnings in {out}",
            file=sys.stderr,
        )
        return 2
    return 0


def _load_gate_module() -> Any:
    """Load scripts/run_1000_gate.py from the repository checkout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "scripts" / "run_1000_gate.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location(
                "perturbationsplit_run_1000_gate", candidate
            )
            if spec is None or spec.loader is None:
                break
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise ValueError(
        "scripts/run_1000_gate.py not found above the package; "
        "verify requires a repository checkout"
    )


def _default_gate_runner(seed_slots: Any = None) -> dict[str, Any]:
    """Run the full gate via scripts/run_1000_gate.run_gate."""
    gate = _load_gate_module()
    return gate.run_gate(seed_slots)


def _cmd_verify(args: argparse.Namespace, gate_runner: Callable[..., dict[str, Any]]) -> int:
    result = gate_runner(None)
    gate = _load_gate_module() if gate_runner is _default_gate_runner else None
    if args.out:
        out_dir = Path(args.out)
    elif gate is not None:
        out_dir = gate._REPO_ROOT / "artifacts"
    else:
        out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "gate": "P058-T010 1000-case calibration gate",
        "gate_passed": result["gate_passed"],
        "runtime_s": result["runtime_s"],
        "distribution": result["distribution"],
        "seed_derivation": result["seed_derivation"],
        "criterion_anchors": gate.CRITERION_ANCHORS if gate is not None else {},
        "verdicts": result["verdicts"],
        "records": result["records"],
    }
    (out_dir / "gate_1000_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    if gate is not None:
        (out_dir / "gate_1000_summary.md").write_text(
            gate._summary_markdown(result), encoding="utf-8"
        )
    print(
        f"P058 gate: {'PASS' if result['gate_passed'] else 'FAIL'} "
        f"({result['distribution']['n_total_cases']} cases, {result['runtime_s']} s)"
    )
    for name in sorted(result["verdicts"]):
        verdict = result["verdicts"][name]
        print(
            f"  {name}: {'PASS' if verdict['passed'] else 'FAIL'} "
            f"checked={verdict['n_checked']} violations={verdict['n_violations']} "
            f"worst={verdict['worst_case']}"
        )
    return 0 if result["gate_passed"] else 1


def main(
    argv: list[str] | None = None,
    *,
    _gate_runner: Callable[..., dict[str, Any]] | None = None,
) -> int:
    """CLI entry point. ``_gate_runner`` injects the verify gate
    runner (used by tests to avoid running 1000 cases); it is called
    as ``_gate_runner(None)`` and must return a ``run_gate`` result
    dict."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        if args.command == "generate":
            return _cmd_generate(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "verify":
            return _cmd_verify(args, _gate_runner or _default_gate_runner)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
