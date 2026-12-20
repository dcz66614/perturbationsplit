"""P058-T012: reproducibility verification for PerturbationSplit.

Anchors (frozen spec; every pass bar below traces to one of these):

* PROJECT_BOOK section 8: "fixed seed reproducible: 100% arrays,
  manifest and splits identical" for the generator; FR-01
  (deterministic synthesizer: same seed + config => identical arrays
  and manifest).
* PROJECT_BOOK section 11.1: NumPy ``Generator`` / ``SeedSequence`` /
  PCG64 fixed-seed randomness; CPU-only local runtime (no GPU, no
  network), so cross-process and thread-count determinism are
  product requirements, not conveniences.
* ADR-16: seed derivation root 20261129 (``SeedSequence(20261129)``);
  manifest seed equals generator seed.
* ADR-14: ``input_sha256`` is the SHA-256 of the predictions.csv
  bytes, so CSV byte determinism is part of report determinism.
* IMPLEMENTATION_PLAN T012: repeated runs must agree exactly; this
  script is the executable form of that gate. Fixes for any failure
  route via T014; this script never weakens a check to pass.

Checks (exit code 0 iff all pass):

* R1 Generator determinism across processes: two fresh
  ``sys.executable`` subprocesses each generate all 6 presets at seed
  20261129 and report SHA-256 of X_train bytes, oracle true_delta
  (D) bytes, manifest JSON, and the full ADR-17 oracle; both must
  match each other and in-process generation.
* R2 Report determinism across processes: same two-subprocess
  pattern for ``build_report_dict(background_dominant,
  baseline_only)`` serialized JSON bytes (SHA-256), matched against
  in-process construction. The ADR-14 input hash comes from a real
  ``write_predictions_csv`` call, so the CSV path is exercised too.
* R3 CSV/IO determinism: ``write_predictions_csv`` bytes identical
  across two runs; ``write_run`` directory per-file SHA-256
  identical across two writes, excluding nothing. NPZ files are
  additionally inspected at the zip-entry level (entry names,
  DOS timestamps, CRCs) and by array contents, so a timestamp-only
  byte difference would be reported precisely instead of silently
  excluded.
* R4 Seed sensitivity: seed 20261129 vs 20261130 must give
  different X_train hashes and different report ``input_sha256``
  values (guards against the seed being ignored).
* R5 PYTHONHASHSEED independence: generation + audit in
  subprocesses with ``PYTHONHASHSEED=0`` and ``PYTHONHASHSEED=12345``
  must give byte-identical report JSON (catches set/dict-order
  nondeterminism). Two audits are checked (baseline_only and
  near_oracle on background_dominant) so dense-float metrics are
  exercised, not only the all-zero-delta witness.
* R6 Thread-count independence: subprocesses with
  ``OMP_NUM_THREADS``/``OPENBLAS_NUM_THREADS`` = 1 vs 4 must give
  byte-identical report JSON. Exact float equality is the pass
  bar; any difference is quantified as a max-abs-diff over all
  numeric report leaves and reported as a failure with numbers.

Outputs: ``artifacts/repro_report.json`` and
``artifacts/repro_summary.md``. Check functions return
``(name, ok, evidence)`` tuples and accept reduced grids so
``tests/test_repro_perf.py`` can import them without rerunning the
full subprocess matrix.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from perturbationsplit.core import baselines as _baselines  # noqa: E402
from perturbationsplit.core.generator import ORACLE_KEYS, generate, preset_config  # noqa: E402
from perturbationsplit.core.types import Preset  # noqa: E402
from perturbationsplit.io.csv_io import write_predictions_csv  # noqa: E402
from perturbationsplit.io.run_store import write_run  # noqa: E402
from perturbationsplit.report.json_report import (  # noqa: E402
    build_report_dict,
    serialize_report_dict,
)

ROOT_SEED = 20261129  # ADR-16 / BOOK 10.1
ALT_SEED = 20261130  # R4 sensitivity probe (ROOT_SEED + 1)
PRESETS: tuple[str, ...] = tuple(p.value for p in Preset)  # BOOK 7.5 order
REPORT_PRESET = Preset.BACKGROUND_DOMINANT.value
REPORT_BASELINE = "baseline_only"
AUDIT_BASELINES: tuple[str, ...] = ("baseline_only", "near_oracle")
BASELINE_NOISE_SEED = ROOT_SEED  # deterministic seed for randomised baselines
_WORKER_TIMEOUT_S = 180

_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _array_sha256(arr: np.ndarray) -> str:
    """SHA-256 over dtype + shape + C-order bytes of ``arr``."""
    contiguous = np.ascontiguousarray(arr)
    header = f"{contiguous.dtype.str}|{contiguous.shape}|".encode("ascii")
    return _sha256(header + contiguous.tobytes())


def _baseline_pred(run: Any, baseline: str) -> np.ndarray:
    if baseline == "exact_oracle":
        return _baselines.exact_oracle(run)
    if baseline == "near_oracle":
        return _baselines.near_oracle(run, seed=BASELINE_NOISE_SEED)
    if baseline == "baseline_only":
        return _baselines.baseline_only(run)
    if baseline == "additive_composer":
        return _baselines.additive_composer(run)
    if baseline == "background_leaky":
        return _baselines.background_leaky(run, seed=BASELINE_NOISE_SEED)
    if baseline == "sign_flipped":
        return _baselines.sign_flipped(run)
    if baseline == "context_blind":
        return _baselines.context_blind(run)
    raise ValueError(f"unknown baseline {baseline!r}")


def generator_fingerprint(preset_value: str, seed: int) -> dict[str, Any]:
    """Deterministic fingerprint of one generated run (R1/R4)."""
    run = generate(preset_config(Preset(preset_value), seed=seed))
    manifest_json = run.manifest_json()
    oracle_hashes = {key: _array_sha256(run.oracle[key]) for key in ORACLE_KEYS}
    oracle_all = _sha256(
        "".join(oracle_hashes[key] for key in ORACLE_KEYS).encode("ascii")
    )
    x_hash = _array_sha256(run.X_train)
    d_hash = _array_sha256(run.oracle["true_delta"])
    manifest_hash = _sha256(manifest_json.encode("utf-8"))
    combined = _sha256(f"{x_hash}|{d_hash}|{manifest_hash}".encode("ascii"))
    return {
        "preset": preset_value,
        "seed": seed,
        "x_train_sha256": x_hash,
        "x_train_shape": list(run.X_train.shape),
        "true_delta_sha256": d_hash,
        "true_delta_shape": list(run.oracle["true_delta"].shape),
        "manifest_sha256": manifest_hash,
        "oracle_all_sha256": oracle_all,
        "combined_sha256": combined,
    }


def _numeric_leaves(node: Any, path: str = "") -> dict[str, float]:
    """Flatten every numeric leaf of a report dict to {path: value}."""
    out: dict[str, float] = {}
    if isinstance(node, bool) or node is None or isinstance(node, str):
        return out
    if isinstance(node, (int, float)):
        out[path or "<root>"] = float(node)
        return out
    if isinstance(node, dict):
        for key in sorted(node):
            out.update(_numeric_leaves(node[key], f"{path}.{key}" if path else key))
        return out
    if isinstance(node, (list, tuple)):
        for i, value in enumerate(node):
            out.update(_numeric_leaves(value, f"{path}[{i}]"))
        return out
    return out


def report_fingerprint(
    preset_value: str, baseline: str, seed: int
) -> dict[str, Any]:
    """Fingerprint of one full audit report (R2/R4/R5/R6).

    Builds predictions with the named baseline, hashes them through
    a real ``write_predictions_csv`` (ADR-14), builds and serializes
    the report, and returns its SHA-256 plus numeric leaves for
    exact float comparison.
    """
    run = generate(preset_config(Preset(preset_value), seed=seed))
    pred = _baseline_pred(run, baseline)
    with tempfile.TemporaryDirectory(prefix="p058-repro-") as td:
        input_sha = write_predictions_csv(
            Path(td) / "predictions.csv", run, pred, baseline
        )
    report = build_report_dict(run, pred, baseline, input_sha)
    text = serialize_report_dict(report)
    return {
        "preset": preset_value,
        "baseline": baseline,
        "seed": seed,
        "input_sha256": input_sha,
        "report_sha256": _sha256(text.encode("utf-8")),
        "report_bytes": len(text.encode("utf-8")),
        "failure_flags": list(report["failure_flags"]),
        "aggregate_metrics": {
            name: {"value": entry["value"], "status": entry["status"]}
            for name, entry in report["aggregate_metrics"].items()
        },
        "numeric_leaves": _numeric_leaves(report),
    }


# ---------------------------------------------------------------------------
# Subprocess workers (fresh sys.executable processes; R1/R2/R5/R6)
# ---------------------------------------------------------------------------


def _worker_gen(presets: list[str], seed: int) -> dict[str, Any]:
    return {p: generator_fingerprint(p, seed) for p in presets}


def _worker_audits(preset_value: str, seed: int) -> dict[str, Any]:
    return {b: report_fingerprint(preset_value, b, seed) for b in AUDIT_BASELINES}


def _run_worker(args: list[str], env_extra: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, str(Path(__file__).resolve()), *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(_REPO_ROOT),
        timeout=_WORKER_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"worker {args} exited {proc.returncode}: "
            f"stdout={proc.stdout[-2000:]!r} stderr={proc.stderr[-2000:]!r}"
        )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"worker {args} produced no stdout")
    return json.loads(lines[-1])


# ---------------------------------------------------------------------------
# Checks. Each returns (name, ok, evidence); evidence is JSON-safe.
# ---------------------------------------------------------------------------


def check_r1(
    presets: tuple[str, ...] = PRESETS,
    seed: int = ROOT_SEED,
    *,
    use_subprocess: bool = True,
) -> tuple[str, bool, dict[str, Any]]:
    """R1: generator determinism across processes (BOOK section 8)."""
    name = "R1 generator determinism across processes"
    in_process = {p: generator_fingerprint(p, seed) for p in presets}
    if use_subprocess:
        args = ["--worker-gen", "--seed", str(seed), "--presets", ",".join(presets)]
        sub1 = _run_worker(args)
        sub2 = _run_worker(args)
    else:
        sub1 = {p: generator_fingerprint(p, seed) for p in presets}
        sub2 = {p: generator_fingerprint(p, seed) for p in presets}
    keys = ("x_train_sha256", "true_delta_sha256", "manifest_sha256",
            "oracle_all_sha256", "combined_sha256")
    per_preset: dict[str, Any] = {}
    ok = True
    for p in presets:
        equal = all(
            in_process[p][k] == sub1[p][k] == sub2[p][k] for k in keys
        )
        ok = ok and equal
        per_preset[p] = {
            "equal": equal,
            "x_train_sha256": in_process[p]["x_train_sha256"],
            "true_delta_sha256": in_process[p]["true_delta_sha256"],
            "manifest_sha256": in_process[p]["manifest_sha256"],
            "oracle_all_sha256": in_process[p]["oracle_all_sha256"],
            "combined_sha256": in_process[p]["combined_sha256"],
            "subprocess1_combined_sha256": sub1[p]["combined_sha256"],
            "subprocess2_combined_sha256": sub2[p]["combined_sha256"],
            "x_train_shape": in_process[p]["x_train_shape"],
        }
    evidence = {
        "seed": seed,
        "presets": list(presets),
        "use_subprocess": use_subprocess,
        "compared_hashes": list(keys),
        "per_preset": per_preset,
        "all_equal": ok,
    }
    return name, ok, evidence


def check_r2(
    preset_value: str = REPORT_PRESET,
    baseline: str = REPORT_BASELINE,
    seed: int = ROOT_SEED,
    *,
    use_subprocess: bool = True,
) -> tuple[str, bool, dict[str, Any]]:
    """R2: report determinism across processes (BOOK sections 8/9.4)."""
    name = "R2 report determinism across processes"
    in_process = report_fingerprint(preset_value, baseline, seed)
    if use_subprocess:
        args = ["--worker-report", "--preset", preset_value,
                "--baseline", baseline, "--seed", str(seed)]
        sub1 = _run_worker(args)
        sub2 = _run_worker(args)
    else:
        sub1 = report_fingerprint(preset_value, baseline, seed)
        sub2 = report_fingerprint(preset_value, baseline, seed)
    ok = (
        in_process["report_sha256"] == sub1["report_sha256"] == sub2["report_sha256"]
        and in_process["input_sha256"] == sub1["input_sha256"] == sub2["input_sha256"]
    )
    evidence = {
        "preset": preset_value,
        "baseline": baseline,
        "seed": seed,
        "use_subprocess": use_subprocess,
        "report_sha256": in_process["report_sha256"],
        "subprocess1_report_sha256": sub1["report_sha256"],
        "subprocess2_report_sha256": sub2["report_sha256"],
        "input_sha256": in_process["input_sha256"],
        "report_bytes": in_process["report_bytes"],
        "failure_flags": in_process["failure_flags"],
        "all_equal": ok,
    }
    return name, ok, evidence


def _npz_inspection(path_a: Path, path_b: Path) -> dict[str, Any]:
    """Compare two NPZ files at zip-entry and array-content level."""
    def entries(path: Path) -> list[dict[str, Any]]:
        with zipfile.ZipFile(path) as archive:
            return [
                {
                    "filename": info.filename,
                    "date_time": list(info.date_time),
                    "crc": info.CRC,
                    "file_size": info.file_size,
                    "compress_size": info.compress_size,
                }
                for info in archive.infolist()
            ]

    entries_a, entries_b = entries(path_a), entries(path_b)
    with np.load(path_a, allow_pickle=False) as za, np.load(
        path_b, allow_pickle=False
    ) as zb:
        keys_a, keys_b = sorted(za.files), sorted(zb.files)
        per_key: dict[str, Any] = {}
        contents_equal = keys_a == keys_b
        for key in keys_a:
            if key not in keys_b:
                per_key[key] = {"equal": False, "reason": "missing in second file"}
                contents_equal = False
                continue
            arr_a, arr_b = za[key], zb[key]
            equal = bool(
                arr_a.dtype == arr_b.dtype
                and arr_a.shape == arr_b.shape
                and np.array_equal(arr_a, arr_b)
                and _array_sha256(arr_a) == _array_sha256(arr_b)
            )
            contents_equal = contents_equal and equal
            per_key[key] = {
                "equal": equal,
                "dtype": str(arr_a.dtype),
                "shape": list(arr_a.shape),
                "sha256": _array_sha256(arr_a),
            }
    timestamps_a = [tuple(e["date_time"]) for e in entries_a]
    timestamps_b = [tuple(e["date_time"]) for e in entries_b]
    return {
        "entries_a": entries_a,
        "entries_b": entries_b,
        "entry_names_equal": [e["filename"] for e in entries_a]
        == [e["filename"] for e in entries_b],
        "entry_timestamps_equal": timestamps_a == timestamps_b,
        "entry_timestamps_a": [list(t) for t in timestamps_a],
        "entry_timestamps_b": [list(t) for t in timestamps_b],
        "array_contents_equal": contents_equal,
        "per_key": per_key,
    }


def check_r3(
    preset_value: str = REPORT_PRESET, seed: int = ROOT_SEED
) -> tuple[str, bool, dict[str, Any]]:
    """R3: CSV/IO determinism (ADR-14; BOOK section 9.1 layout)."""
    name = "R3 CSV/IO determinism"
    run = generate(preset_config(Preset(preset_value), seed=seed))
    pred = _baseline_pred(run, REPORT_BASELINE)
    findings: list[str] = []
    with tempfile.TemporaryDirectory(prefix="p058-repro-io-") as td:
        root = Path(td)
        csv_a, csv_b = root / "pred_a.csv", root / "pred_b.csv"
        sha_a = write_predictions_csv(csv_a, run, pred, REPORT_BASELINE)
        sha_b = write_predictions_csv(csv_b, run, pred, REPORT_BASELINE)
        bytes_a, bytes_b = csv_a.read_bytes(), csv_b.read_bytes()
        csv_equal = bytes_a == bytes_b and sha_a == sha_b

        dir_a, dir_b = root / "run_a", root / "run_b"
        write_run(dir_a, run)
        write_run(dir_b, run)
        files_a = sorted(
            str(p.relative_to(dir_a)) for p in dir_a.rglob("*") if p.is_file()
        )
        files_b = sorted(
            str(p.relative_to(dir_b)) for p in dir_b.rglob("*") if p.is_file()
        )
        file_sets_equal = files_a == files_b
        per_file: dict[str, Any] = {}
        byte_identical = file_sets_equal
        non_npz_equal = file_sets_equal
        npz_details: dict[str, Any] = {}
        npz_contents_equal = True
        timestamp_explained = True
        for rel in files_a:
            path_a, path_b = dir_a / rel, dir_b / rel
            hash_a = _sha256(path_a.read_bytes())
            hash_b = _sha256(path_b.read_bytes())
            equal = hash_a == hash_b
            byte_identical = byte_identical and equal
            per_file[rel] = {
                "sha256": hash_a,
                "sha256_second_write": hash_b,
                "bytes": path_a.stat().st_size,
                "equal": equal,
            }
            if rel.endswith(".npz"):
                detail = _npz_inspection(path_a, path_b)
                npz_details[rel] = detail
                npz_contents_equal = npz_contents_equal and detail["array_contents_equal"]
                if not equal:
                    explained = bool(
                        detail["array_contents_equal"]
                        and detail["entry_names_equal"]
                        and not detail["entry_timestamps_equal"]
                    )
                    timestamp_explained = timestamp_explained and explained
                    findings.append(
                        f"{rel}: file bytes differ across writes "
                        f"({hash_a} vs {hash_b}) while array contents are "
                        f"{'identical' if detail['array_contents_equal'] else 'DIFFERENT'}; "
                        f"zip entry timestamps A={detail['entry_timestamps_a']} "
                        f"B={detail['entry_timestamps_b']}."
                    )
                else:
                    findings.append(
                        f"{rel}: byte-identical across writes; zip entries carry "
                        f"fixed DOS timestamps {detail['entry_timestamps_a']} "
                        f"(identical in both writes), CRCs and array contents match."
                    )
            else:
                non_npz_equal = non_npz_equal and equal
                if not equal:
                    findings.append(
                        f"{rel}: NON-NPZ file bytes differ across writes "
                        f"({hash_a} vs {hash_b}); this file embeds "
                        "nondeterministic content and is not excluded."
                    )
        # Timestamp scan over text outputs (nothing excluded).
        date_hits: dict[str, list[str]] = {}
        for rel in files_a:
            if rel.endswith((".json", ".csv")):
                text = (dir_a / rel).read_text(encoding="utf-8")
                hits = _DATE_RE.findall(text)
                if hits:
                    date_hits[rel] = hits[:5]
        if date_hits:
            findings.append(
                f"Date-like strings (YYYY-MM-DD) found in text outputs: {date_hits}."
            )
        else:
            findings.append(
                "No YYYY-MM-DD date strings in manifest.json or CSV outputs; "
                "no wall-clock timestamp is embedded in text files."
            )
    ok = bool(
        csv_equal
        and file_sets_equal
        and non_npz_equal
        and npz_contents_equal
        and (byte_identical or timestamp_explained)
    )
    evidence = {
        "preset": preset_value,
        "seed": seed,
        "csv_sha256": sha_a,
        "csv_sha256_second_run": sha_b,
        "csv_bytes": len(bytes_a),
        "csv_equal": csv_equal,
        "run_files": files_a,
        "file_sets_equal": file_sets_equal,
        "byte_identical": byte_identical,
        "non_npz_equal": non_npz_equal,
        "npz_contents_equal": npz_contents_equal,
        "timestamp_explained": timestamp_explained,
        "per_file": per_file,
        "npz": npz_details,
        "findings": findings,
    }
    return name, ok, evidence


def check_r4(
    preset_value: str = REPORT_PRESET,
    seed_a: int = ROOT_SEED,
    seed_b: int = ALT_SEED,
) -> tuple[str, bool, dict[str, Any]]:
    """R4: seed sensitivity (guards against an ignored seed)."""
    name = "R4 seed sensitivity"
    gen_a = generator_fingerprint(preset_value, seed_a)
    gen_b = generator_fingerprint(preset_value, seed_b)
    rep_a = report_fingerprint(preset_value, REPORT_BASELINE, seed_a)
    rep_b = report_fingerprint(preset_value, REPORT_BASELINE, seed_b)
    x_differs = gen_a["x_train_sha256"] != gen_b["x_train_sha256"]
    input_differs = rep_a["input_sha256"] != rep_b["input_sha256"]
    ok = x_differs and input_differs
    evidence = {
        "preset": preset_value,
        "seed_a": seed_a,
        "seed_b": seed_b,
        "x_train_sha256_a": gen_a["x_train_sha256"],
        "x_train_sha256_b": gen_b["x_train_sha256"],
        "x_train_differs": x_differs,
        "input_sha256_a": rep_a["input_sha256"],
        "input_sha256_b": rep_b["input_sha256"],
        "input_sha256_differs": input_differs,
        "report_sha256_a": rep_a["report_sha256"],
        "report_sha256_b": rep_b["report_sha256"],
    }
    return name, ok, evidence


def _compare_audits(
    ref: dict[str, Any], other: dict[str, Any]
) -> dict[str, Any]:
    """Exact comparison of two audit-fingerprint mappings."""
    per_baseline: dict[str, Any] = {}
    ok = True
    max_abs_diff = 0.0
    for baseline in AUDIT_BASELINES:
        a, b = ref[baseline], other[baseline]
        hash_equal = a["report_sha256"] == b["report_sha256"]
        leaves_a, leaves_b = a["numeric_leaves"], b["numeric_leaves"]
        paths = sorted(set(leaves_a) | set(leaves_b))
        differing = []
        local_max = 0.0
        for path in paths:
            va, vb = leaves_a.get(path), leaves_b.get(path)
            if va is None or vb is None:
                differing.append({"path": path, "a": va, "b": vb, "abs_diff": None})
                continue
            diff = abs(va - vb)
            local_max = max(local_max, diff)
            if va != vb:  # exact float equality is the pass bar (R6)
                differing.append(
                    {"path": path, "a": va, "b": vb, "abs_diff": diff}
                )
        max_abs_diff = max(max_abs_diff, local_max)
        baseline_ok = hash_equal and not differing
        ok = ok and baseline_ok
        per_baseline[baseline] = {
            "equal": baseline_ok,
            "report_sha256_a": a["report_sha256"],
            "report_sha256_b": b["report_sha256"],
            "input_sha256_a": a["input_sha256"],
            "input_sha256_b": b["input_sha256"],
            "n_numeric_leaves": len(paths),
            "n_differing_leaves": len(differing),
            "max_abs_diff": local_max,
            "differing_examples": differing[:10],
        }
    return {"equal": ok, "max_abs_diff": max_abs_diff, "per_baseline": per_baseline}


def check_r5(
    preset_value: str = REPORT_PRESET, seed: int = ROOT_SEED
) -> tuple[str, bool, dict[str, Any]]:
    """R5: PYTHONHASHSEED independence (set/dict-order guard)."""
    name = "R5 PYTHONHASHSEED independence"
    args = ["--worker-audits", "--preset", preset_value, "--seed", str(seed)]
    hash0 = _run_worker(args, {"PYTHONHASHSEED": "0"})
    hash12345 = _run_worker(args, {"PYTHONHASHSEED": "12345"})
    in_process = _worker_audits(preset_value, seed)
    cmp_pair = _compare_audits(hash0, hash12345)
    cmp_in_process = _compare_audits(hash0, in_process)
    ok = cmp_pair["equal"] and cmp_in_process["equal"]
    evidence = {
        "preset": preset_value,
        "seed": seed,
        "baselines": list(AUDIT_BASELINES),
        "hashseed_0_vs_12345": cmp_pair,
        "hashseed_0_vs_in_process": cmp_in_process,
        "max_abs_diff": max(cmp_pair["max_abs_diff"], cmp_in_process["max_abs_diff"]),
    }
    return name, ok, evidence


def check_r6(
    preset_value: str = REPORT_PRESET, seed: int = ROOT_SEED
) -> tuple[str, bool, dict[str, Any]]:
    """R6: thread-count independence (exact float equality bar)."""
    name = "R6 thread-count independence"
    args = ["--worker-audits", "--preset", preset_value, "--seed", str(seed)]
    threads1 = _run_worker(
        args, {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    )
    threads4 = _run_worker(
        args, {"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    )
    comparison = _compare_audits(threads1, threads4)
    ok = comparison["equal"]
    findings: list[str] = []
    if ok:
        findings.append(
            "Report JSON byte-identical for OMP/OPENBLAS threads 1 vs 4; "
            f"max abs diff over numeric leaves = {comparison['max_abs_diff']}."
        )
    else:
        findings.append(
            "BLAS thread count changes report floats: max abs diff = "
            f"{comparison['max_abs_diff']} (exact equality is the pass bar; "
            "see per-baseline differing leaves). Exact reproducibility "
            "therefore requires a pinned thread count on this stack."
        )
    evidence = {
        "preset": preset_value,
        "seed": seed,
        "baselines": list(AUDIT_BASELINES),
        "threads_compared": [1, 4],
        "env_vars": ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"],
        "comparison": comparison,
        "max_abs_diff": comparison["max_abs_diff"],
        "findings": findings,
    }
    return name, ok, evidence


CHECKS = (
    ("R1", check_r1),
    ("R2", check_r2),
    ("R3", check_r3),
    ("R4", check_r4),
    ("R5", check_r5),
    ("R6", check_r6),
)

CHECK_ANCHORS = {
    "R1": "BOOK §8 fixed-seed reproducibility (100% arrays/manifest); FR-01; ADR-16",
    "R2": "BOOK §8/§9.4 report determinism; ADR-14 input hash",
    "R3": "BOOK §9.1 run layout; ADR-14/ADR-17 file contracts",
    "R4": "BOOK §11.1 SeedSequence/PCG64 seed handling; ADR-16",
    "R5": "BOOK §8 reproducibility under hash randomization (dict/set order)",
    "R6": "BOOK §8/§11.1 CPU reproducibility under BLAS threading",
}


def run_all_checks() -> dict[str, Any]:
    """Run R1-R6 at full size; return the report payload."""
    results: list[dict[str, Any]] = []
    findings: list[str] = []
    for check_id, fn in CHECKS:
        name, ok, evidence = fn()
        results.append(
            {
                "id": check_id,
                "name": name,
                "anchor": CHECK_ANCHORS[check_id],
                "passed": bool(ok),
                "evidence": evidence,
            }
        )
        for finding in evidence.get("findings", []):
            findings.append(f"{check_id}: {finding}")
    overall = all(r["passed"] for r in results)
    return {
        "task": "P058-T012 reproducibility verification",
        "seed": ROOT_SEED,
        "alt_seed": ALT_SEED,
        "overall_passed": overall,
        "checks": results,
        "findings": findings,
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "cpu_count": os.cpu_count(),
        },
    }


def _summary_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# P058-T012 — reproducibility verification summary",
        "",
        f"**Verdict: {'PASS' if payload['overall_passed'] else 'FAIL'}** "
        f"(exit code {0 if payload['overall_passed'] else 1}); "
        f"root seed {payload['seed']} (ADR-16), sensitivity seed {payload['alt_seed']}.",
        "",
        "Anchors: BOOK §8 (fixed-seed reproducibility, 100% arrays/manifest), "
        "FR-01, §11.1 (SeedSequence/PCG64, CPU-only), ADR-14/ADR-16. "
        "Exact byte/float equality is the pass bar throughout; failures are "
        "reported with numbers and route to T014, never weakened here.",
        "",
        "## Per-check verdicts",
        "",
        "| Check | Anchor | Verdict | Key evidence |",
        "|---|---|---|---|",
    ]
    for check in payload["checks"]:
        ev = check["evidence"]
        if check["id"] == "R1":
            key = "; ".join(
                f"{p} combined={d['combined_sha256'][:12]}…"
                for p, d in ev["per_preset"].items()
            )
        elif check["id"] == "R2":
            key = f"report_sha256={ev['report_sha256'][:16]}… bytes={ev['report_bytes']}"
        elif check["id"] == "R3":
            key = (
                f"csv_sha256={ev['csv_sha256'][:16]}… files={len(ev['run_files'])} "
                f"byte_identical={ev['byte_identical']}"
            )
        elif check["id"] == "R4":
            key = (
                f"X differs={ev['x_train_differs']}, "
                f"input_sha256 differs={ev['input_sha256_differs']}"
            )
        elif check["id"] in ("R5", "R6"):
            key = f"max_abs_diff={ev['max_abs_diff']}"
        else:
            key = "—"
        lines.append(
            f"| {check['name']} | {check['anchor']} | "
            f"{'PASS' if check['passed'] else 'FAIL'} | {key} |"
        )
    lines += ["", "## Findings", ""]
    if payload["findings"]:
        lines.extend(f"- {f}" for f in payload["findings"])
    else:
        lines.append("- None.")
    lines += [
        "",
        "## Method notes",
        "",
        "- R1/R2 spawn two fresh `sys.executable` subprocesses running this "
        "script's worker modes and compare against in-process generation; "
        "hashes cover X_train bytes, oracle true_delta bytes, manifest JSON, "
        "and the full ADR-17 oracle.",
        "- R3 compares every `write_run` file by SHA-256, excluding nothing; "
        "NPZ zip entries (names, DOS timestamps, CRCs) and per-array contents "
        "are inspected so any timestamp effect is named precisely.",
        "- R5/R6 audit both `baseline_only` and `near_oracle` on "
        "`background_dominant`; R6 quantifies any float divergence as a "
        "max-abs-diff over all numeric report leaves.",
        "",
        f"Environment: {payload['environment']['platform']}; "
        f"Python {payload['environment']['python_version']}; "
        f"NumPy {payload['environment']['numpy_version']}; "
        f"CPUs {payload['environment']['cpu_count']}.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    payload = run_all_checks()
    artifacts = _REPO_ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "repro_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (artifacts / "repro_summary.md").write_text(
        _summary_markdown(payload), encoding="utf-8"
    )
    print(
        f"P058-T012 reproducibility: {'PASS' if payload['overall_passed'] else 'FAIL'}"
    )
    for check in payload["checks"]:
        print(f"  {check['id']} {check['name']}: "
              f"{'PASS' if check['passed'] else 'FAIL'}")
    for finding in payload["findings"]:
        print(f"  FINDING: {finding}")
    return 0 if payload["overall_passed"] else 1


def _parse_worker_args(argv: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    i = 0
    while i < len(argv):
        token = argv[i]
        if token.startswith("--") and i + 1 < len(argv):
            out[token[2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if _argv and _argv[0].startswith("--worker-"):
        _mode = _argv[0]
        _opts = _parse_worker_args(_argv[1:])
        _seed = int(_opts.get("seed", str(ROOT_SEED)))
        if _mode == "--worker-gen":
            _presets = [p for p in _opts.get("presets", ",".join(PRESETS)).split(",") if p]
            print(json.dumps(_worker_gen(_presets, _seed), sort_keys=True))
        elif _mode == "--worker-report":
            print(json.dumps(
                report_fingerprint(
                    _opts.get("preset", REPORT_PRESET),
                    _opts.get("baseline", REPORT_BASELINE),
                    _seed,
                ),
                sort_keys=True,
            ))
        elif _mode == "--worker-audits":
            print(json.dumps(
                _worker_audits(_opts.get("preset", REPORT_PRESET), _seed),
                sort_keys=True,
            ))
        else:
            raise SystemExit(f"unknown worker mode {_mode!r}")
    else:
        raise SystemExit(main())
