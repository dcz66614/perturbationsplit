"""Verify a PerturbationSplit release zip from a fresh unzip (P058-T016).

Usage:

    python scripts/verify_release.py [release/PERTURBATIONSPLIT_RC1.zip]
        [--full-gate] [--only V1,V3] [--keep-temp] [--expected-tests 458]

Exit code 0 iff every selected check passes. Each check prints
PASS/FAIL with evidence (counts, hashes, timings):

* V1 zip integrity + MANIFEST.json hashes cover every zip entry
  (MANIFEST.json excludes itself by construction; see
  scripts/build_release.py), entry timestamps fixed at 1980-01-01.
* V2 unzip to a fresh temp dir, create a fresh venv, install
  requirements-lock.txt and the project (editable). If the package
  index is unreachable, falls back first to the local pip wheel
  cache, then to a --system-site-packages venv over the interpreter
  running this script; the mode used is printed, never hidden.
  Installed versions are checked against every lock pin.
* V3 full test suite in the fresh venv (expect 458 passed).
* V4 CLI smoke: generate a background_dominant run, write exact-oracle
  predictions via the package API, evaluate, assert the JSON report
  is schema-valid with no failure flags; ``verify --help`` exists.
* V5 Streamlit launches headless on a free port and answers its
  health endpoint with HTTP 200 within 60 s, then is stopped.
* V6 README internal links resolve inside the unzipped tree;
  screenshots exist and are > 20 KB each.
* V7 (only with --full-gate) re-run scripts/run_1000_gate.py.

Stdlib only; the heavy work runs under the fresh venv's interpreter.
Temp files go under TMPDIR when set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import unquote

ZIP_NAME = "PERTURBATIONSPLIT_RC1.zip"
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)


class CheckFailure(Exception):
    pass


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict | None = None,
    timeout: int = 1800,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _tail(text: str, lines: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


class Verifier:
    def __init__(self, zip_path: Path, expected_tests: int, keep_temp: bool) -> None:
        self.zip_path = zip_path
        self.expected_tests = expected_tests
        self.keep_temp = keep_temp
        self.tmp_root: Path | None = None
        self.unzipped: Path | None = None
        self.venv_python: Path | None = None
        self.install_mode = "not-run"
        self.use_pythonpath = False
        self.results: list[tuple[str, bool, float, list[str]]] = []

    # -- shared setup ---------------------------------------------------

    def _base_env(self) -> dict:
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.use_pythonpath and self.unzipped is not None:
            src = str(self.unzipped / "src")
            env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
        return env

    def ensure_unzipped(self) -> Path:
        if self.unzipped is not None:
            return self.unzipped
        self.tmp_root = Path(tempfile.mkdtemp(prefix="perturbationsplit-verify-"))
        dest = self.tmp_root / "unzipped"
        dest.mkdir()
        with zipfile.ZipFile(self.zip_path) as zf:
            zf.extractall(dest)
        self.unzipped = dest
        return dest

    def ensure_venv(self) -> Path:
        if self.venv_python is not None:
            return self.venv_python
        unzipped = self.ensure_unzipped()
        assert self.tmp_root is not None
        venv_dir = self.tmp_root / "venv"
        proc = _run([sys.executable, "-m", "venv", str(venv_dir)], timeout=300)
        if proc.returncode != 0:
            raise CheckFailure(f"venv creation failed:\n{_tail(proc.stderr)}")
        python = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.venv_python = python

        lock = unzipped / "requirements-lock.txt"
        proc = _run(
            [str(python), "-m", "pip", "install", "-r", str(lock)],
            cwd=unzipped,
            env=self._base_env(),
            timeout=1800,
        )
        if proc.returncode == 0:
            self.install_mode = "pip index"
        else:
            first_error = _tail(proc.stderr or proc.stdout)
            if self._install_from_wheel_cache(python, lock, unzipped):
                self.install_mode = "pip wheel cache (index unreachable)"
            elif self._install_system_site_packages(venv_dir, lock, unzipped):
                self.install_mode = (
                    "system-site-packages fallback (index and wheel cache "
                    f"unavailable; index error: {first_error.splitlines()[-1] if first_error else 'unknown'})"
                )
                python = self.venv_python
            else:
                raise CheckFailure(
                    "pip install of requirements-lock.txt failed and both "
                    f"fallbacks failed.\nIndex error tail:\n{first_error}"
                )

        editable = _run(
            [str(python), "-m", "pip", "install", "-e", "."],
            cwd=unzipped,
            env=self._base_env(),
            timeout=900,
        )
        if editable.returncode != 0:
            retry = _run(
                [
                    str(python),
                    "-m",
                    "pip",
                    "install",
                    "-e",
                    ".",
                    "--no-build-isolation",
                    "--no-deps",
                ],
                cwd=unzipped,
                env=self._base_env(),
                timeout=900,
            )
            if retry.returncode == 0:
                self.install_mode += "; editable install with --no-build-isolation"
            else:
                self.use_pythonpath = True
                self.install_mode += (
                    "; editable install failed, using PYTHONPATH=src "
                    f"(error: {_tail(retry.stderr or retry.stdout, 3)})"
                )
        return python

    def _install_from_wheel_cache(self, python: Path, lock: Path, cwd: Path) -> bool:
        cache = _run([sys.executable, "-m", "pip", "cache", "dir"], timeout=60)
        if cache.returncode != 0:
            return False
        wheels_root = Path(cache.stdout.strip()) / "wheels"
        if not wheels_root.is_dir():
            return False
        find_links = sorted({str(p.parent) for p in wheels_root.rglob("*.whl")})
        if not find_links:
            return False
        cmd = [str(python), "-m", "pip", "install", "--no-index"]
        for link in find_links:
            cmd += ["--find-links", link]
        cmd += ["-r", str(lock)]
        proc = _run(cmd, cwd=cwd, env=self._base_env(), timeout=1800)
        return proc.returncode == 0

    def _install_system_site_packages(
        self, venv_dir: Path, lock: Path, cwd: Path
    ) -> bool:
        shutil.rmtree(venv_dir, ignore_errors=True)
        proc = _run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)],
            timeout=300,
        )
        if proc.returncode != 0:
            return False
        self.venv_python = venv_dir / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        return True

    # -- checks ----------------------------------------------------------

    def check_v1(self) -> list[str]:
        evidence = []
        if not self.zip_path.is_file():
            raise CheckFailure(f"zip not found: {self.zip_path}")
        zip_sha = hashlib.sha256(self.zip_path.read_bytes()).hexdigest()
        evidence.append(f"zip sha256: {zip_sha}")
        evidence.append(f"zip size: {self.zip_path.stat().st_size} bytes")
        with zipfile.ZipFile(self.zip_path) as zf:
            bad = zf.testzip()
            if bad is not None:
                raise CheckFailure(f"zip CRC failure at entry: {bad}")
            names = zf.namelist()
            if len(names) != len(set(names)):
                raise CheckFailure("duplicate zip entries present")
            if names != sorted(names):
                raise CheckFailure("zip entries are not sorted")
            bad_dates = [
                n for n in names if zf.getinfo(n).date_time != FIXED_DATE_TIME
            ]
            if bad_dates:
                raise CheckFailure(f"entries without fixed 1980-01-01 timestamp: {bad_dates[:5]}")
            if "MANIFEST.json" not in names:
                raise CheckFailure("MANIFEST.json missing from zip root")
            manifest_bytes = zf.read("MANIFEST.json")
            manifest = json.loads(manifest_bytes)
            listed = {f["path"]: f for f in manifest["files"]}
            expected = set(listed) | {"MANIFEST.json"}
            actual = set(names)
            if actual != expected:
                raise CheckFailure(
                    f"entry set mismatch; extra={sorted(actual - expected)[:5]} "
                    f"missing={sorted(expected - actual)[:5]}"
                )
            mismatches = []
            for name in sorted(listed):
                data = zf.read(name)
                digest = hashlib.sha256(data).hexdigest()
                if digest != listed[name]["sha256"] or len(data) != listed[name]["size"]:
                    mismatches.append(name)
            if mismatches:
                raise CheckFailure(f"hash/size mismatches: {mismatches[:5]}")
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        evidence.append(f"manifest sha256: {manifest_sha}")
        evidence.append(
            f"entries: {len(names)} (manifest lists {len(listed)} + itself); "
            "all hashes and sizes match; timestamps fixed 1980-01-01; CRC ok"
        )
        evidence.append(f"manifest head_commit: {manifest.get('head_commit')}")
        evidence.append(
            f"manifest spec_version={manifest.get('spec_version')} "
            f"test_count={manifest.get('test_count')} "
            f"gate_passed={manifest.get('gate_verdict_summary', {}).get('gate_passed')}"
        )
        sibling = self.zip_path.parent / "MANIFEST.json"
        if sibling.is_file():
            same = sibling.read_bytes() == manifest_bytes
            evidence.append(f"sibling release/MANIFEST.json identical to in-zip copy: {same}")
            if not same:
                raise CheckFailure("sibling MANIFEST.json differs from in-zip MANIFEST.json")
        return evidence

    def check_v2(self) -> list[str]:
        python = self.ensure_venv()
        unzipped = self.ensure_unzipped()
        evidence = [f"install mode: {self.install_mode}"]
        evidence.append(f"unzipped to: {unzipped}")
        script = (
            "import importlib.metadata as md, json, re, sys\n"
            "lock = {}\n"
            "for line in open('requirements-lock.txt'):\n"
            "    line = line.strip()\n"
            "    if line and not line.startswith('#') and '==' in line:\n"
            "        name, ver = line.split('==', 1)\n"
            "        lock[re.sub(r'[-_.]+', '-', name).lower()] = ver\n"
            "mismatch = []\n"
            "for name, ver in sorted(lock.items()):\n"
            "    try:\n"
            "        got = md.version(name)\n"
            "    except Exception as exc:\n"
            "        mismatch.append(f'{name}: not installed ({exc})')\n"
            "        continue\n"
            "    if got != ver:\n"
            "        mismatch.append(f'{name}: lock {ver} != installed {got}')\n"
            "import perturbationsplit, numpy, pandas, scipy, streamlit, plotly, jsonschema, pytest\n"
            "print(json.dumps({'lock_pins': len(lock), 'mismatches': mismatch,\n"
            "  'perturbationsplit': perturbationsplit.__version__,\n"
            "  'numpy': numpy.__version__, 'python': sys.version.split()[0]}))\n"
        )
        proc = _run(
            [str(python), "-c", script],
            cwd=unzipped,
            env=self._base_env(),
            timeout=300,
        )
        if proc.returncode != 0:
            raise CheckFailure(f"version/import check failed:\n{_tail(proc.stderr)}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        evidence.append(
            f"lock pins checked: {info['lock_pins']}; mismatches: {info['mismatches']}"
        )
        evidence.append(
            f"imports ok: perturbationsplit {info['perturbationsplit']}, "
            f"numpy {info['numpy']}, python {info['python']}"
        )
        if info["mismatches"]:
            raise CheckFailure(f"installed versions differ from lock: {info['mismatches']}")
        return evidence

    def check_v3(self) -> list[str]:
        python = self.ensure_venv()
        unzipped = self.ensure_unzipped()
        proc = _run(
            [str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            cwd=unzipped,
            env=self._base_env(),
            timeout=1800,
        )
        out = proc.stdout + proc.stderr
        match = re.search(r"(\d+) passed", out)
        passed = int(match.group(1)) if match else None
        summary_line = _tail(out, 3)
        evidence = [f"pytest exit code: {proc.returncode}", f"summary: {summary_line}"]
        if proc.returncode != 0 or passed != self.expected_tests:
            raise CheckFailure(
                f"expected {self.expected_tests} passed with exit 0; got "
                f"passed={passed} exit={proc.returncode}\n{_tail(out, 30)}"
            )
        evidence.append(f"passed count matches expected {self.expected_tests}")
        return evidence

    def check_v4(self) -> list[str]:
        python = self.ensure_venv()
        unzipped = self.ensure_unzipped()
        assert self.tmp_root is not None
        work = self.tmp_root / "cli-smoke"
        work.mkdir(exist_ok=True)
        run_dir = work / "run-background"
        env = self._base_env()
        evidence = []

        gen = _run(
            [
                str(python), "-m", "perturbationsplit", "generate",
                "--preset", "background_dominant", "--seed", "20261129",
                "--out", str(run_dir),
                "--model-input-zip", str(run_dir / "model_input.zip"),
            ],
            cwd=unzipped, env=env, timeout=300,
        )
        if gen.returncode != 0:
            raise CheckFailure(f"generate failed:\n{_tail(gen.stderr or gen.stdout)}")
        evidence.append(f"generate ok: {_tail(gen.stdout, 2)}")
        with zipfile.ZipFile(run_dir / "model_input.zip") as zf:
            bundle_names = zf.namelist()
        oracle_leaks = [n for n in bundle_names if "oracle" in n.lower()]
        evidence.append(
            f"model_input.zip entries: {bundle_names}; oracle entries: {oracle_leaks}"
        )
        if oracle_leaks:
            raise CheckFailure(f"oracle files leaked into model_input.zip: {oracle_leaks}")

        pred_script = work / "make_exact_predictions.py"
        pred_script.write_text(
            "import sys\n"
            "from perturbationsplit.core.baselines import exact_oracle\n"
            "from perturbationsplit.io.csv_io import write_predictions_csv\n"
            "from perturbationsplit.io.run_store import read_run\n"
            "run = read_run(sys.argv[1], with_oracle=True)\n"
            "pred = exact_oracle(run)\n"
            "digest = write_predictions_csv(sys.argv[2], run, pred, 'exact_oracle')\n"
            "print(f'predictions sha256 {digest} shape {pred.shape}')\n",
            encoding="utf-8",
        )
        pred_csv = work / "predictions.csv"
        made = _run(
            [str(python), str(pred_script), str(run_dir), str(pred_csv)],
            cwd=unzipped, env=env, timeout=300,
        )
        if made.returncode != 0:
            raise CheckFailure(f"exact-oracle prediction script failed:\n{_tail(made.stderr)}")
        evidence.append(_tail(made.stdout, 1))

        report_path = work / "report.json"
        ev = _run(
            [
                str(python), "-m", "perturbationsplit", "evaluate",
                "--run", str(run_dir), "--predictions", str(pred_csv),
                "--out", str(report_path), "--model-label", "exact_oracle",
            ],
            cwd=unzipped, env=env, timeout=300,
        )
        if ev.returncode != 0:
            raise CheckFailure(f"evaluate failed:\n{_tail(ev.stderr or ev.stdout)}")
        evidence.append(f"evaluate ok: {_tail(ev.stdout, 2)}")

        check_script = work / "check_report.py"
        check_script.write_text(
            "import json, sys\n"
            "import jsonschema\n"
            "from perturbationsplit.report.json_report import validate_report_dict\n"
            "report = json.load(open(sys.argv[1]))\n"
            "schema = json.load(open(sys.argv[2]))\n"
            "jsonschema.validate(report, schema)\n"
            "validate_report_dict(report)\n"
            "agg = report['aggregate_metrics']\n"
            "out = {'status': report['status'], 'failure_flags': report['failure_flags'],\n"
            " 'signal_f1': agg['signal_f1'], 'delta_rmse': agg['delta_rmse'],\n"
            " 'background_fpr': agg['background_fpr'],\n"
            " 'ood_r': agg['ood_additive_pearson_r']}\n"
            "print(json.dumps(out))\n"
            "assert report['status'] == 'OK', report['status']\n"
            "assert report['failure_flags'] == [], report['failure_flags']\n"
            "assert agg['signal_f1'] == {'value': 1.0, 'status': 'OK'}, agg['signal_f1']\n"
            "assert agg['delta_rmse']['value'] <= 1e-10, agg['delta_rmse']\n"
            "assert agg['background_fpr']['value'] == 0.0, agg['background_fpr']\n",
            encoding="utf-8",
        )
        checked = _run(
            [
                str(python), str(check_script), str(report_path),
                str(unzipped / "schemas" / "perturbationsplit_report_v1.schema.json"),
            ],
            cwd=unzipped, env=env, timeout=300,
        )
        if checked.returncode != 0:
            raise CheckFailure(f"report assertions failed:\n{_tail(checked.stderr or checked.stdout)}")
        evidence.append(f"report schema-valid, no failure flags: {_tail(checked.stdout, 1)}")

        help_proc = _run(
            [str(python), "-m", "perturbationsplit", "verify", "--help"],
            cwd=unzipped, env=env, timeout=120,
        )
        if help_proc.returncode != 0 or "gate" not in help_proc.stdout.lower():
            raise CheckFailure(f"verify --help failed:\n{_tail(help_proc.stderr or help_proc.stdout)}")
        evidence.append("verify subcommand exists (verify --help exit 0, mentions gate)")
        return evidence

    def check_v5(self) -> list[str]:
        python = self.ensure_venv()
        unzipped = self.ensure_unzipped()
        assert self.tmp_root is not None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        log_path = self.tmp_root / "streamlit.log"
        env = self._base_env()
        env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
        with open(log_path, "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [
                    str(python), "-m", "streamlit", "run", "app.py",
                    "--server.address", "127.0.0.1",
                    "--server.port", str(port),
                    "--server.headless", "true",
                    "--browser.gatherUsageStats", "false",
                ],
                cwd=str(unzipped),
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                deadline = time.time() + 60
                health_status = None
                health_body = ""
                while time.time() < deadline:
                    if proc.poll() is not None:
                        raise CheckFailure(
                            f"streamlit exited early with code {proc.returncode}:\n"
                            f"{_tail(log_path.read_text(encoding='utf-8', errors='replace'))}"
                        )
                    for path in ("/_stcore/health", "/healthz", "/"):
                        try:
                            with urllib.request.urlopen(
                                f"http://127.0.0.1:{port}{path}", timeout=3
                            ) as resp:
                                health_status = resp.status
                                health_body = resp.read(200).decode("utf-8", "replace")
                            if health_status == 200:
                                break
                        except (urllib.error.URLError, OSError):
                            continue
                    if health_status == 200:
                        break
                    time.sleep(1)
                if health_status != 200:
                    raise CheckFailure(
                        f"no HTTP 200 from streamlit health endpoints within 60 s "
                        f"(last status {health_status}):\n"
                        f"{_tail(log_path.read_text(encoding='utf-8', errors='replace'))}"
                    )
                elapsed = 60 - max(0.0, deadline - time.time())
                return [
                    f"streamlit on 127.0.0.1:{port} answered HTTP 200 "
                    f"(body starts {health_body[:40]!r}) after ~{elapsed:.1f} s; "
                    "process then stopped"
                ]
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    proc.wait(timeout=10)

    def check_v6(self) -> list[str]:
        unzipped = self.ensure_unzipped()
        readme = unzipped / "README.md"
        text = readme.read_text(encoding="utf-8")
        links = re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", text)
        internal = []
        broken = []
        for raw in links:
            target = raw.strip().split()[0].strip("<>") if raw.strip() else ""
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            path_part = unquote(target.split("#", 1)[0])
            if not path_part:
                continue
            internal.append(path_part)
            if not (unzipped / path_part).exists():
                broken.append(path_part)
        evidence = [f"README internal links checked: {len(internal)}; broken: {broken}"]
        if broken:
            raise CheckFailure(f"README links do not resolve in unzipped tree: {broken}")
        shots = sorted((unzipped / "docs" / "screenshots").glob("*.png"))
        sizes = {p.name: p.stat().st_size for p in shots}
        evidence.append(f"screenshots: {sizes}")
        small = [n for n, s in sizes.items() if s <= 20_000]
        if len(shots) < 5 or small:
            raise CheckFailure(
                f"screenshots missing or <=20KB: count={len(shots)} small={small}"
            )
        evidence.append(f"{len(shots)} screenshots, all > 20 KB")
        return evidence

    def check_v7_full_gate(self) -> list[str]:
        python = self.ensure_venv()
        unzipped = self.ensure_unzipped()
        proc = _run(
            [str(python), "scripts/run_1000_gate.py"],
            cwd=unzipped,
            env=self._base_env(),
            timeout=1200,
        )
        out = proc.stdout + proc.stderr
        evidence = [f"gate exit code: {proc.returncode}", _tail(out, 12)]
        if proc.returncode != 0:
            raise CheckFailure(f"full gate failed:\n{_tail(out, 30)}")
        return evidence

    # -- driver ----------------------------------------------------------

    def run(self, selected: list[str]) -> int:
        checks = {
            "V1": ("zip integrity + manifest hashes", self.check_v1),
            "V2": ("fresh venv install from lock", self.check_v2),
            "V3": ("full test suite in fresh venv", self.check_v3),
            "V4": ("CLI generate/evaluate smoke (exact oracle)", self.check_v4),
            "V5": ("Streamlit headless launch + health", self.check_v5),
            "V6": ("README links + screenshots", self.check_v6),
            "V7": ("full 1000-case gate (--full-gate)", self.check_v7_full_gate),
        }
        started = time.time()
        print(f"verifying {self.zip_path}")
        for cid in selected:
            title, fn = checks[cid]
            t0 = time.time()
            try:
                evidence = fn()
                ok = True
            except CheckFailure as exc:
                evidence = [str(exc)]
                ok = False
            except subprocess.TimeoutExpired as exc:
                evidence = [f"timeout after {exc.timeout} s: {exc.cmd}"]
                ok = False
            elapsed = time.time() - t0
            self.results.append((cid, ok, elapsed, evidence))
            print(f"[{cid}] {'PASS' if ok else 'FAIL'} ({elapsed:.1f} s) {title}")
            for line in evidence:
                for sub in str(line).splitlines():
                    print(f"    {sub}")
        total = time.time() - started
        passed = sum(1 for _, ok, _, _ in self.results if ok)
        print(
            f"summary: {passed}/{len(self.results)} checks passed in {total:.1f} s; "
            f"install mode: {self.install_mode}"
        )
        all_ok = passed == len(self.results)
        if self.tmp_root is not None:
            if all_ok and not self.keep_temp:
                shutil.rmtree(self.tmp_root, ignore_errors=True)
                print(f"temp dir cleaned: {self.tmp_root}")
            else:
                print(f"temp dir kept: {self.tmp_root}")
        print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
        return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "zip",
        nargs="?",
        default=f"release/{ZIP_NAME}",
        help=f"release zip to verify (default: release/{ZIP_NAME})",
    )
    parser.add_argument(
        "--full-gate",
        action="store_true",
        help="also re-run the 1000-case gate (adds check V7)",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated subset of checks, e.g. V1,V6",
    )
    parser.add_argument(
        "--expected-tests", type=int, default=458, help="expected pytest pass count"
    )
    parser.add_argument("--keep-temp", action="store_true", help="keep the temp dir")
    args = parser.parse_args(argv)

    zip_path = Path(args.zip)
    if not zip_path.is_file() and not zip_path.is_absolute():
        candidate = Path(__file__).resolve().parent.parent / args.zip
        if candidate.is_file():
            zip_path = candidate
    zip_path = zip_path.resolve()

    selected = ["V1", "V2", "V3", "V4", "V5", "V6"]
    if args.full_gate:
        selected.append("V7")
    if args.only:
        selected = [c.strip().upper() for c in args.only.split(",") if c.strip()]
        unknown = [c for c in selected if c not in {"V1", "V2", "V3", "V4", "V5", "V6", "V7"}]
        if unknown:
            parser.error(f"unknown checks: {unknown}")
    verifier = Verifier(zip_path, args.expected_tests, args.keep_temp)
    return verifier.run(selected)


if __name__ == "__main__":
    raise SystemExit(main())
