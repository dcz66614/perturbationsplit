# P058 PerturbationSplit — Environment Record (T001)

Probed on the build VM at T001 (2026-12-20). All values below are real
command outputs, not assumptions (IMPLEMENTATION_PLAN.md section 1).
Tested platform: Linux x86_64. Windows: `NOT_TESTED` (Plan section 0.1.8).

## Host

| Item | Value | Command |
|---|---|---|
| OS | Ubuntu 24.04.5 LTS (Noble Numbat) | `cat /etc/os-release` |
| Kernel | Linux 7.0.0-58-generic x86_64 | `uname -a` |
| Platform | Linux-7.0.0-58-generic-x86_64-with-glibc2.39 | `python3 -c "import platform; print(platform.platform())"` |
| CPU | AMD EPYC 9D25 126-Core Processor, 4 CPUs visible | `grep -m1 "model name" /proc/cpuinfo`, `nproc`, `os.cpu_count()` |
| RAM | MemTotal 8189768 kB (~8.0 GiB) | `grep MemTotal /proc/meminfo` |
| Disk (workspace) | 150G total, 47G available at probe time | `df -h ~/workspace` |
| Python | 3.12.3 | `python3 --version` |
| pip | 24.0 (system and venv) | `python3 -m pip --version` |
| Git | 2.43.0 | `git --version` |

## Spec integrity (frozen inputs, unmodified)

| File | SHA-256 |
|---|---|
| `00_specification/PROJECT_BOOK.md` | `53f330e7598ce5e73791e27b31e764f3562ac9a13b69e5bc63e78de50932ba23` |
| `00_specification/IMPLEMENTATION_PLAN.md` | `045876afea480e84140a790724539c95fd036eb34dd0853fb051bbdc5b361c9e` |

## Virtual environment

- Location: a virtual environment outside the repo (`../venv`, next to the checkout).
- Created with: `python3 -m venv ../venv`.
- All runs use a scratch `TMPDIR` outside the repo.
- Venv interpreter: Python 3.12.3, pip 24.0.

## Frozen direct dependencies

Locked exactly at T001; full transitive lock (40 packages) in
`requirements-lock.txt` (`pip freeze` after install, editable
self-entry omitted). No major-version upgrades without ADR
(IMPLEMENTATION_PLAN.md section 1).

| Package | Version | Role |
|---|---|---|
| numpy | 2.5.5 | matrices, SeedSequence/PCG64 (BOOK 11.1) |
| pandas | 3.1.2 | CSV import, metric tables (BOOK 11.1) |
| scipy | 1.18.1 | correlations / numerics (BOOK 11.1) |
| streamlit | 1.68.0 | local UI (BOOK 11.1) |
| plotly | 7.2.0 | visualization (BOOK 11.1) |
| pytest | 9.2.0 | test runner (dev extra) |
| jsonschema | 4.26.0 | Draft 2020-12 schema validation (dev extra) |

Import-verified in the venv: numpy 2.5.5, pandas 3.1.2, scipy 1.18.1,
streamlit 1.68.0, plotly 7.2.0, pytest 9.2.0, jsonschema 4.26.0.

## Commands and exit codes (T001)

| Command | Exit code | Result |
|---|---|---|
| `sha256sum 00_specification/PROJECT_BOOK.md 00_specification/IMPLEMENTATION_PLAN.md` | 0 | hashes match frozen spec |
| `python3 -m venv ../venv` | 0 | venv created, Python 3.12.3 |
| `venv/bin/python -m pip install -e ".[dev]"` | 0 | perturbationsplit 1.0.0rc1 + 40 locked packages installed |
| `venv/bin/python -m pip freeze` | 0 | written to `requirements-lock.txt` |
| `venv/bin/python -m pytest tests/test_smoke.py -q` | 0 | 3 passed |

## Reproduce

```bash
python3 -m venv ../venv
export TMPDIR="$(mktemp -d)"
../venv/bin/python -m pip install -e ".[dev]"
../venv/bin/python -m pytest -q
```
