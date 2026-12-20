"""Run-directory storage with oracle-truth isolation (P058-T007).

On-disk layout (BOOK section 9.1)::

    runs/<run_id>/
      manifest.json
      model_input/
        train_cells.npz          (X_train, context_id, condition_id)
        train_obs.csv            (cell_id, context_id, condition_id)
        genes.csv                (gene_id)
        prediction_targets.csv   (context_id, condition_id, split)
      oracle/
        oracle_truth.npz         (ADR-17 keys; the only truth file)

Isolation rule (BOOK FR-03, PLAN section 0.1.5): oracle truth lives
only under ``oracle/``. ``read_run(run_dir, with_oracle=False)``
never opens the oracle file and returns ``RunArtifacts`` with
``oracle is None``, so an external predictor handed the model-input
view receives no truth through any field (targets carry IDs and
split labels only). ``export_model_input_zip`` packages only
``manifest.json`` (the non-truth manifest) and ``model_input/``.

Reads fail closed with ``ValueError`` on missing files, malformed
JSON/CSV/NPZ payloads, shape inconsistencies (train rows vs
observations, targets vs oracle target indices), or a manifest
whose ``schema_version`` / ``spec_version`` does not match the
frozen contract (``SCHEMA_VERSION_MANIFEST`` / ``SPEC_VERSION``).

``learnable_interaction`` is persisted in the manifest (ADR-13,
T014/F13): every current preset generates ``False``, and
``read_run`` returns the manifest's value instead of hardcoding
it. ``core.audit.evaluate_run`` still accepts an explicit override.
"""

from __future__ import annotations

import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.splits import build_split_summary
from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    SCHEMA_VERSION_MANIFEST,
    SPEC_VERSION,
    GeneratorConfig,
    Manifest,
    TargetSpec,
)
from perturbationsplit.io.csv_io import (
    read_genes_csv,
    read_targets_csv,
    read_train_obs_csv,
    write_genes_csv,
    write_targets_csv,
    write_train_obs_csv,
)
from perturbationsplit.io.oracle_store import (
    OracleTruth,
    read_oracle_npz,
    validate_oracle,
    write_oracle_npz,
)

__all__ = [
    "MANIFEST_FILENAME",
    "MODEL_INPUT_DIRNAME",
    "ORACLE_DIRNAME",
    "ORACLE_FILENAME",
    "RunArtifacts",
    "export_model_input_zip",
    "read_run",
    "write_run",
]

MANIFEST_FILENAME = "manifest.json"
MODEL_INPUT_DIRNAME = "model_input"
ORACLE_DIRNAME = "oracle"
ORACLE_FILENAME = "oracle_truth.npz"
_TRAIN_CELLS_FILENAME = "train_cells.npz"
_TRAIN_OBS_FILENAME = "train_obs.csv"
_GENES_FILENAME = "genes.csv"
_TARGETS_FILENAME = "prediction_targets.csv"

_MODEL_INPUT_FILES = (
    _TRAIN_CELLS_FILENAME,
    _TRAIN_OBS_FILENAME,
    _GENES_FILENAME,
    _TARGETS_FILENAME,
)


@dataclass(frozen=True, eq=False)
class RunArtifacts:
    """A run loaded from disk: model-input view plus optional truth.

    Duck-type compatible with ``core.audit.evaluate_run``,
    ``core.baselines`` builders and ``core.splits.validate_split``
    (they read ``oracle`` / ``targets`` / ``manifest`` /
    ``cell_context`` / ``cell_condition`` / ``condition_ids`` /
    ``learnable_interaction``). When ``oracle is None`` the truth
    was never loaded; evaluation and oracle-dependent baselines
    fail closed on such a view.
    """

    manifest: Manifest
    X_train: NDArray[np.float64]  # [n_cells, n_genes]
    cell_ids: tuple[str, ...]
    cell_context: NDArray[np.int64]  # index into manifest.context_ids
    cell_condition: NDArray[np.int64]  # index into manifest.condition_catalog
    targets: tuple[TargetSpec, ...]
    oracle: OracleTruth | None
    condition_ids: tuple[str, ...]  # catalog order
    learnable_interaction: bool = False  # ADR-13; read from the manifest

    @property
    def config(self) -> GeneratorConfig:
        return self.manifest.generator_config

    @property
    def gene_ids(self) -> tuple[str, ...]:
        return tuple(self.manifest.gene_ids)

    @property
    def context_ids(self) -> tuple[str, ...]:
        return tuple(self.manifest.context_ids)

    def split_summary(self) -> dict[str, int]:
        """ADR-19 split summary (matches ``evaluate_run`` output)."""
        return build_split_summary(
            self.targets,
            self.manifest.split_definition.train_condition_ids,
            condition_catalog=self.manifest.condition_catalog,
        )


# --- Run extraction (GeneratedRun / RunArtifacts / mapping forms) -------------


def _get(run: Any, name: str, default: Any = None) -> Any:
    if isinstance(run, Mapping):
        return run.get(name, default)
    return getattr(run, name, default)


@dataclass(frozen=True)
class _WriteParts:
    manifest: Manifest
    X_train: NDArray[np.float64]
    cell_ids: tuple[str, ...]
    cell_context: NDArray[np.int64]
    cell_condition: NDArray[np.int64]
    targets: tuple[TargetSpec, ...]
    oracle: OracleTruth | None


def _extract_for_write(run: Any) -> _WriteParts:
    manifest_raw = _get(run, "manifest")
    if manifest_raw is None:
        raise ValueError("run.manifest is required to write a run directory")
    manifest = (
        manifest_raw
        if isinstance(manifest_raw, Manifest)
        else Manifest.from_dict(dict(manifest_raw))
    )

    X_raw = _get(run, "X_train")
    if X_raw is None:
        raise ValueError("run.X_train is required to write a run directory")
    try:
        X_train = np.asarray(X_raw, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"run.X_train must be a numeric array: {exc}") from exc
    if X_train.ndim != 2:
        raise ValueError(f"run.X_train must be 2-D, got shape {X_train.shape}")
    if not np.all(np.isfinite(X_train)):
        raise ValueError("run.X_train must contain only finite values")
    n_cells, n_genes = X_train.shape
    if n_genes != len(manifest.gene_ids):
        raise ValueError(
            f"run.X_train has {n_genes} genes but the manifest lists "
            f"{len(manifest.gene_ids)} gene_ids"
        )

    cell_ids_raw = _get(run, "cell_ids")
    cell_context_raw = _get(run, "cell_context")
    cell_condition_raw = _get(run, "cell_condition")
    if cell_ids_raw is None or cell_context_raw is None or cell_condition_raw is None:
        raise ValueError(
            "run.cell_ids, run.cell_context and run.cell_condition are "
            "required to write a run directory"
        )
    cell_ids = tuple(str(c) for c in cell_ids_raw)
    cell_context = np.asarray(cell_context_raw, dtype=np.int64)
    cell_condition = np.asarray(cell_condition_raw, dtype=np.int64)
    if not (len(cell_ids) == cell_context.shape[0] == cell_condition.shape[0] == n_cells):
        raise ValueError(
            "cell_ids/cell_context/cell_condition lengths must match "
            f"X_train rows ({n_cells})"
        )
    if cell_context.ndim != 1 or cell_condition.ndim != 1:
        raise ValueError("cell_context/cell_condition must be 1-D index arrays")
    if len(set(cell_ids)) != len(cell_ids) or any(not c for c in cell_ids):
        raise ValueError("cell_ids must be unique non-empty strings")
    if n_cells and (
        int(cell_context.min()) < 0
        or int(cell_context.max()) >= len(manifest.context_ids)
    ):
        raise ValueError("cell_context index out of manifest context range")
    if n_cells and (
        int(cell_condition.min()) < 0
        or int(cell_condition.max()) >= len(manifest.condition_catalog)
    ):
        raise ValueError("cell_condition index out of manifest catalog range")

    targets_raw = _get(run, "targets")
    if targets_raw is None:
        raise ValueError("run.targets is required to write a run directory")
    targets = tuple(
        t if isinstance(t, TargetSpec) else TargetSpec.from_dict(dict(t))
        for t in targets_raw
    )
    if targets != tuple(manifest.split_definition.targets):
        raise ValueError(
            "run.targets must equal manifest.split_definition.targets "
            "(same rows, same order) to write a consistent run directory"
        )

    oracle_raw = _get(run, "oracle")
    oracle = None if oracle_raw is None else validate_oracle(oracle_raw)
    if oracle is not None:
        _check_oracle_against_manifest(oracle, manifest, targets)

    return _WriteParts(
        manifest=manifest,
        X_train=np.array(X_train, dtype=np.float64, copy=True),
        cell_ids=cell_ids,
        cell_context=cell_context,
        cell_condition=cell_condition,
        targets=targets,
        oracle=oracle,
    )


def _check_oracle_against_manifest(
    oracle: OracleTruth, manifest: Manifest, targets: tuple[TargetSpec, ...]
) -> None:
    if tuple(str(g) for g in oracle["gene_ids"].tolist()) != tuple(manifest.gene_ids):
        raise ValueError("oracle gene_ids do not match manifest gene_ids")
    if tuple(str(c) for c in oracle["context_ids"].tolist()) != tuple(manifest.context_ids):
        raise ValueError("oracle context_ids do not match manifest context_ids")
    condition_ids = tuple(c.condition_id for c in manifest.condition_catalog)
    target_context = oracle["target_context"]
    target_condition = oracle["target_condition"]
    if target_context.shape[0] != len(targets):
        raise ValueError(
            f"oracle covers {target_context.shape[0]} targets but the run "
            f"has {len(targets)} targets"
        )
    if target_condition.size and int(target_condition.max()) >= len(condition_ids):
        raise ValueError("oracle target_condition index out of catalog range")
    reconstructed = tuple(
        (
            manifest.context_ids[int(target_context[i])],
            condition_ids[int(target_condition[i])],
        )
        for i in range(len(targets))
    )
    expected = tuple((t.context_id, t.condition_id) for t in targets)
    if reconstructed != expected:
        raise ValueError(
            "oracle target_context/target_condition do not reconstruct "
            "run.targets (order or IDs differ)"
        )
    # CTRL truth is identically zero (BOOK 7.1: mu1 = mu0 for CTRL).
    ctrl_rows = np.array(
        [condition_ids[int(c)] == CONTROL_CONDITION_ID for c in target_condition]
    )
    if np.any(oracle["true_delta"][ctrl_rows] != 0.0) or np.any(
        oracle["signal_mask"][ctrl_rows]
    ):
        raise ValueError("oracle CTRL targets must have zero true_delta and empty support")


# --- Writing ---------------------------------------------------------------------


def write_run(run_dir: str | Path, run: Any) -> Path:
    """Write ``run`` (GeneratedRun or RunArtifacts) to ``run_dir``.

    Writes the BOOK 9.1 layout. When ``run.oracle is None`` only the
    model-input view is written (no ``oracle/`` directory), which is
    the predictor-side form of a run. Returns the run directory.
    """
    parts = _extract_for_write(run)
    root = Path(run_dir)
    model_input = root / MODEL_INPUT_DIRNAME
    model_input.mkdir(parents=True, exist_ok=True)

    manifest_text = json.dumps(parts.manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    (root / MANIFEST_FILENAME).write_text(manifest_text, encoding="utf-8")

    context_per_cell = np.array(
        [parts.manifest.context_ids[int(i)] for i in parts.cell_context]
    )
    condition_per_cell = np.array(
        [
            parts.manifest.condition_catalog[int(i)].condition_id
            for i in parts.cell_condition
        ]
    )
    with open(model_input / _TRAIN_CELLS_FILENAME, "wb") as handle:
        np.savez(
            handle,
            X_train=parts.X_train,
            context_id=context_per_cell,
            condition_id=condition_per_cell,
        )
    write_train_obs_csv(
        model_input / _TRAIN_OBS_FILENAME,
        parts.cell_ids,
        tuple(str(c) for c in context_per_cell.tolist()),
        tuple(str(c) for c in condition_per_cell.tolist()),
    )
    write_genes_csv(model_input / _GENES_FILENAME, parts.manifest.gene_ids)

    class _TargetsView:
        targets = parts.targets

    write_targets_csv(model_input / _TARGETS_FILENAME, _TargetsView())

    if parts.oracle is not None:
        oracle_dir = root / ORACLE_DIRNAME
        oracle_dir.mkdir(parents=True, exist_ok=True)
        write_oracle_npz(oracle_dir / ORACLE_FILENAME, {"oracle": parts.oracle})
    return root


# --- Reading ---------------------------------------------------------------------


def _require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise ValueError(f"run directory is missing required file {label}: {path}")
    return path


def _read_manifest(path: Path) -> Manifest:
    _require_file(path, MANIFEST_FILENAME)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"manifest.json unreadable: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("manifest.json must contain a JSON object")
    schema_version = data.get("schema_version")
    if schema_version != SCHEMA_VERSION_MANIFEST:
        raise ValueError(
            f"manifest schema_version mismatch: expected "
            f"{SCHEMA_VERSION_MANIFEST!r}, got {schema_version!r}"
        )
    spec_version = data.get("spec_version", SPEC_VERSION)
    if spec_version != SPEC_VERSION:
        raise ValueError(
            f"manifest spec_version mismatch: expected {SPEC_VERSION!r}, "
            f"got {spec_version!r}"
        )
    try:
        return Manifest.from_dict(data)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"manifest.json failed contract validation: {exc}") from exc


def _read_train_cells(
    path: Path, manifest: Manifest
) -> tuple[NDArray[np.float64], tuple[str, ...], tuple[str, ...]]:
    _require_file(path, _TRAIN_CELLS_FILENAME)
    try:
        with np.load(path, allow_pickle=False) as archive:
            files = set(archive.files)
            if files != {"X_train", "context_id", "condition_id"}:
                raise ValueError(
                    f"train_cells.npz keys must be exactly X_train, "
                    f"context_id, condition_id; got {sorted(files)}"
                )
            X_train = archive["X_train"]
            context_id = archive["context_id"]
            condition_id = archive["condition_id"]
    except ValueError:
        raise
    except (OSError, EOFError, KeyError) as exc:
        raise ValueError(f"train_cells.npz unreadable: {exc}") from exc
    if X_train.dtype != np.float64 or X_train.ndim != 2:
        raise ValueError(
            f"train_cells X_train must be float64 2-D, got "
            f"{X_train.dtype} shape {X_train.shape}"
        )
    if not np.all(np.isfinite(X_train)):
        raise ValueError("train_cells X_train must contain only finite values")
    if X_train.shape[1] != len(manifest.gene_ids):
        raise ValueError(
            f"train_cells X_train has {X_train.shape[1]} genes but the "
            f"manifest lists {len(manifest.gene_ids)} gene_ids"
        )
    for name, arr in (("context_id", context_id), ("condition_id", condition_id)):
        if arr.ndim != 1 or arr.dtype.kind != "U":
            raise ValueError(
                f"train_cells {name} must be a 1-D unicode string array, "
                f"got {arr.dtype} shape {arr.shape}"
            )
        if arr.shape[0] != X_train.shape[0]:
            raise ValueError(
                f"train_cells {name} has {arr.shape[0]} rows but X_train "
                f"has {X_train.shape[0]} rows"
            )
    return (
        np.array(X_train, dtype=np.float64, copy=True),
        tuple(str(c) for c in context_id.tolist()),
        tuple(str(c) for c in condition_id.tolist()),
    )


def read_run(run_dir: str | Path, with_oracle: bool = True) -> RunArtifacts:
    """Load a run directory written by :func:`write_run`.

    With ``with_oracle=False`` the oracle file is never opened and
    the result carries ``oracle=None`` (the predictor-side view).
    With ``with_oracle=True`` (default) the oracle is loaded and
    cross-checked against the manifest and targets. All structural
    problems raise ``ValueError``.
    """
    root = Path(run_dir)
    if not root.is_dir():
        raise ValueError(f"run directory not found: {root}")
    manifest = _read_manifest(root / MANIFEST_FILENAME)
    model_input = root / MODEL_INPUT_DIRNAME

    genes = read_genes_csv(_require_file(model_input / _GENES_FILENAME, _GENES_FILENAME))
    if genes != tuple(manifest.gene_ids):
        raise ValueError("genes.csv does not match manifest gene_ids")

    targets = tuple(
        read_targets_csv(_require_file(model_input / _TARGETS_FILENAME, _TARGETS_FILENAME))
    )
    if targets != tuple(manifest.split_definition.targets):
        raise ValueError(
            "prediction_targets.csv does not match "
            "manifest.split_definition.targets"
        )

    X_train, npz_contexts, npz_conditions = _read_train_cells(
        model_input / _TRAIN_CELLS_FILENAME, manifest
    )
    cell_ids, obs_contexts, obs_conditions = read_train_obs_csv(
        _require_file(model_input / _TRAIN_OBS_FILENAME, _TRAIN_OBS_FILENAME)
    )
    if len(cell_ids) != X_train.shape[0]:
        raise ValueError(
            f"train_obs.csv has {len(cell_ids)} rows but X_train has "
            f"{X_train.shape[0]} rows"
        )
    if obs_contexts != npz_contexts or obs_conditions != npz_conditions:
        raise ValueError(
            "train_obs.csv context/condition columns do not match "
            "train_cells.npz context_id/condition_id"
        )
    context_index = {c: i for i, c in enumerate(manifest.context_ids)}
    condition_ids = tuple(c.condition_id for c in manifest.condition_catalog)
    condition_index = {c: i for i, c in enumerate(condition_ids)}
    for context_id in obs_contexts:
        if context_id not in context_index:
            raise ValueError(f"train cell context {context_id!r} not in manifest")
    for condition_id in obs_conditions:
        if condition_id not in condition_index:
            raise ValueError(f"train cell condition {condition_id!r} not in manifest")
    cell_context = np.array([context_index[c] for c in obs_contexts], dtype=np.int64)
    cell_condition = np.array(
        [condition_index[c] for c in obs_conditions], dtype=np.int64
    )

    oracle: OracleTruth | None = None
    if with_oracle:
        oracle = read_oracle_npz(root / ORACLE_DIRNAME / ORACLE_FILENAME)
        _check_oracle_against_manifest(oracle, manifest, targets)

    return RunArtifacts(
        manifest=manifest,
        X_train=X_train,
        cell_ids=cell_ids,
        cell_context=cell_context,
        cell_condition=cell_condition,
        targets=targets,
        oracle=oracle,
        condition_ids=condition_ids,
        learnable_interaction=manifest.learnable_interaction,
    )


# --- Model-input bundle (BOOK FR-03) ----------------------------------------------


def export_model_input_zip(run_dir: str | Path, zip_path: str | Path) -> Path:
    """Package the predictor-side view of a run as ``model_input.zip``.

    The archive contains exactly ``manifest.json`` (the non-truth
    manifest) and the four ``model_input/`` files; the oracle file
    is never read or included. The run is first validated through
    ``read_run(..., with_oracle=False)`` so a malformed run cannot
    be exported. Returns the zip path.
    """
    root = Path(run_dir)
    artifacts = read_run(root, with_oracle=False)  # validate; truth is never opened
    # T014/F9: the zipped manifest is the canonical re-serialization
    # of the parsed Manifest object, never the raw on-disk bytes, so
    # nothing unvalidated can ride into the predictor bundle.
    manifest_bytes = (
        json.dumps(artifacts.manifest.to_dict(), indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    members: list[tuple[Path, str]] = []
    for name in _MODEL_INPUT_FILES:
        members.append((root / MODEL_INPUT_DIRNAME / name, f"{MODEL_INPUT_DIRNAME}/{name}"))
    destination = Path(zip_path)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo(MANIFEST_FILENAME, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, manifest_bytes)
        for source, arcname in members:
            info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, source.read_bytes())
    with zipfile.ZipFile(destination) as archive:
        names = archive.namelist()
    expected = [MANIFEST_FILENAME] + [arcname for _, arcname in members]
    if names != expected or any(ORACLE_FILENAME in n or n.startswith(ORACLE_DIRNAME) for n in names):
        raise ValueError(f"model_input.zip member check failed: {names}")
    return destination
