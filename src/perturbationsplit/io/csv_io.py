"""CSV import/export for predictions and prediction targets (P058-T007).

Contracts (frozen; ADR > PLAN > BOOK):

* ``predictions.csv`` is the BOOK section 9.3 long table with the
  fixed columns ``context_id,condition_id,gene_id,pred_mean``
  (IMPLEMENTATION_PLAN section 3.2; golden fixture
  ``fixtures/predictions.csv``). Written rows follow ``run.targets``
  order, genes in manifest ``gene_ids`` order within each target;
  the reader accepts a complete row set in any order and reorders
  it (ADR-24). The
  format carries no model column: the model label lives in the
  report (BOOK section 9.4 ``model_label``), so ``model_name`` is
  validated on write but not persisted, and read-back returns it as
  ``""`` (the caller pairs the returned ``input_sha256`` with its
  own label at report time).
* ``prediction_targets.csv`` columns are
  ``context_id,condition_id,split`` (BOOK section 9.2) with split
  labels from the ADR-10 ``SplitKind`` set.
* ``train_obs.csv`` columns are ``cell_id,context_id,condition_id``
  and ``genes.csv`` is the single column ``gene_id`` (ADR-17).

Every reader fails closed with ``ValueError`` on malformed input
(BOOK section 9.3: missing/duplicate/mismatched records, NaN/Inf,
unknown IDs, wrong column counts); mapping such failures to the
report-level ``INVALID_INPUT`` status is the report layer's job
(T008). Floats are written with ``repr`` precision so a
write/read round-trip is bit-exact for float64 values.
``input_sha256`` is the SHA-256 of the predictions.csv bytes
(ADR-14).
"""

from __future__ import annotations

import csv
import hashlib
import io as _io
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.types import (
    CONTROL_CONDITION_ID,
    Manifest,
    SplitKind,
    TargetSpec,
)

__all__ = [
    "GENES_HEADER",
    "PREDICTIONS_HEADER",
    "TARGETS_HEADER",
    "TRAIN_OBS_HEADER",
    "TargetRow",
    "read_genes_csv",
    "read_predictions_csv",
    "read_targets_csv",
    "read_train_obs_csv",
    "write_genes_csv",
    "write_predictions_csv",
    "write_targets_csv",
    "write_train_obs_csv",
]

# Brief-compatible alias: the frozen target row type is TargetSpec.
TargetRow = TargetSpec

PREDICTIONS_HEADER = ["context_id", "condition_id", "gene_id", "pred_mean"]
TARGETS_HEADER = ["context_id", "condition_id", "split"]
TRAIN_OBS_HEADER = ["cell_id", "context_id", "condition_id"]
GENES_HEADER = ["gene_id"]


# --- Run extraction (GeneratedRun / RunArtifacts / mapping forms) -------------


def _get(run: Any, name: str, default: Any = None) -> Any:
    if isinstance(run, Mapping):
        return run.get(name, default)
    return getattr(run, name, default)


def _run_targets(run: Any) -> tuple[TargetSpec, ...]:
    raw = _get(run, "targets")
    if raw is None:
        raise ValueError("run.targets is required for CSV I/O alignment")
    targets: list[TargetSpec] = []
    for target in raw:
        if isinstance(target, TargetSpec):
            targets.append(target)
        elif isinstance(target, Mapping):
            targets.append(TargetSpec.from_dict(dict(target)))
        else:
            targets.append(
                TargetSpec(
                    context_id=str(target.context_id),
                    condition_id=str(target.condition_id),
                    split=target.split
                    if isinstance(target.split, SplitKind)
                    else SplitKind(str(target.split)),
                )
            )
    if not targets:
        raise ValueError("run.targets must be non-empty")
    keys = [(t.context_id, t.condition_id) for t in targets]
    if len(set(keys)) != len(keys):
        raise ValueError("run.targets contain duplicate (context, condition) rows")
    return tuple(targets)


def _run_manifest(run: Any) -> Manifest | None:
    manifest = _get(run, "manifest")
    if manifest is None:
        return None
    if isinstance(manifest, Manifest):
        return manifest
    if isinstance(manifest, Mapping):
        return Manifest.from_dict(dict(manifest))
    raise ValueError("run.manifest must be a Manifest or a manifest mapping")


def _run_gene_ids(run: Any) -> tuple[str, ...]:
    manifest = _run_manifest(run)
    if manifest is not None:
        return tuple(manifest.gene_ids)
    oracle = _get(run, "oracle")
    if isinstance(oracle, Mapping) and "gene_ids" in oracle:
        return tuple(str(g) for g in np.asarray(oracle["gene_ids"]).tolist())
    raise ValueError(
        "run must carry a manifest (gene_ids order) or oracle gene_ids "
        "for predictions CSV alignment"
    )


# --- Low-level CSV helpers ------------------------------------------------------


def _read_csv_rows(path: str | Path, expected_header: list[str], label: str) -> list[list[str]]:
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"{label} file not found: {path}") from exc
    except OSError as exc:
        raise ValueError(f"{label} file unreadable: {path}: {exc}") from exc
    return _parse_csv_bytes(raw, expected_header, label)


def _parse_csv_bytes(raw: bytes, expected_header: list[str], label: str) -> list[list[str]]:
    try:
        # utf-8-sig: a leading UTF-8 BOM is tolerated (T014/F10).
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8: {exc}") from exc
    reader = csv.reader(_io.StringIO(text, newline=""))
    # Blank lines are skipped (T014/F10); every non-blank row is
    # still column-count checked below.
    rows = [row for row in reader if row and any(field.strip() for field in row)]
    if not rows:
        raise ValueError(f"{label} is empty: expected header {expected_header}")
    header = rows[0]
    if header != expected_header:
        raise ValueError(
            f"{label} header mismatch: expected {expected_header}, got {header}"
        )
    body = rows[1:]
    for i, row in enumerate(body, start=2):
        if len(row) != len(expected_header):
            raise ValueError(
                f"{label} line {i}: expected {len(expected_header)} columns, "
                f"got {len(row)}: {row!r}"
            )
    return body


def _write_csv(path: str | Path, header: list[str], rows: Sequence[Sequence[str]]) -> bytes:
    buffer = _io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    Path(path).write_bytes(data)
    return data


def _parse_pred_value(field: str, line: int) -> float:
    # Surrounding whitespace on numeric fields is stripped before
    # parsing (T014/F10); NaN/Inf/overflow rejection is unchanged.
    field = field.strip()
    if field == "" or "_" in field:
        raise ValueError(f"predictions.csv line {line}: invalid pred_mean {field!r}")
    try:
        value = float(field)
    except ValueError as exc:
        raise ValueError(
            f"predictions.csv line {line}: pred_mean is not numeric: {field!r}"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"predictions.csv line {line}: pred_mean must be finite, got {field!r}"
        )
    return value


# --- predictions.csv (BOOK 9.3) --------------------------------------------------


def write_predictions_csv(
    path: str | Path, run: Any, pred: Any, model_name: str
) -> str:
    """Write ``pred`` ([T, G] float64, aligned to ``run.targets``) as CSV.

    Rows are emitted in target order, genes in manifest order, with
    ``repr`` float formatting so read-back is bit-exact. ``model_name``
    must be a non-empty string; the locked long format has no model
    column (BOOK 9.4 puts the label in the report), so it is
    validated but not persisted. Returns the SHA-256 hex digest of
    the written bytes (ADR-14). Raises ``ValueError`` on shape
    mismatch or non-finite values.
    """
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model_name must be a non-empty string")
    targets = _run_targets(run)
    gene_ids = _run_gene_ids(run)
    if isinstance(pred, (str, bytes)):
        raise ValueError("pred must be a numeric [T, G] array, not a string")
    try:
        arr = np.asarray(pred, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"pred must be a numeric [T, G] array: {exc}") from exc
    if arr.ndim != 2:
        raise ValueError(f"pred must be 2-D [T, G], got shape {arr.shape}")
    expected_shape = (len(targets), len(gene_ids))
    if arr.shape != expected_shape:
        raise ValueError(
            f"pred shape {arr.shape} does not match run targets/genes "
            f"{expected_shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("pred must contain only finite values (no NaN/Inf)")
    rows: list[list[str]] = []
    for t, target in enumerate(targets):
        for g, gene_id in enumerate(gene_ids):
            rows.append(
                [target.context_id, target.condition_id, gene_id, repr(float(arr[t, g]))]
            )
    data = _write_csv(path, PREDICTIONS_HEADER, rows)
    return hashlib.sha256(data).hexdigest()


def read_predictions_csv(
    path: str | Path, run: Any
) -> tuple[NDArray[np.float64], str, str]:
    """Read and strictly validate a predictions.csv against ``run``.

    Returns ``(pred, model_name, sha256_hex)`` where ``pred`` is the
    [T, G] float64 array aligned to ``run.targets``, ``model_name``
    is ``""`` (the locked format carries no model column; see module
    docstring) and ``sha256_hex`` is the SHA-256 of the file bytes
    (ADR-14).

    Fails closed with ``ValueError`` on: wrong header; wrong column
    count; missing, extra, unknown, or duplicate
    (context_id, condition_id, gene_id) rows; non-numeric, NaN, or
    infinite ``pred_mean`` values. A complete row set in any order
    is accepted and reordered to ``run.targets`` x manifest gene
    order (T014/F10, ADR-24); UTF-8 BOM, blank lines, and padded
    numeric fields are tolerated.
    """
    targets = _run_targets(run)
    gene_ids = _run_gene_ids(run)
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise ValueError(f"predictions.csv file not found: {path}") from exc
    except OSError as exc:
        raise ValueError(f"predictions.csv file unreadable: {path}: {exc}") from exc
    sha256_hex = hashlib.sha256(raw).hexdigest()
    body = _parse_csv_bytes(raw, PREDICTIONS_HEADER, "predictions.csv")

    expected_keys: list[tuple[str, str, str]] = [
        (t.context_id, t.condition_id, gene_id)
        for t in targets
        for gene_id in gene_ids
    ]
    expected_set = set(expected_keys)
    by_key: dict[tuple[str, str, str], float] = {}
    for i, row in enumerate(body, start=2):
        key = (row[0], row[1], row[2])
        if key in by_key:
            raise ValueError(
                f"predictions.csv line {i}: duplicate row for "
                f"context={key[0]!r} condition={key[1]!r} gene={key[2]!r}"
            )
        if key not in expected_set:
            raise ValueError(
                f"predictions.csv line {i}: unexpected row "
                f"context={key[0]!r} condition={key[1]!r} gene={key[2]!r} "
                f"(not a run target/gene)"
            )
        by_key[key] = _parse_pred_value(row[3], i)
    if len(body) != len(expected_keys):
        missing = [k for k in expected_keys if k not in by_key]
        raise ValueError(
            f"predictions.csv row count mismatch: expected "
            f"{len(expected_keys)} rows ({len(targets)} targets x "
            f"{len(gene_ids)} genes), got {len(body)}; "
            f"first missing rows: {missing[:3]}"
        )
    # Complete row sets are reordered to run.targets x gene order.
    values = [by_key[key] for key in expected_keys]
    pred = np.array(values, dtype=np.float64).reshape(len(targets), len(gene_ids))
    return pred, "", sha256_hex


# --- prediction_targets.csv (BOOK 9.2, ADR-10) -----------------------------------


def write_targets_csv(path: str | Path, run: Any) -> None:
    """Write ``run.targets`` as prediction_targets.csv in target order."""
    targets = _run_targets(run)
    rows = [[t.context_id, t.condition_id, t.split.value] for t in targets]
    _write_csv(path, TARGETS_HEADER, rows)


def read_targets_csv(path: str | Path) -> list[TargetSpec]:
    """Read prediction_targets.csv, failing closed on malformed rows.

    Validates the exact header, non-empty IDs, split labels from the
    ADR-10 ``SplitKind`` set, no duplicate (context, condition)
    rows, and one CTRL target per context (ADR-10: the
    matched-control baseline of BOOK 7.3). Catalog-level split
    consistency (combinations are OOD targets) is enforced by
    ``run_store.read_run`` against the manifest.
    """
    body = _read_csv_rows(path, TARGETS_HEADER, "prediction_targets.csv")
    if not body:
        raise ValueError("prediction_targets.csv must contain at least one target row")
    targets: list[TargetSpec] = []
    seen: set[tuple[str, str]] = set()
    contexts: set[str] = set()
    ctrl_contexts: set[str] = set()
    valid_splits = {s.value for s in SplitKind}
    for i, row in enumerate(body, start=2):
        context_id, condition_id, split = row
        if not context_id or not condition_id:
            raise ValueError(
                f"prediction_targets.csv line {i}: context_id and "
                f"condition_id must be non-empty"
            )
        if split not in valid_splits:
            raise ValueError(
                f"prediction_targets.csv line {i}: unknown split label "
                f"{split!r} (expected one of {sorted(valid_splits)})"
            )
        key = (context_id, condition_id)
        if key in seen:
            raise ValueError(
                f"prediction_targets.csv line {i}: duplicate target "
                f"context={context_id!r} condition={condition_id!r}"
            )
        seen.add(key)
        contexts.add(context_id)
        if condition_id == CONTROL_CONDITION_ID:
            ctrl_contexts.add(context_id)
        targets.append(TargetSpec(context_id, condition_id, SplitKind(split)))
    missing_ctrl = sorted(contexts - ctrl_contexts)
    if missing_ctrl:
        raise ValueError(
            f"prediction_targets.csv: contexts without a CTRL target "
            f"(ADR-10): {missing_ctrl}"
        )
    return targets


# --- train_obs.csv / genes.csv (ADR-17) ------------------------------------------


def write_train_obs_csv(
    path: str | Path,
    cell_ids: Sequence[str],
    context_ids: Sequence[str],
    condition_ids: Sequence[str],
) -> None:
    """Write train_obs.csv rows (cell_id, context_id, condition_id)."""
    if not (len(cell_ids) == len(context_ids) == len(condition_ids)):
        raise ValueError("cell_ids/context_ids/condition_ids length mismatch")
    rows = [[c, x, p] for c, x, p in zip(cell_ids, context_ids, condition_ids)]
    _write_csv(path, TRAIN_OBS_HEADER, rows)


def read_train_obs_csv(
    path: str | Path,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Read train_obs.csv as (cell_ids, context_ids, condition_ids)."""
    body = _read_csv_rows(path, TRAIN_OBS_HEADER, "train_obs.csv")
    if not body:
        raise ValueError("train_obs.csv must contain at least one cell row")
    cell_ids: list[str] = []
    context_ids: list[str] = []
    condition_ids: list[str] = []
    seen: set[str] = set()
    for i, row in enumerate(body, start=2):
        cell_id, context_id, condition_id = row
        if not cell_id or not context_id or not condition_id:
            raise ValueError(
                f"train_obs.csv line {i}: cell_id, context_id and "
                f"condition_id must be non-empty"
            )
        if cell_id in seen:
            raise ValueError(f"train_obs.csv line {i}: duplicate cell_id {cell_id!r}")
        seen.add(cell_id)
        cell_ids.append(cell_id)
        context_ids.append(context_id)
        condition_ids.append(condition_id)
    return tuple(cell_ids), tuple(context_ids), tuple(condition_ids)


def write_genes_csv(path: str | Path, gene_ids: Sequence[str]) -> None:
    """Write genes.csv (single gene_id column, ADR-17)."""
    if not gene_ids:
        raise ValueError("gene_ids must be non-empty")
    _write_csv(path, GENES_HEADER, [[g] for g in gene_ids])


def read_genes_csv(path: str | Path) -> tuple[str, ...]:
    """Read genes.csv as a tuple of unique non-empty gene IDs."""
    body = _read_csv_rows(path, GENES_HEADER, "genes.csv")
    if not body:
        raise ValueError("genes.csv must contain at least one gene row")
    gene_ids = tuple(row[0] for row in body)
    if any(not g for g in gene_ids):
        raise ValueError("genes.csv: gene_id values must be non-empty")
    if len(set(gene_ids)) != len(gene_ids):
        raise ValueError("genes.csv: gene_id values must be unique")
    return gene_ids
