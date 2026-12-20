"""Oracle-truth NPZ storage (P058-T007).

The oracle file carries exactly the ADR-17 frozen keys (the same
``ORACLE_KEYS`` the generator emits): ``control_mean``,
``target_mean``, ``true_delta``, ``signal_mask``,
``invariant_mask``, ``background_loadings``, ``context_effects``,
``interaction_delta``, ``omega_mask``, ``gene_ids``,
``context_ids``, ``target_context``, ``target_condition``.

Reads use ``allow_pickle=False`` and fail closed with
``ValueError`` on missing/extra keys, wrong dtypes or shapes,
non-finite values, broken mask complementarity, out-of-range
target indices, or a ``target_mean`` inconsistent with
``control_mean[target_context] + true_delta`` (BOOK 7.1). The
in-memory form is the generator's ``dict[str, NDArray]`` oracle.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from perturbationsplit.core.generator import ORACLE_KEYS

__all__ = [
    "ORACLE_KEYS",
    "OracleTruth",
    "read_oracle_npz",
    "validate_oracle",
    "write_oracle_npz",
]

# The frozen in-memory oracle form (core.generator.GeneratedRun.oracle).
OracleTruth = dict[str, NDArray[Any]]

_FLOAT_KEYS = (
    "control_mean",
    "target_mean",
    "true_delta",
    "background_loadings",
    "context_effects",
    "interaction_delta",
)
_MASK_KEYS = ("signal_mask", "invariant_mask", "omega_mask")
_ID_KEYS = ("gene_ids", "context_ids")
_INDEX_KEYS = ("target_context", "target_condition")

# BOOK 7.1 consistency tolerance, mirroring core.baselines.
_CONSISTENCY_ATOL = 1e-9


def _extract_oracle(run: Any) -> Mapping[str, Any]:
    if isinstance(run, Mapping) and "true_delta" in run and "oracle" not in run:
        return run  # bare oracle dict
    oracle = run.get("oracle") if isinstance(run, Mapping) else getattr(run, "oracle", None)
    if oracle is None:
        raise ValueError("run.oracle is required to write oracle_truth.npz")
    if not isinstance(oracle, Mapping):
        raise ValueError("run.oracle must be a mapping of oracle arrays")
    return oracle


def validate_oracle(oracle: Mapping[str, Any]) -> OracleTruth:
    """Validate an oracle mapping against the ADR-17 contract.

    Returns a normalized copy (exact dtypes, contiguous arrays) or
    raises ``ValueError`` naming the first violation.
    """
    keys = set(oracle)
    expected = set(ORACLE_KEYS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(
            f"oracle keys must be exactly the ADR-17 set; "
            f"missing={missing} extra={extra}"
        )

    out: OracleTruth = {}
    for key in _FLOAT_KEYS:
        arr = np.asarray(oracle[key])
        if arr.dtype != np.float64:
            raise ValueError(f"oracle[{key!r}] must be float64, got {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"oracle[{key!r}] must be 2-D, got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"oracle[{key!r}] must contain only finite values")
        out[key] = np.array(arr, dtype=np.float64, copy=True)
    for key in _MASK_KEYS:
        arr = np.asarray(oracle[key])
        if arr.dtype != np.bool_:
            raise ValueError(f"oracle[{key!r}] must be bool, got {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"oracle[{key!r}] must be 2-D, got shape {arr.shape}")
        out[key] = np.array(arr, dtype=bool, copy=True)
    for key in _ID_KEYS:
        arr = np.asarray(oracle[key])
        if arr.ndim != 1 or arr.dtype.kind != "U":
            raise ValueError(
                f"oracle[{key!r}] must be a 1-D unicode string array, "
                f"got dtype {arr.dtype} shape {arr.shape}"
            )
        values = [str(v) for v in arr.tolist()]
        if not values or any(not v for v in values):
            raise ValueError(f"oracle[{key!r}] must contain non-empty IDs")
        if len(set(values)) != len(values):
            raise ValueError(f"oracle[{key!r}] IDs must be unique")
        out[key] = np.array(values)
    for key in _INDEX_KEYS:
        arr = np.asarray(oracle[key])
        if arr.dtype != np.int64:
            raise ValueError(f"oracle[{key!r}] must be int64, got {arr.dtype}")
        if arr.ndim != 1:
            raise ValueError(f"oracle[{key!r}] must be 1-D, got shape {arr.shape}")
        out[key] = np.array(arr, dtype=np.int64, copy=True)

    gene_ids = out["gene_ids"]
    context_ids = out["context_ids"]
    n_genes = int(gene_ids.shape[0])
    n_contexts = int(context_ids.shape[0])
    n_targets = int(out["target_context"].shape[0])
    if n_targets < 1:
        raise ValueError("oracle must cover at least one target")

    def _require_shape(key: str, shape: tuple[int, ...]) -> None:
        if out[key].shape != shape:
            raise ValueError(
                f"oracle[{key!r}] shape {out[key].shape} does not match "
                f"expected {shape}"
            )

    _require_shape("control_mean", (n_contexts, n_genes))
    _require_shape("context_effects", (n_contexts, n_genes))
    for key in ("target_mean", "true_delta", "interaction_delta",
                "signal_mask", "invariant_mask", "omega_mask"):
        _require_shape(key, (n_targets, n_genes))
    _require_shape("target_condition", (n_targets,))
    loadings = out["background_loadings"]
    if loadings.shape[0] != n_genes or loadings.shape[1] < 1:
        raise ValueError(
            f"oracle['background_loadings'] shape {loadings.shape} must be "
            f"[n_genes={n_genes}, K>=1]"
        )

    if not np.array_equal(out["invariant_mask"], ~out["signal_mask"]):
        raise ValueError("oracle invariant_mask must be the complement of signal_mask")
    if np.any(out["omega_mask"] & ~out["signal_mask"]):
        raise ValueError("oracle omega_mask must be a subset of signal_mask")
    # T014/F7 mask<->delta consistency: S is defined by the generator
    # mask (BOOK 7.4), so a mask that disagrees with true_delta
    # would silently redefine S. The generator guarantees
    # signal_mask == (true_delta != 0) exactly (disjoint supports +
    # Omega drawn off the component union prevent cancellation;
    # verified on all six presets).
    if not np.array_equal(out["signal_mask"], out["true_delta"] != 0):
        raise ValueError(
            "oracle signal_mask inconsistent with true_delta: "
            "signal_mask must equal (true_delta != 0) exactly"
        )
    # Omega's true guarantee is one-directional: interaction_delta
    # also carries sign-flip Gamma (nonzero on signal genes where
    # omega_mask is False), so omega_mask == (interaction_delta
    # != 0) does NOT hold on sign_flip. What the generator does
    # guarantee: omega genes have nonzero interaction_delta (Omega
    # magnitudes are bounded away from 0 and drawn disjoint from
    # the Gamma support), and every nonzero interaction_delta gene
    # is a signal gene.
    if np.any(out["omega_mask"] & (out["interaction_delta"] == 0)):
        raise ValueError(
            "oracle omega_mask inconsistent with interaction_delta: "
            "omega genes must have nonzero interaction_delta"
        )
    if np.any((out["interaction_delta"] != 0) & ~out["signal_mask"]):
        raise ValueError(
            "oracle interaction_delta inconsistent with signal_mask: "
            "nonzero interaction genes must be signal genes"
        )

    target_context = out["target_context"]
    target_condition = out["target_condition"]
    if int(target_context.min()) < 0 or int(target_context.max()) >= n_contexts:
        raise ValueError("oracle['target_context'] index out of context range")
    if int(target_condition.min()) < 0:
        raise ValueError("oracle['target_condition'] index out of range")

    derived = out["control_mean"][target_context] + out["true_delta"]
    if not np.allclose(out["target_mean"], derived, rtol=0, atol=_CONSISTENCY_ATOL):
        raise ValueError(
            "oracle target_mean inconsistent with "
            "control_mean[target_context] + true_delta (BOOK 7.1)"
        )
    return out


def write_oracle_npz(path: str | Path, run: Any) -> None:
    """Validate ``run.oracle`` and write it as an ADR-17 NPZ file."""
    oracle = validate_oracle(_extract_oracle(run))
    ordered = {key: oracle[key] for key in ORACLE_KEYS}
    # Open the handle explicitly so numpy never appends a suffix.
    with open(path, "wb") as handle:
        np.savez(handle, **ordered)


def read_oracle_npz(path: str | Path) -> OracleTruth:
    """Read an oracle NPZ file with ``allow_pickle=False``.

    Fails closed with ``ValueError`` on a missing/unreadable file,
    pickle payloads, missing/extra keys, or any ADR-17 violation
    caught by :func:`validate_oracle`.
    """
    try:
        with np.load(path, allow_pickle=False) as archive:
            raw = {key: archive[key] for key in archive.files}
    except FileNotFoundError as exc:
        raise ValueError(f"oracle_truth.npz file not found: {path}") from exc
    except (ValueError, OSError, EOFError, KeyError) as exc:
        raise ValueError(f"oracle_truth.npz unreadable: {path}: {exc}") from exc
    return validate_oracle(raw)
