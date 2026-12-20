"""I/O round-trips and oracle-truth isolation (P058-T007).

Covers the BOOK 9.1-9.3 / ADR-14 / ADR-17 file contracts:
bit-exact predictions CSV round-trips with SHA-256 integrity,
fail-closed validation of every malformed-input class, exact
oracle NPZ round-trips, run-directory round-trips whose
``evaluate_run`` report dicts are identical to the in-memory run,
and the isolation guarantee that the predictor-side view
(``read_run(..., with_oracle=False)`` and ``model_input.zip``)
never carries oracle truth.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from perturbationsplit.core.audit import evaluate_run
from perturbationsplit.core.baselines import (
    additive_composer,
    background_leaky,
    baseline_only,
    context_blind,
    exact_oracle,
    near_oracle,
    sign_flipped,
)
from perturbationsplit.core.generator import generate, preset_config
from perturbationsplit.core.splits import validate_split
from perturbationsplit.core.types import Preset
from perturbationsplit.io import (
    export_model_input_zip,
    read_oracle_npz,
    read_predictions_csv,
    read_run,
    read_targets_csv,
    write_oracle_npz,
    write_predictions_csv,
    write_run,
    write_targets_csv,
)

BASELINES = {
    "baseline_only": baseline_only,
    "exact_oracle": exact_oracle,
    "additive_composer": additive_composer,
    "background_leaky": background_leaky,
    "sign_flipped": sign_flipped,
    "near_oracle": near_oracle,
    "context_blind": context_blind,
}


def _small_run(preset: Preset = Preset.ADDITIVE_OOD, seed: int = 20261129):
    config = preset_config(
        preset, seed=seed, n_genes=80, n_cells_per_context_condition=8
    )
    return generate(config)


def _write_valid_predictions(tmp_path: Path, run) -> Path:
    path = tmp_path / "predictions.csv"
    write_predictions_csv(path, run, exact_oracle(run), "exact-oracle")
    return path


def _mutated(path: Path, tmp_path: Path, mutate) -> Path:
    lines = path.read_text(encoding="utf-8").splitlines()
    lines = mutate(lines)
    out = tmp_path / "mutated.csv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# --- predictions.csv: round-trip, hash, fail-closed ------------------------------


def test_predictions_round_trip_bit_exact(tmp_path: Path) -> None:
    run = _small_run()
    rng = np.random.default_rng(7)
    pred = rng.normal(0.0, 2.0, size=(len(run.targets), len(run.manifest.gene_ids)))
    # Values that stress float formatting: signed zero, subnormals,
    # repeating decimals and large magnitudes must survive exactly.
    pred[0, :6] = [-0.0, 5e-324, 1e-300, 0.1, 123456789.123456789, -1.7976931348623157e308]
    path = tmp_path / "predictions.csv"
    written_sha = write_predictions_csv(path, run, pred, "stress-model")
    read_back, model_name, sha = read_predictions_csv(path, run)
    assert np.array_equal(read_back, pred)
    assert np.array_equal(read_back.view(np.int64), pred.view(np.int64))  # bit-exact
    assert read_back.dtype == np.float64
    assert model_name == ""  # locked long format carries no model column (BOOK 9.4)
    assert sha == written_sha
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()


def test_predictions_header_is_locked_long_format(tmp_path: Path) -> None:
    run = _small_run()
    path = _write_valid_predictions(tmp_path, run)
    first_line = path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line == "context_id,condition_id,gene_id,pred_mean"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda ls: ["context_id,condition_id,gene_id"] + ls[1:], "header mismatch"),
        (lambda ls: ["context_id,condition_id,gene_id,pred_mean,extra"] + ls[1:], "header mismatch"),
        (lambda ls: ls[:-1], "row count mismatch"),
        (lambda ls: ls + [ls[1]], "duplicate row"),
        (lambda ls: ls[:2] + [ls[1]] + ls[2:], "duplicate row"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ",NaN"] + ls[2:], "must be finite"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ",inf"] + ls[2:], "must be finite"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ",-Infinity"] + ls[2:], "must be finite"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ",abc"] + ls[2:], "not numeric"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ","] + ls[2:], "invalid pred_mean"),
        (lambda ls: [ls[0]] + [ls[1].rsplit(",", 1)[0] + ",1_0"] + ls[2:], "invalid pred_mean"),
        (lambda ls: [ls[0], ls[1].rsplit(",", 1)[0]] + ls[2:], "expected 4 columns"),
        (lambda ls: [ls[0], ls[1] + ",0.5"] + ls[2:], "expected 4 columns"),
        (lambda ls: [ls[0], ls[1].replace("G0001", "G9999")] + ls[2:], "unexpected row"),
        (lambda ls: [ls[0], ls[1].replace("CTX_A", "CTX_Z")] + ls[2:], "unexpected row"),
        (lambda ls: [ls[0], ls[1].replace("CTRL", "PERT_Z")] + ls[2:], "unexpected row"),
        (lambda ls: [ls[0]], "row count mismatch"),
    ],
)
def test_predictions_read_fails_closed(tmp_path: Path, mutate, match: str) -> None:
    run = _small_run()
    valid = _write_valid_predictions(tmp_path, run)
    bad = _mutated(valid, tmp_path, mutate)
    with pytest.raises(ValueError, match=match):
        read_predictions_csv(bad, run)


def test_predictions_read_missing_and_empty_file(tmp_path: Path) -> None:
    run = _small_run()
    with pytest.raises(ValueError, match="not found"):
        read_predictions_csv(tmp_path / "nope.csv", run)
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        read_predictions_csv(empty, run)


def test_write_predictions_rejects_bad_pred(tmp_path: Path) -> None:
    run = _small_run()
    good = exact_oracle(run)
    path = tmp_path / "predictions.csv"
    with pytest.raises(ValueError, match="does not match"):
        write_predictions_csv(path, run, good[:-1], "m")
    with pytest.raises(ValueError, match="does not match"):
        write_predictions_csv(path, run, good[:, :-1], "m")
    bad = good.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        write_predictions_csv(path, run, bad, "m")
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        write_predictions_csv(path, run, bad, "m")
    with pytest.raises(ValueError, match="2-D"):
        write_predictions_csv(path, run, good[0], "m")
    with pytest.raises(ValueError, match="model_name"):
        write_predictions_csv(path, run, good, "")


# --- prediction_targets.csv --------------------------------------------------------


def test_targets_round_trip(tmp_path: Path) -> None:
    run = _small_run()
    path = tmp_path / "prediction_targets.csv"
    write_targets_csv(path, run)
    assert read_targets_csv(path) == list(run.targets)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda ls: ["context_id,condition_id"] + ls[1:], "header mismatch"),
        (lambda ls: [ls[0], ls[1].replace("EVAL", "TEST")] + ls[2:], "unknown split label"),
        (lambda ls: ls + [ls[1]], "duplicate target"),
        (lambda ls: [l for l in ls if ",CTRL," not in l], "without a CTRL target"),
        (lambda ls: [ls[0], ",PERT_A,EVAL"] + ls[2:], "non-empty"),
        (lambda ls: [ls[0]], "at least one target row"),
    ],
)
def test_targets_read_fails_closed(tmp_path: Path, mutate, match: str) -> None:
    run = _small_run()
    valid = tmp_path / "prediction_targets.csv"
    write_targets_csv(valid, run)
    bad = _mutated(valid, tmp_path, mutate)
    with pytest.raises(ValueError, match=match):
        read_targets_csv(bad)


# --- oracle NPZ ---------------------------------------------------------------------


def test_oracle_round_trip_exact(tmp_path: Path) -> None:
    run = _small_run(Preset.INTERACTION_OOD)
    path = tmp_path / "oracle_truth.npz"
    write_oracle_npz(path, run)
    loaded = read_oracle_npz(path)
    assert set(loaded) == set(run.oracle)
    for key, expected in run.oracle.items():
        assert loaded[key].dtype == expected.dtype, key
        assert np.array_equal(loaded[key], expected), key


def test_oracle_read_fails_closed(tmp_path: Path) -> None:
    run = _small_run()
    oracle = dict(run.oracle)

    def save(name: str, payload: dict) -> Path:
        path = tmp_path / name
        with open(path, "wb") as handle:
            np.savez(handle, **payload)
        return path

    missing = {k: v for k, v in oracle.items() if k != "true_delta"}
    with pytest.raises(ValueError, match="ADR-17"):
        read_oracle_npz(save("missing.npz", missing))
    with pytest.raises(ValueError, match="ADR-17"):
        read_oracle_npz(save("extra.npz", {**oracle, "surprise": np.zeros(3)}))
    with pytest.raises(ValueError, match="float64"):
        read_oracle_npz(save("f32.npz", {**oracle, "true_delta": oracle["true_delta"].astype(np.float32)}))
    nan_oracle = dict(oracle)
    bad_delta = oracle["true_delta"].copy()
    bad_delta[0, 0] = np.nan
    nan_oracle["true_delta"] = bad_delta
    with pytest.raises(ValueError, match="finite"):
        read_oracle_npz(save("nan.npz", nan_oracle))
    with pytest.raises(ValueError, match="does not match expected"):
        read_oracle_npz(save("shape.npz", {**oracle, "true_delta": oracle["true_delta"][:-1]}))
    with pytest.raises(ValueError, match="complement"):
        read_oracle_npz(save("mask.npz", {**oracle, "invariant_mask": oracle["signal_mask"]}))
    inconsistent = dict(oracle)
    shifted = oracle["target_mean"].copy()
    shifted[0, 0] += 1.0
    inconsistent["target_mean"] = shifted
    with pytest.raises(ValueError, match="inconsistent"):
        read_oracle_npz(save("shifted.npz", inconsistent))
    with pytest.raises(ValueError, match="not found"):
        read_oracle_npz(tmp_path / "absent.npz")


def test_oracle_read_rejects_pickle_payload(tmp_path: Path) -> None:
    run = _small_run()
    path = tmp_path / "pickled.npz"
    with open(path, "wb") as handle:
        np.savez(handle, **run.oracle, payload=np.array([object()], dtype=object))
    with pytest.raises(ValueError):
        read_oracle_npz(path)


# --- run directory round-trips -------------------------------------------------------


@pytest.mark.parametrize(
    "preset",
    [Preset.SPARSE_SIGNAL, Preset.BACKGROUND_DOMINANT, Preset.INTERACTION_OOD, Preset.SIGN_FLIP],
)
def test_run_round_trip_with_oracle_evaluate_identical(tmp_path: Path, preset: Preset) -> None:
    run = _small_run(preset)
    run_dir = write_run(tmp_path / "run", run)
    loaded = read_run(run_dir, with_oracle=True)
    assert loaded.oracle is not None
    assert np.array_equal(loaded.X_train, run.X_train)
    assert loaded.cell_ids == run.cell_ids
    assert np.array_equal(loaded.cell_context, run.cell_context)
    assert np.array_equal(loaded.cell_condition, run.cell_condition)
    assert loaded.targets == run.targets
    assert loaded.manifest.to_dict() == run.manifest.to_dict()
    assert loaded.split_summary() == evaluate_run(run, exact_oracle(run)).split_summary
    assert validate_split(loaded).ok
    for builder in (exact_oracle, baseline_only, additive_composer):
        pred = builder(run)
        assert evaluate_run(loaded, pred).to_dict() == evaluate_run(run, pred).to_dict()


def test_run_without_oracle_is_isolated(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    pred = exact_oracle(run)
    blind = read_run(run_dir, with_oracle=False)
    assert blind.oracle is None
    # T014/F8: blind evaluation is a clean ValueError on both run
    # representations, never a TypeError.
    with pytest.raises(ValueError, match="oracle truth required"):
        evaluate_run(blind, pred)
    with pytest.raises(ValueError, match="oracle truth required"):
        evaluate_run({"oracle": None, "targets": run.targets, "manifest": run.manifest}, pred)
    from perturbationsplit.report.json_report import build_report_dict

    with pytest.raises(ValueError, match="oracle truth required"):
        build_report_dict(blind, pred, "blind", "0" * 64)
    with pytest.raises(ValueError):
        exact_oracle(blind)
    with pytest.raises(ValueError):
        baseline_only(blind)
    # The blind view never opens the oracle file: deleting or
    # corrupting it cannot affect a with_oracle=False read, while a
    # with_oracle=True read fails closed.
    oracle_path = run_dir / "oracle" / "oracle_truth.npz"
    oracle_path.write_bytes(b"corrupt")
    assert read_run(run_dir, with_oracle=False).oracle is None
    with pytest.raises(ValueError):
        read_run(run_dir, with_oracle=True)
    oracle_path.unlink()
    assert read_run(run_dir, with_oracle=False).oracle is None
    with pytest.raises(ValueError, match="not found"):
        read_run(run_dir, with_oracle=True)


def test_write_run_without_oracle_writes_no_truth_file(tmp_path: Path) -> None:
    run = _small_run()
    blind = read_run(write_run(tmp_path / "full", run), with_oracle=False)
    run_dir = write_run(tmp_path / "blind", blind)
    assert not (run_dir / "oracle").exists()
    assert read_run(run_dir, with_oracle=False).oracle is None
    with pytest.raises(ValueError, match="not found"):
        read_run(run_dir, with_oracle=True)


def test_run_manifest_tamper_rejected(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    manifest_path = run_dir / "manifest.json"
    original = manifest_path.read_text(encoding="utf-8")

    data = json.loads(original)
    data["schema_version"] = "perturbation_split/v2"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version mismatch"):
        read_run(run_dir)

    data = json.loads(original)
    data["spec_version"] = "9.9.9"
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="spec_version mismatch"):
        read_run(run_dir)

    manifest_path.write_text(original, encoding="utf-8")
    assert read_run(run_dir).oracle is not None


def test_run_structural_tamper_rejected(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)

    obs_path = run_dir / "model_input" / "train_obs.csv"
    obs_lines = obs_path.read_text(encoding="utf-8").splitlines()
    obs_path.write_text("\n".join(obs_lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="train_obs.csv has"):
        read_run(run_dir)
    obs_path.write_text("\n".join(obs_lines) + "\n", encoding="utf-8")

    genes_path = run_dir / "model_input" / "genes.csv"
    gene_lines = genes_path.read_text(encoding="utf-8").splitlines()
    genes_path.write_text("\n".join(gene_lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="genes.csv does not match"):
        read_run(run_dir)
    genes_path.write_text("\n".join(gene_lines) + "\n", encoding="utf-8")

    (run_dir / "model_input" / "prediction_targets.csv").unlink()
    with pytest.raises(ValueError, match="missing required file"):
        read_run(run_dir)


def test_run_oracle_target_mismatch_rejected(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    oracle_path = run_dir / "oracle" / "oracle_truth.npz"
    loaded = read_oracle_npz(oracle_path)
    swapped = dict(loaded)
    contexts = loaded["target_context"].copy()
    contexts[0], contexts[-1] = contexts[-1], contexts[0]
    swapped["target_context"] = contexts
    # Keep BOOK 7.1 consistency so only the target reconstruction fails.
    swapped["target_mean"] = loaded["control_mean"][contexts] + loaded["true_delta"]
    with open(oracle_path, "wb") as handle:
        np.savez(handle, **swapped)
    with pytest.raises(ValueError, match="do not reconstruct"):
        read_run(run_dir, with_oracle=True)
    assert read_run(run_dir, with_oracle=False).oracle is None


# --- baselines through CSV -------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_baseline_predictions_csv_round_trip_evaluate_equal(tmp_path: Path, name: str) -> None:
    run = _small_run()
    pred = BASELINES[name](run)
    path = tmp_path / "predictions.csv"
    write_predictions_csv(path, run, pred, name)
    read_back, _, sha = read_predictions_csv(path, run)
    assert np.array_equal(read_back.view(np.int64), pred.view(np.int64))
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert evaluate_run(run, read_back).to_dict() == evaluate_run(run, pred).to_dict()


def test_end_to_end_run_dir_predictions_flow(tmp_path: Path) -> None:
    run = _small_run(Preset.BACKGROUND_DOMINANT)
    run_dir = write_run(tmp_path / "run", run)
    loaded = read_run(run_dir)
    pred_path = tmp_path / "predictions.csv"
    write_predictions_csv(pred_path, loaded, baseline_only(loaded), "baseline-only")
    read_back, _, _ = read_predictions_csv(pred_path, loaded)
    result = evaluate_run(loaded, read_back)
    assert result.to_dict() == evaluate_run(run, baseline_only(run)).to_dict()
    assert "BACKGROUND_DOMINATED" in result.to_dict()["failure_flags"]


# --- leak probe -------------------------------------------------------------------------


def _file_payloads(root: Path) -> dict[str, bytes]:
    payloads: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root))
        payloads[rel] = path.read_bytes()
        if path.suffix in (".npz", ".zip"):
            with zipfile.ZipFile(path) as archive:
                payloads[rel] += b"".join(archive.read(n) for n in archive.namelist())
    return payloads


def test_leak_probe_oracle_bytes_only_in_oracle_file(tmp_path: Path) -> None:
    run = _small_run(Preset.INTERACTION_OOD)
    run_dir = write_run(tmp_path / "run", run)
    payloads = _file_payloads(run_dir)
    oracle_rel = "oracle/oracle_truth.npz"
    assert oracle_rel in payloads
    truth_blobs = {
        "true_delta": np.ascontiguousarray(run.oracle["true_delta"]).tobytes(),
        "target_mean": np.ascontiguousarray(run.oracle["target_mean"]).tobytes(),
        "signal_mask": np.ascontiguousarray(run.oracle["signal_mask"]).tobytes(),
        "interaction_delta": np.ascontiguousarray(run.oracle["interaction_delta"]).tobytes(),
    }
    for name, blob in truth_blobs.items():
        assert blob in payloads[oracle_rel], f"{name} missing from oracle file"
        for rel, payload in payloads.items():
            if rel != oracle_rel:
                assert blob not in payload, f"{name} leaked into {rel}"
    # Text artifacts carry identifiers only, never truth arrays/values.
    manifest_text = payloads["manifest.json"].decode("utf-8")
    for forbidden in ("true_delta", "target_mean", "signal_mask", "omega_mask"):
        assert forbidden not in manifest_text
    targets_text = payloads["model_input/prediction_targets.csv"].decode("utf-8")
    assert targets_text.splitlines()[0] == "context_id,condition_id,split"
    allowed_tokens = (
        set(run.manifest.context_ids)
        | set(run.condition_ids)
        | {"TRAIN", "EVAL", "OOD_ADDITIVE", "OOD_INTERACTION"}
    )
    for line in targets_text.splitlines()[1:]:
        assert set(line.split(",")) <= allowed_tokens
    assert read_run(run_dir, with_oracle=False).oracle is None


def test_model_input_zip_contains_no_oracle(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    zip_path = export_model_input_zip(run_dir, tmp_path / "model_input.zip")
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        payload = b"".join(archive.read(n) for n in names)
    assert names == [
        "manifest.json",
        "model_input/train_cells.npz",
        "model_input/train_obs.csv",
        "model_input/genes.csv",
        "model_input/prediction_targets.csv",
    ]
    assert not any("oracle" in n for n in names)
    blob = np.ascontiguousarray(run.oracle["true_delta"]).tobytes()
    assert blob not in payload
    # The extracted bundle is a usable predictor-side run.
    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(extracted)
    blind = read_run(extracted, with_oracle=False)
    assert blind.oracle is None
    assert np.array_equal(blind.X_train, run.X_train)
    with pytest.raises(ValueError, match="not found"):
        read_run(extracted, with_oracle=True)


# --- T014/F7 oracle mask<->delta consistency ------------------------------------------


def test_oracle_tampered_signal_mask_rejected(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    oracle_path = run_dir / "oracle" / "oracle_truth.npz"
    loaded = read_oracle_npz(oracle_path)
    tampered = dict(loaded)
    # All-False signal mask with nonzero true deltas (invariant
    # flipped to stay complementary, so only F7 can catch it).
    tampered["signal_mask"] = np.zeros_like(loaded["signal_mask"])
    tampered["invariant_mask"] = np.ones_like(loaded["invariant_mask"])
    with open(oracle_path, "wb") as handle:
        np.savez(handle, **tampered)
    with pytest.raises(ValueError, match="signal_mask inconsistent"):
        read_run(run_dir, with_oracle=True)
    assert read_run(run_dir, with_oracle=False).oracle is None


@pytest.mark.parametrize("preset", list(Preset), ids=lambda p: p.value)
def test_oracle_mask_consistency_holds_on_all_presets(tmp_path: Path, preset) -> None:
    run = generate(preset_config(preset, n_genes=80, n_cells_per_context_condition=8))
    run_dir = write_run(tmp_path / "run", run)
    loaded = read_run(run_dir, with_oracle=True)
    assert loaded.oracle is not None
    assert np.array_equal(
        loaded.oracle["signal_mask"], loaded.oracle["true_delta"] != 0
    )


# --- T014/F9 manifest strictness + canonical zip manifest -------------------------------


def test_manifest_extra_and_missing_keys_rejected(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    manifest_path = run_dir / "manifest.json"
    original = manifest_path.read_text(encoding="utf-8")

    data = json.loads(original)
    data["true_delta_leak"] = [1.0, 2.0]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown=.*true_delta_leak"):
        read_run(run_dir)

    data = json.loads(original)
    del data["thresholds"]["background_fpr_max"]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing=.*background_fpr_max"):
        read_run(run_dir)

    data = json.loads(original)
    del data["generator_config"]["n_genes"]
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing=.*n_genes"):
        read_run(run_dir)

    # Structurally valid threshold values are local trust (range
    # checks only): a weakened-but-valid threshold still loads.
    data = json.loads(original)
    data["thresholds"]["background_fpr_max"] = 0.5
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    assert read_run(run_dir).manifest.thresholds.background_fpr_max == 0.5


def test_model_input_zip_manifest_is_canonical(tmp_path: Path) -> None:
    run = _small_run()
    run_dir = write_run(tmp_path / "run", run)
    # Reformat the on-disk manifest (same content, different bytes):
    # the zip must carry the canonical re-serialization, not these bytes.
    manifest_path = run_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_path.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    zip_path = export_model_input_zip(run_dir, tmp_path / "model_input.zip")
    with zipfile.ZipFile(zip_path) as archive:
        zipped = archive.read("manifest.json")
    canonical = (
        json.dumps(read_run(run_dir, with_oracle=False).manifest.to_dict(),
                   indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    assert zipped == canonical
    assert zipped != manifest_path.read_bytes()


# --- T014/F13 learnable_interaction persistence ------------------------------------------


def test_learnable_interaction_round_trip(tmp_path: Path) -> None:
    run = _small_run(Preset.INTERACTION_OOD)
    assert run.manifest.learnable_interaction is False
    run_dir = write_run(tmp_path / "run", run)
    loaded = read_run(run_dir, with_oracle=True)
    assert loaded.learnable_interaction is False
    assert loaded.manifest.learnable_interaction is False
    # A hand-written manifest with True loads and is respected.
    manifest_path = run_dir / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    data["learnable_interaction"] = True
    manifest_path.write_text(json.dumps(data), encoding="utf-8")
    loaded_true = read_run(run_dir, with_oracle=True)
    assert loaded_true.learnable_interaction is True
    result = evaluate_run(loaded_true, exact_oracle(loaded_true))
    combo = next(b for b in result.cell_bundles if b.condition_id == "PERT_A+PERT_B")
    assert combo.status.value == "OK"  # judged learnable, not INTERACTION_UNIDENTIFIABLE
    assert combo.metrics["ood_pearson_r"].status.value == "OK"


# --- T014/F10 CSV reader robustness ------------------------------------------------------


def test_predictions_shuffled_rows_reordered(tmp_path: Path) -> None:
    run = _small_run()
    pred = exact_oracle(run)
    ordered = tmp_path / "ordered.csv"
    write_predictions_csv(ordered, run, pred, "m")
    lines = ordered.read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(7)
    body = lines[1:]
    shuffled_body = [body[i] for i in rng.permutation(len(body))]
    shuffled = tmp_path / "shuffled.csv"
    shuffled.write_text("\n".join([lines[0]] + shuffled_body) + "\n", encoding="utf-8")
    read_back, _, _ = read_predictions_csv(shuffled, run)
    assert np.array_equal(read_back, pred)
    assert evaluate_run(run, read_back).to_dict() == evaluate_run(run, pred).to_dict()


def test_predictions_bom_blank_lines_and_padded_numbers(tmp_path: Path) -> None:
    run = _small_run()
    pred = exact_oracle(run)
    ordered = tmp_path / "ordered.csv"
    write_predictions_csv(ordered, run, pred, "m")
    lines = ordered.read_text(encoding="utf-8").splitlines()
    padded = [lines[0]]
    for line in lines[1:]:
        head, value = line.rsplit(",", 1)
        padded.append(f"{head},  {value} ")
    text = "\n\n".join(padded) + "\n\n"
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    read_back, _, _ = read_predictions_csv(bom, run)
    assert np.array_equal(read_back, pred)


def test_predictions_shuffled_duplicate_still_rejected(tmp_path: Path) -> None:
    run = _small_run()
    ordered = tmp_path / "ordered.csv"
    write_predictions_csv(ordered, run, exact_oracle(run), "m")
    lines = ordered.read_text(encoding="utf-8").splitlines()
    dup = tmp_path / "dup.csv"
    dup.write_text("\n".join([lines[0], lines[2], lines[1], lines[1]] + lines[3:]) + "\n",
                   encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate row"):
        read_predictions_csv(dup, run)
