"""File I/O: schema validation, prediction import, bundle export (T007).

Public surface: predictions/targets CSV (``csv_io``), oracle NPZ
storage (``oracle_store``) and run-directory storage with
oracle-truth isolation (``run_store``). All readers fail closed
with ``ValueError``; see each module for its contract anchors.
"""

from perturbationsplit.io.csv_io import (
    GENES_HEADER,
    PREDICTIONS_HEADER,
    TARGETS_HEADER,
    TRAIN_OBS_HEADER,
    TargetRow,
    read_genes_csv,
    read_predictions_csv,
    read_targets_csv,
    read_train_obs_csv,
    write_genes_csv,
    write_predictions_csv,
    write_targets_csv,
    write_train_obs_csv,
)
from perturbationsplit.io.oracle_store import (
    ORACLE_KEYS,
    OracleTruth,
    read_oracle_npz,
    validate_oracle,
    write_oracle_npz,
)
from perturbationsplit.io.run_store import (
    RunArtifacts,
    export_model_input_zip,
    read_run,
    write_run,
)

__all__ = [
    "GENES_HEADER",
    "ORACLE_KEYS",
    "PREDICTIONS_HEADER",
    "TARGETS_HEADER",
    "TRAIN_OBS_HEADER",
    "OracleTruth",
    "RunArtifacts",
    "TargetRow",
    "export_model_input_zip",
    "read_genes_csv",
    "read_oracle_npz",
    "read_predictions_csv",
    "read_run",
    "read_targets_csv",
    "read_train_obs_csv",
    "validate_oracle",
    "write_genes_csv",
    "write_oracle_npz",
    "write_predictions_csv",
    "write_run",
    "write_targets_csv",
    "write_train_obs_csv",
]
