"""Public task-interface validation; scientific model code remains unchanged."""

from __future__ import annotations

import csv
from pathlib import Path


CLASSIFICATION_MODELS = ("KNN", "RF", "NN", "SVM", "XGB", "PLSDA", "VAE", "LGBM", "LR", "MLPVAE", "GNB")
REGRESSION_MODELS = ("NN_reg", "RF_reg", "SVM_reg", "XGB_reg", "PLS_reg", "KNN_reg", "LGBM_reg", "VAE_reg", "MLPVAE_reg")
GROUP_RECOMMENDATION_SUFFIX = "recommended_group_biomarkers.csv"
GROUP_RECOMMENDATION_RECORD = "recommendation_artifact.json"
GROUP_RECOMMENDATION_CONTRACT = "group-recommendation-csv-v1"


def supported_models(task: str) -> tuple[str, ...]:
    if task == "classification":
        return CLASSIFICATION_MODELS
    if task == "regression":
        return REGRESSION_MODELS
    raise ValueError(f"Unknown scientific task: {task}")


def resolve_models(task: str, requested: list[str] | None, *, allow_all: bool = False) -> list[str]:
    supported = supported_models(task)
    if requested is None or not requested or (allow_all and len(requested) == 1 and requested[0].casefold() == "all"):
        return list(supported)
    lookup = {name.casefold(): name for name in supported}
    unknown = [name for name in requested if name.casefold() not in lookup]
    if unknown:
        raise SystemExit(
            f"ERROR: Unknown {task} model(s): {', '.join(unknown)}.\n"
            f"Supported {task} models: {', '.join(supported)}"
        )
    return [lookup[name.casefold()] for name in requested]


def require_file(path: str | Path, description: str) -> Path:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"ERROR: {description} not found: {source}")
    return source


def require_directory(path: str | Path, description: str) -> Path:
    source = Path(path).expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(f"ERROR: {description} directory not found: {source}")
    return source


def validate_tabular_input(
    path: str | Path,
    label: str,
    covariates: list[str] | None = None,
    categorical_covariates: list[str] | None = None,
    *,
    task: str | None = None,
) -> Path:
    source = require_file(path, "Input CSV")
    if label == "SampleID":
        raise SystemExit("ERROR: SampleID is an identifier, not a scientific target.")
    try:
        with source.open(newline="", encoding="utf-8-sig") as stream:
            columns = next(csv.reader(stream))
    except (OSError, UnicodeError, csv.Error, StopIteration) as exc:
        raise SystemExit(f"ERROR: Cannot read CSV header from {source}: {exc}") from exc
    if len(columns) != len(set(columns)):
        raise SystemExit(f"ERROR: Input CSV contains duplicate column names: {source}")
    if len(columns) < 2:
        raise SystemExit(f"ERROR: Input CSV must contain a target and biomarker columns: {source}")
    available = ", ".join(columns)
    if label not in columns:
        raise SystemExit(f"ERROR: Target column '{label}' does not exist.\nAvailable columns: {available}")
    if label != "Label" and "Label" in columns:
        raise SystemExit("ERROR: Input contains both the requested target and an existing 'Label' column.")
    requested = covariates or []
    categorical = categorical_covariates or []
    if len(requested) != len(set(requested)):
        raise SystemExit("ERROR: Covariate names must not be duplicated.")
    for name in [*requested, *categorical]:
        if name not in columns:
            raise SystemExit(f"ERROR: Covariate '{name}' does not exist.\nAvailable columns: {available}")
    if label in requested or "SampleID" in requested:
        raise SystemExit("ERROR: Target and SampleID cannot be covariates.")
    if not set(categorical).issubset(requested):
        raise SystemExit("ERROR: Every --categorical-covariates value must also appear in --covariates.")
    if not set(columns) - {label, "SampleID", *requested}:
        raise SystemExit("ERROR: No biomarker columns remain after assigning feature roles.")
    import pandas as pd

    try:
        from core.data_contracts import read_identity_csv

        samples = read_identity_csv(
            source, ("SampleID", label) if task == "classification" else ("SampleID",),
            usecols=list(dict.fromkeys([label, *(["SampleID"] if "SampleID" in columns else [])])),
        )
    except (OSError, ValueError) as exc:
        raise SystemExit(f"ERROR: Cannot read target and identifier columns from {source}: {exc}") from exc
    if samples.empty or samples[label].isna().any():
        raise SystemExit("ERROR: Target column must contain a non-missing value for every sample.")
    if pd.api.types.is_numeric_dtype(samples[label]):
        import numpy as np
        if not np.isfinite(samples[label].to_numpy(dtype=float)).all():
            raise SystemExit("ERROR: Numeric target values must be finite.")
    if "SampleID" in samples:
        identifiers = samples["SampleID"]
        if identifiers.isna().any() or identifiers.astype(str).str.strip().eq("").any() or identifiers.astype(str).duplicated().any():
            raise SystemExit("ERROR: SampleID values must be non-missing, non-blank and unique.")
    return source


def model_input_with_label(source: Path, label: str, outdir: str | Path, task: str, prefix: str) -> Path:
    """Apply the canonical Label-column adapter inside this task's output tree."""
    if label == "Label":
        return source
    from core.data_contracts import read_identity_csv

    model_frame = read_identity_csv(source, ("SampleID", label)).rename(columns={label: "Label"})
    target_dir = Path(outdir).resolve() / task / "input"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{prefix}_input.csv"
    model_frame.to_csv(target, index=False)
    return target
