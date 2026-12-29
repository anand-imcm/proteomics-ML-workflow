"""Canonical recommendation eligibility, without recomputing scientific scores."""
from pathlib import Path

import numpy as np
import pandas as pd

from core.publication_utils import is_component_feature, is_true_shap_source


TRUE_SHAP_SOURCE_COUNTS = ("PositiveFoldTrueSHAPModelCount", "PositiveFinalTrueSHAPModelCount")


def require_current_recommendation_source(path: Path, prefix: str, *, task=None) -> None:
    """Refuse a canonical recommendation whose own attribution dependency is stale."""
    if path.parent.name != "biomarker_reliability" or path.name != f"{prefix}_recommended_biomarkers.csv":
        return
    from engines.report.publication_export import _device_derived_shap_exclusions

    excluded, _ = _device_derived_shap_exclusions(path.parent.parent, prefix, task)
    if "recommendation" in excluded:
        raise ValueError(f"Stale Recommendation attribution in {path}; recompute Consensus and Recommendation first.")


def eligible_selected_proteins(table, measured, limit):
    if "ComparisonGroup" in table and table["ComparisonGroup"].dropna().nunique() > 1:
        raise ValueError("Select one Recommendation comparison group before choosing biological-analysis seeds.")
    required = {"Protein", "FeatureRole", "RecommendedBiomarkerScore", "IsTrueSHAP"}
    normalized = "PositiveTrueSHAPModelCount" in table or "TrueSHAPSupportingModels" in table
    if normalized:
        required |= {"NormalizedImportance", "PositiveTrueSHAPModelCount", "TrueSHAPSupportingModels"}
    missing = required - set(table.columns)
    shap_column = next((name for name in ("MeanAbsSHAP", "MeanSHAP") if name in table), None)
    if missing or (not normalized and shap_column is None):
        raise ValueError(f"Recommendation eligibility requires true-SHAP metadata; missing {sorted(missing)} or mean absolute SHAP.")
    if limit < 0:
        raise ValueError("Selected protein limit must be nonnegative")
    rows = table.reset_index(drop=True).copy()
    flag = rows["IsTrueSHAP"].astype(str).str.lower()
    if not flag.isin(["true", "false"]).all():
        raise ValueError("IsTrueSHAP must contain explicit True/False values")
    if normalized:
        counts = pd.to_numeric(rows["PositiveTrueSHAPModelCount"], errors="raise")
        names = rows["TrueSHAPSupportingModels"].fillna("").astype(str).map(
            lambda value: [name.strip().casefold() for name in value.split(";") if name.strip()])
        if (counts.isna().any() or not np.isfinite(counts).all() or counts.lt(0).any()
                or not counts.eq(names.map(len)).all()
                or not counts.eq(names.map(lambda values: len(set(values)))).all()):
            raise ValueError("Invalid positive true-SHAP supporting-model evidence.")
        if any(column in rows for column in TRUE_SHAP_SOURCE_COUNTS):
            if not set(TRUE_SHAP_SOURCE_COUNTS).issubset(rows):
                raise ValueError("Incomplete fold/final true-SHAP supporting-model evidence.")
            split = rows[list(TRUE_SHAP_SOURCE_COUNTS)].apply(pd.to_numeric, errors="raise")
            if split.loc[counts.gt(0)].isna().any().any():
                raise ValueError("Missing fold/final true-SHAP supporting-model evidence.")
            split = split.fillna(0)
            if (not np.isfinite(split.to_numpy(dtype=float)).all() or split.lt(0).any().any()
                    or not split.eq(split.round()).all().all() or (split.max(axis=1) > counts).any()
                    or (split.sum(axis=1) < counts).any()):
                raise ValueError("Inconsistent fold/final true-SHAP supporting-model evidence.")
        if "ContributingModels" in rows:
            for index, evidence in names.items():
                contributors = rows.at[index, "ContributingModels"]
                if pd.notna(contributors):
                    model_set = {model.strip().casefold() for model in str(contributors).split(";") if model.strip()}
                    if not set(evidence) <= model_set:
                        raise ValueError("Positive true-SHAP model is outside the verified contributing scope.")
        values = pd.to_numeric(rows["NormalizedImportance"], errors="raise")
        if (values.notna() & (~np.isfinite(values) | ~values.between(0, 1))).any():
            raise ValueError("Invalid normalized recommendation importance.")
        verified = counts.gt(0) & values.notna()
    else:
        source_columns = [name for name in ("ImportanceType", "ImportanceSource") if name in rows]
        if not source_columns:
            raise ValueError("Recommendation eligibility requires attribution source metadata")
        verified = flag.eq("true")
        for name in source_columns:
            verified &= rows[name].map(is_true_shap_source)
        values = pd.to_numeric(rows[shap_column], errors="coerce")
        verified &= np.isfinite(values) & values.gt(0)
    scores = pd.to_numeric(rows["RecommendedBiomarkerScore"], errors="coerce")
    keep = (rows["FeatureRole"].eq("BIOMARKER").fillna(False) & verified & np.isfinite(scores)
            & rows["Protein"].isin(measured) & ~rows["Protein"].map(is_component_feature))
    rows = rows.loc[keep].copy()
    if rows["Protein"].duplicated().any():
        raise ValueError("Duplicate eligible recommendation protein identifiers")
    rows["NormalizedImportance" if normalized else "MeanAbsSHAP"] = values.loc[keep]
    rows["RecommendedBiomarkerScore"] = scores.loc[keep]
    order = ["RecommendedBiomarkerScore"] + (["ConfidenceScore"] if "ConfidenceScore" in rows else [])
    rows = rows.sort_values(order, ascending=False, kind="stable")
    return rows.head(limit).reset_index(drop=True), len(rows)
