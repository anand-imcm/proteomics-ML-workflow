from __future__ import annotations

import argparse
import glob
import json
import os
import re
import warnings
import zipfile
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
try:
    import seaborn as sns
except Exception:
    sns = None

from core.data_contracts import biomarker_fold_available, file_sha256
from core.overall_benchmark import _model_identity
from core.task_interfaces import GROUP_RECOMMENDATION_CONTRACT, GROUP_RECOMMENDATION_RECORD, GROUP_RECOMMENDATION_SUFFIX
from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    assert_protein_level_features,
    build_output_prefix,
    configure_publication_plots,
    format_effect_value,
    is_component_feature,
    is_true_shap_source,
    robust_minmax,
    set_global_seed,
    stage_task_inputs,
    task_output_dir,
    task_run_context,
)

configure_publication_plots()
import matplotlib.pyplot as plt

RECOMMENDATION_SCORE_COMPONENTS = (
    ("NormalizedImportance", "normalized protein-level model attribution or importance", 0.40),
    ("ConsensusScore", "cross-model consensus support", 0.35),
    ("StabilityScore", "biomarker reproducibility", 0.25),
)


def recommendation_score(normalized_importance, consensus_score, stability_score, *, single_model=False):
    """Apply the canonical recommendation-score equation."""
    if single_model:
        return (0.40 * normalized_importance + 0.25 * stability_score) / 0.65
    values = {
        "NormalizedImportance": normalized_importance,
        "ConsensusScore": consensus_score,
        "StabilityScore": stability_score,
    }
    return sum(weight * values[key] for key, _, weight in RECOMMENDATION_SCORE_COMPONENTS)


def recommendation_score_mathtext(*, single_model=False) -> str:
    """Return a display equation generated from the production weights."""
    if single_model:
        return r"$R_{\mathrm{recommendation}} = (0.40\,S_{\mathrm{importance}}^{\mathrm{norm}} + 0.25\,S_{\mathrm{stability}})/0.65$"
    symbols = {
        "NormalizedImportance": r"S_{\mathrm{importance}}^{\mathrm{norm}}",
        "ConsensusScore": r"S_{\mathrm{consensus}}",
        "StabilityScore": r"S_{\mathrm{stability}}",
    }
    terms = [
        rf"{weight:.2f}\,{symbols[key]}"
        for key, _, weight in RECOMMENDATION_SCORE_COMPONENTS
    ]
    return r"$R_{\mathrm{recommendation}} = " + " + ".join(terms) + "$"


def recommendation_score_definition(*, single_model=False) -> str:
    """Describe the variables in the canonical recommendation-score equation."""
    if single_model:
        return ("NormalizedImportance and StabilityScore use the same selected model. "
                "Cross-model ConsensusScore is not applicable.")
    descriptions = [
        f"{key}: {description} (weight {weight:.2f})"
        for key, description, weight in RECOMMENDATION_SCORE_COMPONENTS
    ]
    return "; ".join(descriptions) + "."


def _read_csv(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        from core.data_contracts import read_protein_evidence

        return read_protein_evidence(path)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise ValueError(f"Cannot read scientific evidence '{path}': {exc}") from exc


def _protein_col(df: pd.DataFrame) -> str | None:
    if "Protein" in df.columns:
        return "Protein"
    if "Feature" in df.columns:
        return "Feature"
    return None


def _numeric(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column in df.columns:
        return pd.to_numeric(df[column], errors="coerce").fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def _model_from_fold_file(path: str, prefix: str) -> str:
    name = Path(path).name
    name = re.sub(r"^" + re.escape(Path(prefix).name) + r"_", "", name)
    name = re.sub(r"_fold\d+.*$", "", name)
    return name


def _standardize_fold_table(path: str, prefix: str, top_n: int | None, source_priority: str) -> pd.DataFrame:
    df = _read_csv(path)
    if df is None:
        raise ValueError(f"Cannot read supplied fold biomarker evidence '{path}'.")
    _validate_supplied_identity(df, _model_from_fold_file(path, prefix), context=path)
    protein_col = _protein_col(df)
    if protein_col is None:
        raise ValueError(f"Missing protein identity column in fold biomarker evidence '{path}'.")
    if df.empty:
        return pd.DataFrame()
    if df[protein_col].isna().any() or df[protein_col].astype(str).str.strip().eq("").any():
        raise ValueError(f"Missing protein identity in fold biomarker evidence '{path}'.")
    for column in ("Rank", "ImportanceValue", "Importance"):
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all() or (column == "Rank" and (values <= 0).any()):
                raise ValueError(f"Invalid supplied attribution/rank field {column} in fold biomarker evidence '{path}'.")
    fold_match = re.search(r"_fold(\d+)_biomarkers\.csv$", Path(path).name)
    fold_column = "FoldID" if "FoldID" in df.columns else "Fold" if "Fold" in df.columns else None
    fold_values = pd.to_numeric(df[fold_column], errors="coerce") if fold_column else pd.Series(dtype=float)
    fold = int(fold_match.group(1)) if fold_match else int(fold_values.dropna().iloc[0]) if fold_values.notna().any() else 0
    for column in ("FoldID", "Fold"):
        if column in df and not _validated_folds(df[column], path).eq(fold).all():
            raise ValueError(f"Fold identity does not match biomarker filename '{path}'.")
    importance_source = (
        df["ImportanceType"].astype(str)
        if "ImportanceType" in df.columns
        else df["Importance_Source"].astype(str)
        if "Importance_Source" in df.columns
        else pd.Series(source_priority, index=df.index)
    )
    explicit_importance = _numeric(df, "ImportanceValue", np.nan)
    if explicit_importance.isna().all():
        explicit_importance = _numeric(df, "Importance", np.nan)
    explicit_shap = _numeric(df, "MeanAbsSHAP", np.nan)
    if explicit_shap.isna().all():
        explicit_shap = _numeric(df, "Global Mean", np.nan)
    if explicit_shap.isna().all():
        explicit_shap = _numeric(df, "Mean SHAP Value", np.nan)
    source_text = importance_source.map(_canonical_importance_type)
    source_text = _respect_explicit_shap_flag(df, source_text)
    true_shap = source_text.eq("SHAP")
    importance_value = explicit_importance.fillna(explicit_shap)
    supplied_values = any(name in df for name in ("ImportanceValue", "Importance", "MeanAbsSHAP", "Global Mean", "Mean SHAP Value"))
    if (supplied_values or true_shap.any()) and not np.isfinite(importance_value.to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid non-finite or missing attribution values in fold evidence '{path}'.")
    if (true_shap & importance_value.lt(0)).any():
        raise ValueError(f"Negative mean absolute SHAP in fold evidence '{path}'.")
    _validate_raw_shap_fields(df, true_shap, importance_value, path)
    out = pd.DataFrame({
        "Model": df["Model"].astype(str) if "Model" in df.columns else _model_from_fold_file(path, prefix),
        "Fold": fold,
        "Protein": df[protein_col].astype(str),
        "Rank": _numeric(df, "Rank", np.nan),
        "ImportanceValue": importance_value,
        "ImportanceType": source_text,
        "MeanSHAP": explicit_shap.where(true_shap),
        "Importance": importance_value,
        "Importance_Source": source_text,
        "AttributionScale": df.get("AttributionScale", pd.Series("", index=df.index)).fillna("").where(true_shap, ""),
        "FeatureRole": df["FeatureRole"] if "FeatureRole" in df.columns else "BIOMARKER",
    })
    out = out.loc[out["FeatureRole"].eq("BIOMARKER")].copy()
    out["Rank"] = out["Rank"].fillna(out.groupby(["Model", "Fold"]).cumcount() + 1)
    out = out.loc[~out["Protein"].map(is_component_feature).astype(bool)]
    if out.empty:
        return out
    if out["Protein"].duplicated().any():
        raise ValueError(f"Duplicate protein identity in fold biomarker evidence '{path}'.")
    assert_protein_level_features(out["Protein"].tolist(), "Fold biomarker stability")
    out = out.sort_values(["Model", "Fold", "Rank"])
    return out if top_n is None else out.groupby(["Model", "Fold"], group_keys=False).head(top_n)


def _load_fold_biomarkers(prefix: str, top_n: int | None = 200, *, optional: bool = False) -> pd.DataFrame:
    paths = sorted(glob.glob(f"{prefix}_*_fold[0-9]*_biomarkers.csv"))
    supplied_folds: dict[str, set[int]] = {}
    for path in paths:
        model = _model_identity(_model_from_fold_file(path, prefix))
        match = re.search(r"_fold(\d+)_biomarkers\.csv$", Path(path).name)
        if match is None:
            raise ValueError(f"Invalid biomarker fold filename '{path}'.")
        fold = int(match.group(1))
        if fold < 1:
            raise ValueError(f"Invalid biomarker fold identity '{path}'.")
        seen = supplied_folds.setdefault(model, set())
        if fold in seen:
            raise ValueError(f"Duplicate model/fold biomarker evidence '{path}'.")
        seen.add(fold)
    # A successful empty table still has a hash; an excluded fold has no table.
    prediction_folds_by_model = {}
    for manifest_path in sorted(glob.glob(f"{prefix}_*_manifest.json")):
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        coverage = manifest.get("evaluation_coverage")
        if coverage is None:
            continue
        model = _model_identity(manifest["model"])
        key = Path(manifest_path).name.removeprefix(f"{Path(prefix).name}_").removesuffix("_manifest.json")
        task = manifest.get("task")
        expected_task = "regression" if model.endswith("reg") else "classification"
        if _model_identity(key) != model or (model in _STABILITY_ARTIFACT_KEYS and task not in {None, expected_task}):
            raise ValueError(f"Incompatible model or task in biomarker fold manifest '{manifest_path}'.")
        if model in prediction_folds_by_model:
            raise ValueError(f"Duplicate biomarker fold plan in '{manifest_path}'.")
        prediction_folds_by_model[model] = set()
        expected, seen = set(), set()
        for record in coverage["folds"]:
            fold = record["fold"]
            if type(fold) is not int or fold < 1 or fold in seen:
                raise ValueError(f"Invalid or duplicate fold identity in '{manifest_path}'.")
            seen.add(fold)
            if record["status"] == "available":
                prediction_folds_by_model[model].add(fold)
            if not biomarker_fold_available(record):
                if "biomarkers" in record.get("artifacts", {}):
                    raise ValueError(f"Unavailable biomarker fold declares an artifact in '{manifest_path}'.")
                continue
            evidence = record["artifacts"]["biomarkers"]
            name = evidence["name"]
            path = Path(prefix).parent / name
            ending = f"_fold{fold}_biomarkers.csv"
            if (Path(name).name != name or not name.startswith(f"{Path(prefix).name}_") or not name.endswith(ending)
                    or _model_identity(_model_from_fold_file(str(path), prefix)) != model
                    or not path.is_file() or file_sha256(path) != evidence["sha256"]):
                raise ValueError(f"Missing or altered biomarker fold evidence '{path}'.")
            expected.add(fold)
        if expected != supplied_folds.get(model, set()):
            raise ValueError(f"Biomarker fold coverage does not match '{manifest_path}'.")
    for path in sorted(glob.glob(f"{prefix}_*_outer_fold_metrics.csv")):
        model = Path(path).name.removeprefix(f"{Path(prefix).name}_").removesuffix("_outer_fold_metrics.csv")
        metrics = _read_csv(path)
        if metrics is None:
            raise ValueError(f"Cannot read supplied fold metrics '{path}'.")
        _validate_supplied_identity(metrics, model, context=path)
        expected = _metric_fold_ids(metrics, path)
        identity = _model_identity(model)
        if optional and identity not in prediction_folds_by_model and identity not in supplied_folds:
            continue  # No legacy declaration or artifact establishes biomarker availability.
        audited_folds = prediction_folds_by_model.get(identity, supplied_folds.get(identity, set()))
        if expected is not None and set(expected) != audited_folds:
            raise ValueError(f"Incomplete biomarker fold coverage relative to '{path}'.")
    frames = [_standardize_fold_table(path, prefix, top_n, "EstimatorImportance") for path in paths]
    frames = [f for f in frames if not f.empty]
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    labels = {}
    for frame in frames:
        label = str(frame["Model"].iloc[0])
        labels.setdefault(_model_identity(label), label)
    for path in paths:
        label = _model_from_fold_file(path, prefix)
        labels.setdefault(_model_identity(label), label)
    if not result.empty:
        result["Model"] = result["Model"].map(lambda value: labels[_model_identity(value)])
    result.attrs["declared_fold_keys"] = [
        f"{labels[_model_identity(_model_from_fold_file(path, prefix))]}_fold"
        + re.search(r"_fold(\d+)_biomarkers\.csv$", Path(path).name).group(1)
        for path in paths
    ]
    result.attrs["model_fold_counts"] = {model: len(folds) for model, folds in supplied_folds.items()}
    result.attrs["biomarker_fold_membership"] = supplied_folds
    return result


def _fold_key(row: pd.Series) -> str:
    return f"{row['Model']}_fold{int(row['Fold'])}"


def _normalize_available(values: pd.Series) -> pd.Series:
    return robust_minmax(values.dropna()).reindex(values.index)


def _validate_raw_shap_fields(table, true_shap, importance, context):
    if "MeanAbsSHAP" not in table:
        return
    supplied = table["MeanAbsSHAP"]
    values = pd.to_numeric(supplied, errors="coerce")
    if (supplied.notna() & (~np.isfinite(values) | values.lt(0))).any():
        raise ValueError(f"Invalid MeanAbsSHAP evidence in {context}.")
    both = supplied.notna() & true_shap
    if not np.allclose(values[both], importance[both], rtol=1e-12, atol=0):
        raise ValueError(f"Conflicting MeanAbsSHAP and importance evidence in {context}.")


def _offdiag_mean(df: pd.DataFrame) -> float:
    values = _offdiag_values(df)
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _offdiag_values(df: pd.DataFrame) -> np.ndarray:
    if df.empty or df.shape[0] < 2:
        return np.array([], dtype=float)
    arr = df.to_numpy(dtype=float)
    return arr[np.triu_indices_from(arr, k=1)]


def _plot_heatmap(df: pd.DataFrame, title: str, out: str, vmin: float = -1.0, vmax: float = 1.0) -> None:
    if df.empty or "Status" in df.columns:
        return
    fig, ax = plt.subplots(
        figsize=(min(14.0, max(7.0, 0.14 * df.shape[1])), min(12.0, max(5.0, 0.14 * df.shape[0])))
    )
    if sns is not None:
        sns.heatmap(
            df,
            vmin=vmin,
            vmax=vmax,
            cmap="vlag",
            square=True,
            xticklabels=False,
            yticklabels=False,
            cbar_kws={"shrink": 0.72, "pad": 0.02},
            ax=ax,
        )
    else:
        image = ax.imshow(df.to_numpy(dtype=float), vmin=vmin, vmax=vmax, cmap="coolwarm")
        plt.colorbar(image, ax=ax, shrink=0.75)
    max_labels = 24
    x_step = max(1, int(np.ceil(df.shape[1] / max_labels)))
    y_step = max(1, int(np.ceil(df.shape[0] / max_labels)))
    x_positions = np.arange(0, df.shape[1], x_step)
    y_positions = np.arange(0, df.shape[0], y_step)
    ax.set_xticks(x_positions + 0.5 if sns is not None else x_positions)
    ax.set_xticklabels([str(df.columns[index]) for index in x_positions], rotation=90, fontsize=6.5)
    ax.set_yticks(y_positions + 0.5 if sns is not None else y_positions)
    ax.set_yticklabels([str(df.index[index]) for index in y_positions], fontsize=6.5)
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(out, dpi=300)
    plt.close(fig)


def _plot_bar(
    df: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    out: str,
    top: int = 30,
    subtitle: str | None = None,
    x_label: str | None = None,
    display_names: dict[str, str] | None = None,
) -> None:
    if df.empty:
        return
    values = pd.to_numeric(df[x], errors="raise")
    if np.isinf(values).any():
        raise ValueError(f"Non-finite values in '{x}'.")
    plot_df = df.loc[values.notna()].head(top).copy().iloc[::-1]
    if plot_df.empty:
        return
    fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.28 * len(plot_df))))
    labels = plot_df[y].astype(str)
    bars = ax.barh(labels.map(display_names or {}).fillna(labels), plot_df[x], color="#4C78A8")
    ax.set_xlabel(x_label or x)
    ax.set_ylabel("")
    fig.suptitle(title, y=0.985, fontsize=14, fontweight="bold")
    if subtitle:
        fig.text(0.125, 0.935, subtitle, ha="left", va="top", fontsize=9)
    values = pd.to_numeric(plot_df[x], errors="raise").to_numpy(dtype=float)
    max_value = float(np.nanmax(np.abs(values))) if len(values) else 0.0
    offset = max(max_value * 0.01, 1e-9)
    for bar, value in zip(bars, values):
        ax.text(value + offset, bar.get_y() + bar.get_height() / 2, format_effect_value(value), va="center", fontsize=8.5)
    ax.set_xlim(0, max_value * 1.20 if max_value > 0 else 1.0)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out)
    plt.close(fig)


def _plot_consensus_bar(df: pd.DataFrame, out: str, contributing_models: int, *, display_names=None) -> None:
    if df.empty:
        return
    plot_df = df.loc[df["ConsensusScore"].notna()].head(30).copy().iloc[::-1]
    if plot_df.empty:
        return
    values = pd.to_numeric(plot_df["ConsensusScore"], errors="raise").to_numpy(dtype=float)
    support = pd.to_numeric(plot_df["NumberSupportingModels"], errors="raise").to_numpy(dtype=int)
    frequency = pd.to_numeric(plot_df["SupportFrequency"], errors="raise").to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.4, max(4.2, 0.30 * len(plot_df))))
    labels = plot_df["Protein"].astype(str)
    bars = ax.barh(labels.map(display_names or {}).fillna(labels), values, color="#4C78A8")
    max_value = float(np.nanmax(values)) if len(values) else 0.0
    offset = max(max_value * 0.012, 1e-9)
    for bar, score, count, fraction in zip(bars, values, support, frequency):
        label = f"{format_effect_value(score)} | {count}/{contributing_models} ({fraction:.0%})"
        ax.text(score + offset, bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=8.2)
    ax.set_xlabel("Consensus score")
    ax.set_ylabel("")
    ax.set_xlim(0, max_value * 1.42 if max_value > 0 else 1.0)
    fig.suptitle("Consensus Biomarker Ranking", y=0.985, fontsize=14, fontweight="bold")
    fig.text(
        0.125,
        0.935,
        f"Support across {contributing_models} evaluated selections; importance and rank use numerical evidence.",
        ha="left",
        va="top",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    plt.savefig(out)
    plt.close(fig)


def _safe_model_name(value: object) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return cleaned or "model"


_STABILITY_ARTIFACT_KEYS = {
    "randomforest": "random_forest", "xgboost": "xgboost", "lightgbm": "lightgbm",
    "logisticregression": "logistic_regression", "svm": "svm", "knn": "knn",
    "gaussiannb": "gaussiannb", "neuralnetwork": "neural_network",
    "plsda": "plsda", "vae": "vae", "vaemlp": "vaemlp",
    "randomforestreg": "random_forest_reg", "xgboostreg": "xgboost_reg",
    "lightgbmreg": "lightgbm_reg", "svmreg": "svm_reg", "knnreg": "knn_reg",
    "neuralnetworkreg": "neural_network_reg", "plsreg": "pls_reg",
    "vaereg": "vae_reg", "mlpinvaereg": "vaemlp_reg",
}


def stability_artifact_key(model: object) -> str:
    return _STABILITY_ARTIFACT_KEYS.get(_model_identity(model), _safe_model_name(model))


def _validate_supplied_identity(df: pd.DataFrame, model: str, task: str | None = None, *, context: str = "importance table") -> None:
    identity = _model_identity(model)
    if task is None:
        if identity in {"randomforest", "xgboost", "lightgbm", "logisticregression", "neuralnetwork", "gaussiannb", "knn", "svm", "plsda", "vae", "vaemlp"}:
            task = "classification"
        elif identity in {"randomforestreg", "xgboostreg", "lightgbmreg", "neuralnetworkreg", "knnreg", "svmreg", "plsreg", "vaereg", "mlpinvaereg"}:
            task = "regression"
    for column, expected, normalize in (
        ("Model", model, _model_identity),
        ("Task", task, lambda value: str(value).strip().lower()),
    ):
        if column in df and expected is not None:
            values = df[column]
            if values.isna().any() or not values.map(normalize).eq(normalize(expected)).all():
                raise ValueError(f"Incompatible {column} identity in '{context}'.")


def _validated_folds(values: pd.Series, context: str, *, unique: bool = False) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if (
        not np.isfinite(numeric.to_numpy(dtype=float)).all()
        or (numeric < 1).any() or (numeric % 1 != 0).any()
        or (unique and numeric.duplicated().any())
    ):
        raise ValueError(f"Invalid or duplicate fold identifiers in '{context}'.")
    return numeric.astype(int)


def _metric_fold_ids(df: pd.DataFrame, context: str) -> pd.Series | None:
    folds = None
    for column in ("Fold", "FoldID"):
        if column in df:
            current = _validated_folds(df[column], context, unique=True)
            if folds is not None and not current.equals(folds):
                raise ValueError(f"Inconsistent fold identifier columns in '{context}'.")
            folds = current
    return folds


def _respect_explicit_shap_flag(df: pd.DataFrame, source: pd.Series) -> pd.Series:
    result = source.copy()
    for column in ("ImportanceType", "Importance_Source", "ImportanceSource"):
        if column in df:
            agrees = df[column].map(_canonical_importance_type).eq("SHAP")
            result = result.mask(result.eq("SHAP") & ~agrees, "ModelSpecificImportance")
    if "IsTrueSHAP" in df:
        flags = df["IsTrueSHAP"].astype(str).str.strip().str.lower()
        true_values, false_values = {"true", "1", "1.0", "yes"}, {"false", "0", "0.0", "no"}
        if not flags.isin(true_values | false_values).all():
            raise ValueError("Invalid explicit IsTrueSHAP provenance values.")
        result = result.mask(result.eq("SHAP") & flags.isin(false_values), "ModelSpecificImportance")
    return result


def _reliability_display_names(prefix, proteins, *, rejected=None):
    directory = Path(prefix).resolve().parent
    if directory.name != "biomarker_reliability":
        return {}
    from engines.report.publication_export import _publication_display_names

    return _publication_display_names(directory.parent, proteins, prefix=Path(prefix).name, offline=True,
                                      rejected_shap=rejected)


def _plot_model_stability_bars(folds: pd.DataFrame, prefix: str, top: int = 20) -> None:
    if folds.empty or not {"Model", "FoldKey", "Protein"}.issubset(folds.columns):
        return
    display_names = _reliability_display_names(prefix, folds["Protein"])
    for model, group in folds.groupby("Model"):
        fold_count = max(1, folds.attrs.get("model_fold_counts", {}).get(_model_identity(model), group["FoldKey"].nunique()))
        model_freq = _stability_frequency(group, fold_count)
        model_freq["TopMarkerStabilityScore"] = model_freq["StabilityScore"]
        model_freq = model_freq.sort_values(["TopMarkerStabilityScore", "Frequency", "MeanImportance"], ascending=False)
        safe = stability_artifact_key(model)
        model_freq.to_csv(f"{prefix}_{safe}_top_marker_stability.csv", index=False)
        _plot_bar(
            model_freq,
            "TopMarkerStabilityScore",
            "Protein",
            f"{str(model).replace('_', ' ').title()} Top-marker Stability",
            f"{prefix}_{safe}_top_marker_stability.png",
            top=top,
            subtitle="Outer-fold support and rank stability for this model's top markers.",
            x_label="Top-marker stability score",
            display_names=display_names,
        )


_EVIDENCE_TEXT = frozenset("""
    Protein Feature Model FoldKey SupportingModels ConsensusSupportingModels
    ImportanceSource Importance_Source ImportanceType AttributionSource AttributionScale
    FoldAttributionScale FinalAttributionScale FoldImportanceSource FinalImportanceSource
    AttributionScope FeatureRole ImportanceBasis TrueSHAPSupportingModels
    ComparisonGroup AnalysisMode ContributingModels PerformanceSelectedModels Task
""".split())
_EVIDENCE_FLAGS = frozenset("""
    IsTrueSHAP Recommended RecommendedCandidate HasPositiveTrueSHAPEvidence
    HasPositiveFoldTrueSHAPEvidence HasPositiveFinalTrueSHAPEvidence
""".split())
_EVIDENCE_COUNTS = frozenset("""
    Fold Frequency NumberSupportingModels EvaluatedBiomarkerFolds BiomarkerFoldSupportCount
    FoldEvidenceModels EvaluatedSelectionModels EvaluatedAttributionModels AttributionModelCount
    ConsensusNumberSupportingModels PositiveTrueSHAPModelCount ValidAttributionFolds
    ValidTrueSHAPFolds FoldAttributionModelCount FinalAttributionModelCount
    PositiveFoldTrueSHAPModelCount PositiveFinalTrueSHAPModelCount
""".split())


def _empty_evidence(columns):
    return pd.DataFrame({
        name: pd.Series(dtype=("object" if name in _EVIDENCE_TEXT else
                               "boolean" if name in _EVIDENCE_FLAGS else
                               "Int64" if name in _EVIDENCE_COUNTS else "float64"))
        for name in columns
    })


def _remove_owned_reliability_figures(prefix, stems):
    from core.publication_utils import PLOT_FORMATS

    base = Path(prefix)
    for stem in stems:
        for suffix in (*PLOT_FORMATS, "tif", "figure-formats.json"):
            owned = base.with_name(f"{base.name}_{stem}.{suffix}")
            alias = base.with_name(f"{stem}.{suffix}")
            if owned.is_file() and alias.is_file() and file_sha256(owned) == file_sha256(alias):
                alias.unlink()
            owned.unlink(missing_ok=True)


def _stability_frequency(folds, evaluated_folds):
    columns = ["Model", "FoldKey", "Protein", "Rank", "ImportanceValue", "Importance_Source", "AttributionScale"]
    folds = folds.reindex(columns=columns).copy()
    comparable = (folds["Model"].nunique() <= 1 and folds["Importance_Source"].nunique() <= 1
                  and folds["AttributionScale"].fillna("").nunique() <= 1)
    if not comparable:
        folds["_ScaledImportance"] = folds.groupby("FoldKey")["ImportanceValue"].transform(_normalize_available)
    else:
        folds["_ScaledImportance"] = folds["ImportanceValue"]
    # Keep fold-based selection denominators, but give each model one
    # contribution to the relative-importance component.
    importance = folds.groupby(["Model", "Protein"])["_ScaledImportance"].mean().groupby("Protein").mean()
    freq = folds.groupby("Protein").agg(
        Frequency=("FoldKey", "nunique"),
        MeanRank=("Rank", "mean"),
        RankSD=("Rank", "std"),
        MeanImportance=("ImportanceValue", "mean"),
        NumberSupportingModels=("Model", "nunique"),
        SupportingModels=("Model", lambda s: ";".join(sorted(set(map(str, s))))),
        Importance_Source=("Importance_Source", lambda s: ";".join(sorted(set(map(str, s))))),
    ).reset_index()
    freq["EvaluatedBiomarkerFolds"] = evaluated_folds
    if not comparable:
        freq["MeanImportance"] = np.nan
    freq["Feature"] = freq["Protein"]
    freq["SupportFrequency"] = freq["Frequency"] / max(1, evaluated_folds)
    freq["SelectionFrequency"] = freq["SupportFrequency"]
    freq["Selection_Frequency"] = freq["SupportFrequency"]
    relative = freq["Protein"].map(importance)
    if comparable:
        relative = _normalize_available(relative)
    freq["NormalizedImportance"] = relative
    freq["BiomarkerStabilityScore"] = 0.60 * freq["SupportFrequency"] + 0.25 * relative + 0.15 * (1 - robust_minmax(freq["MeanRank"]))
    if evaluated_folds < 2:
        freq["BiomarkerStabilityScore"] = np.nan
    freq["StabilityScore"] = freq["BiomarkerStabilityScore"]
    freq["Biomarker_Stability_Score"] = freq["BiomarkerStabilityScore"]
    freq["ImportanceSource"] = freq["Importance_Source"]
    freq["IsTrueSHAP"] = freq["ImportanceSource"].eq("SHAP")
    freq["MeanSHAP"] = freq["MeanImportance"].where(freq["IsTrueSHAP"])
    freq = freq.sort_values(["BiomarkerStabilityScore", "Frequency", "MeanImportance"], ascending=False)
    return _empty_evidence(freq.columns) if freq.empty else freq


def run_stability(prefix: str, top_n: int = 200) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folds = _load_fold_biomarkers(prefix, top_n=top_n, optional=True)
    if folds.empty and not folds.attrs.get("declared_fold_keys"):
        base = Path(prefix)
        model_stems = {path.name[len(base.name) + 1:].split(".", 1)[0]
                       for path in base.parent.glob(f"{base.name}_*_top_marker_stability.*")}
        _remove_owned_reliability_figures(
            prefix, {"stability_heatmap", "jaccard_matrix", "rank_correlation_matrix", "biomarker_frequency_plot",
                     *model_stems},
        )
        for stem in ("jaccard_matrix", "spearman_rank_correlation_matrix", "kendall_tau_matrix", *model_stems):
            base.with_name(f"{base.name}_{stem}.csv").unlink(missing_ok=True)
        empty = pd.DataFrame([{"Status": "No outer-fold biomarker records were found."}])
        empty.to_csv(f"{prefix}_stability_matrix.csv", index=False)
        empty.to_csv(f"{prefix}_biomarker_frequency.csv", index=False)
        empty.to_csv(f"{prefix}_biomarker_stability_summary.csv", index=False)
        return empty, empty, empty

    if folds.empty:
        folds = folds.reindex(columns=["Model", "Fold", "Protein", "Rank", "ImportanceValue", "Importance_Source"])
        folds["FoldKey"] = pd.Series(dtype=str)
    else:
        folds["FoldKey"] = folds.apply(_fold_key, axis=1)
    models = set(folds["Model"]) | set(folds.attrs.get("model_fold_counts", {}))
    if _mixed_attribution_sources(prefix, None, models, require_provenance=False):
        _plot_model_stability_bars(folds, prefix)
        empty = pd.DataFrame()
        summary = pd.DataFrame([{"Metric": "Status", "Value": "No shared Stability: model data sources are incompatible."}])
        for suffix in ("stability_matrix", "jaccard_matrix", "spearman_rank_correlation_matrix", "kendall_tau_matrix"):
            empty.to_csv(f"{prefix}_{suffix}.csv")
        _stability_frequency(folds.iloc[0:0], 0).to_csv(f"{prefix}_biomarker_frequency.csv", index=False)
        summary.to_csv(f"{prefix}_biomarker_stability_summary.csv", index=False)
        return empty, empty, summary
    fold_keys = sorted(set(folds["FoldKey"]) | set(folds.attrs.get("declared_fold_keys", [])))
    jaccard = pd.DataFrame(np.eye(len(fold_keys)), index=fold_keys, columns=fold_keys)
    spearman = pd.DataFrame(np.nan, index=fold_keys, columns=fold_keys)
    kendall = pd.DataFrame(np.nan, index=fold_keys, columns=fold_keys)
    rank_maps = {key: folds.loc[folds["FoldKey"] == key, ["Protein", "Rank"]].set_index("Protein")["Rank"].to_dict() for key in fold_keys}
    for i, a in enumerate(fold_keys):
        for b in fold_keys[i:]:
            set_a = set(rank_maps[a])
            set_b = set(rank_maps[b])
            union = set_a | set_b
            inter = set_a & set_b
            jaccard.loc[a, b] = jaccard.loc[b, a] = len(inter) / len(union) if union else 0.0
            if len(inter) >= 2:
                common = sorted(inter)
                ra = [rank_maps[a][p] for p in common]
                rb = [rank_maps[b][p] for p in common]
                if not np.isfinite(ra).all() or not np.isfinite(rb).all():
                    raise ValueError(f"Invalid non-finite fold ranks: {a}, {b}.")
                if len(set(ra)) > 1 and len(set(rb)) > 1:
                    spearman.loc[a, b] = spearman.loc[b, a] = float(spearmanr(ra, rb).correlation)
                    kendall.loc[a, b] = kendall.loc[b, a] = float(kendalltau(ra, rb).correlation)

    freq = _stability_frequency(folds, len(fold_keys))
    summary = pd.DataFrame(
        {
            "Metric": ["Mean Jaccard", "Mean Spearman", "Mean Kendall Tau", "Biomarker Stability Score", "Fold Records", "Unique Biomarkers"],
            "Value": [_offdiag_mean(jaccard), _offdiag_mean(spearman), _offdiag_mean(kendall), float(freq["BiomarkerStabilityScore"].mean()), int(len(folds)), int(len(freq))],
        }
    )
    for name, matrix in (("Spearman", spearman), ("Kendall Tau", kendall)):
        values = _offdiag_values(matrix)
        valid = int(np.isfinite(values).sum())
        summary.loc[len(summary)] = [f"{name} Valid Fold Pairs", valid]
        summary.loc[len(summary)] = [f"{name} Undefined Fold Pairs", int(values.size - valid)]
    summary.loc[len(summary)] = ["Successful Fold Artifacts", len(fold_keys)]
    jaccard.to_csv(f"{prefix}_stability_matrix.csv")
    jaccard.to_csv(f"{prefix}_jaccard_matrix.csv")
    spearman.to_csv(f"{prefix}_spearman_rank_correlation_matrix.csv")
    kendall.to_csv(f"{prefix}_kendall_tau_matrix.csv")
    freq.to_csv(f"{prefix}_biomarker_frequency.csv", index=False)
    summary.to_csv(f"{prefix}_biomarker_stability_summary.csv", index=False)
    if len(fold_keys) >= 2:
        _plot_heatmap(jaccard, "Stability Heatmap", f"{prefix}_stability_heatmap.png", vmin=0.0, vmax=1.0)
        _plot_heatmap(jaccard, "Jaccard Matrix", f"{prefix}_jaccard_matrix.png", vmin=0.0, vmax=1.0)
        _plot_heatmap(spearman, "Rank Correlation Matrix", f"{prefix}_rank_correlation_matrix.png")
    _plot_bar(freq, "BiomarkerStabilityScore", "Protein", "Biomarker Frequency", f"{prefix}_biomarker_frequency_plot.png",
              subtitle="Top biomarkers ranked by outer-fold stability score.",
              display_names=_reliability_display_names(prefix, freq["Protein"]))
    _plot_model_stability_bars(folds, prefix)
    return jaccard, freq, summary


_CONSENSUS_METRICS = {
    "classification": (("AUC", "AUC", False, True), ("weighted_F1", "WeightedF1", False, False)),
    "regression": (("RMSE", "RMSE", True, False), ("MAE", "MAE", True, False), ("R2", "R2", False, True)),
}


def _consensus_metric(df: pd.DataFrame, column: str, context: str, *, undefined_allowed: bool = False) -> pd.Series:
    values = pd.to_numeric(df[column], errors="raise")
    if np.isinf(values.to_numpy(dtype=float)).any() or (not undefined_allowed and values.isna().any()):
        raise ValueError(f"Invalid {column} evidence for consensus in '{context}'.")
    return values


def _fold_consensus_scores(predictions, task, fold_dtypes):
    from sklearn.metrics import f1_score
    from core.overall_benchmark import _oof_auc_from_predictions
    from core.sample_feasibility import regression_oof_scores

    if task == "classification":
        if not {"Original Label", "Predicted Label"}.issubset(predictions) or not any(
                name.startswith("Probability_") for name in predictions):
            raise ValueError("Verified classification OOF lacks its labels or probability class axis.")
        auc, _ = _oof_auc_from_predictions(predictions, fold_dtypes=fold_dtypes)
        return {"AUC": auc, "WeightedF1": float(f1_score(predictions["Original Label"].astype(str),
                predictions["Predicted Label"].astype(str), average="weighted", zero_division=0))}
    actual = next((name for name in ("Original Label", "Actual Value") if name in predictions), None)
    predicted = next((name for name in ("Predicted Label", "Predicted Value") if name in predictions), None)
    if actual is None or predicted is None:
        raise ValueError("Verified regression OOF lacks its target or prediction column.")
    y_true = pd.to_numeric(predictions[actual], errors="raise").to_numpy(dtype=float)
    y_pred = pd.to_numeric(predictions[predicted], errors="raise").to_numpy(dtype=float)
    return regression_oof_scores(y_true, y_pred)


def _verified_consensus_models(prefix, task, model_folds, *, audit=None):
    from core.overall_benchmark import (
        _benchmark_prediction_paths, _fold_ids, _oof_descriptive_scope, _oof_evaluation_design, _oof_targets, _probability_fold_dtypes,
        _read_pooled_prediction_csv, _record_source_targets,
    )
    from core.data_contracts import outer_training_memberships

    base = Path(prefix)
    manifests, deferred = {}, []
    missing_fold_metrics = False
    for path in sorted(base.parent.glob(f"{base.name}_*_manifest.json")):
        key = path.name.removeprefix(f"{base.name}_").removesuffix("_manifest.json")
        identity = _model_identity(key)
        if identity not in model_folds and identity not in _STABILITY_ARTIFACT_KEYS:
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(manifest, dict) or _model_identity(manifest.get("model", "")) != identity
                or manifest.get("task") != task):
            raise ValueError(f"Incompatible Consensus model/task manifest '{path}'.")
        if identity in manifests:
            raise ValueError(f"Duplicate Consensus fold provenance for {key}.")
        manifests[identity] = (path, manifest)
        coverage = manifest.get("evaluation_coverage")
        if identity not in model_folds and coverage is not None:
            if isinstance(coverage, dict) and coverage.get("status") in {"COMPLETE_OOF", "PARTIAL_VALID_OOF"} and audit is not None:
                deferred.append(f"Missing metrics for declared OOF evaluation in '{path}'.")
                missing_fold_metrics = True
            elif not isinstance(coverage, dict) or coverage.get("status") != "UNAVAILABLE_OOF":
                raise ValueError(f"Missing metrics for declared OOF evaluation in '{path}'.")
            else:
                _read_pooled_prediction_csv(base.parent, base.name, task=task, model=identity)

    designs, source_targets, model_records = {}, {}, {}
    known_targets, known_sources, known_class_axes = set(), set(), set()
    for path, manifest in manifests.values():
        source_scope = _oof_descriptive_scope(manifest, path)
        if source_scope is not None:
            known_sources.add(source_scope[0])
        roles = (manifest.get("preprocessing") or {}).get("feature_roles") or {}
        if roles.get("target") is not None:
            known_targets.add(roles["target"])
    for model, metric_folds in model_folds.items():
        path, manifest = manifests.get(model, (None, {}))
        coverage = manifest.get("evaluation_coverage")
        source_scope = _oof_descriptive_scope(manifest, path)
        model_records[model] = {"scope": source_scope, "fold_scores": None}
        if (audit is not None and isinstance(coverage, dict) and coverage.get("status") in {"COMPLETE_OOF", "PARTIAL_VALID_OOF"}
                and not any(not candidate.name.endswith("_full_data_predictions.csv")
                            for candidate in _benchmark_prediction_paths(base.parent, base.name, model))):
            deferred.append(f"Missing OOF predictions for declared Consensus evaluation in '{path}'.")
            continue
        table = _read_pooled_prediction_csv(base.parent, base.name, task=task, model=model)
        if table is not None:
            targets = _oof_targets(table, task)
            if targets is not None:
                _record_source_targets(targets, manifest, task, model, source_targets, path)
        if table is None or "Fold" not in table or metric_folds is None:
            if coverage is not None:
                raise ValueError(f"Declared Consensus OOF lacks predictions or fold metric identities: '{path}'.")
            continue
        folds = _fold_ids(table["Fold"], str(path))
        if set(folds) != set(metric_folds):
            raise ValueError(f"Consensus metric folds do not match verified OOF in '{path}'.")
        class_axis = tuple(c for c in table if c.startswith("Probability_"))
        if coverage is not None and task == "classification" and class_axis:
            known_class_axes.add(frozenset(class_axis))
        paired_design = _oof_evaluation_design(manifest, path, class_axis)
        design = _oof_descriptive_scope(manifest, path, class_axis)
        targets = _oof_targets(table, task)
        if targets is None:
            if coverage is not None:
                raise ValueError(f"Missing sample/target identity in '{path}'.")
            continue
        dtype_evidence = _probability_fold_dtypes(base.parent, base.name, table) if task == "classification" else None
        if dtype_evidence is not None and set(dtype_evidence) != set(folds.astype(str)):
            raise ValueError(f"Inconsistent OOF probability fold provenance in '{path}'.")
        scores = {}
        fold_records = coverage["folds"] if coverage is not None else [
            {"fold": fold, "status": "available", "test_sample_ids": table.loc[folds.eq(fold), "SampleID"]}
            for fold in sorted(set(folds))
        ]
        for record in fold_records:
            if record["status"] != "available":
                continue
            fold = record["fold"]
            dtype = None if dtype_evidence is None else {str(fold): dtype_evidence[str(fold)]}
            membership = frozenset(record["test_sample_ids"])
            scores[membership] = (fold, _fold_consensus_scores(table.loc[folds.eq(fold)], task, dtype))
        if coverage is not None:
            model_records[model]["fold_scores"] = scores
        training = outer_training_memberships(coverage, str(path)) if paired_design else {}
        if design is not None:
            designs.setdefault(design, {})[model] = {"scores": scores, "training": training}
    if audit is not None:
        if len(known_sources) > 1 or len(known_targets) > 1 or len(known_class_axes) > 1:
            raise ValueError("Unified Consensus cannot mix independent datasets or targets, including incompatible class axes.")
        audit["models"] = model_records
        audit["input_sha256"] = next(iter(known_sources), None)
        audit["deferred"] = deferred
        audit["missing_fold_metrics"] = missing_fold_metrics
    return designs


def _comparison_groups(design, specs):
    """The caller already groups verified same-source, compatible outcomes."""
    return [tuple(sorted(design))] if len(design) > 1 else []


def _compare_consensus_group(group, members, specs, group_id, source_digest):
    from core.sample_feasibility import summarize_fold_metric

    def paired_memberships(model):
        return {(ids, group[model].get("training", {}).get(fold)) for ids, (fold, _) in group[model]["scores"].items()
                if group[model].get("training", {}).get(fold) is not None}

    shared = {ids for ids, _ in set.intersection(*(paired_memberships(model) for model in members))}
    rows = {model: {"ComparisonGroup": group_id, "InputSHA256": source_digest,
                    "CommonFolds": len(shared), "CommonSamples": sum(map(len, shared)),
                    "CommonFoldIDs": ";".join(map(str, sorted(group[model]["scores"][ids][0] for ids in shared))),
                    "ComparisonBasis": "all_valid_model_folds", "SelectedWithinGroup": False}
            for model in members}
    thresholds = {}
    for _, metric, minimize, _ in specs:
        for model in members:
            scores = group[model]["scores"]
            usable = [(fold, values[metric]) for fold, values in scores.values() if np.isfinite(values[metric])]
            mean, sd, count = summarize_fold_metric([value for _, value in usable])
            rows[model].update({f"Mean{metric}": mean, f"SD{metric}": sd, f"Valid{metric}Folds": count,
                                f"{metric}FoldIDs": ";".join(map(str, sorted(fold for fold, _ in usable)))})
        defined = [row for row in rows.values() if np.isfinite(row[f"Mean{metric}"])]
        if defined:
            best_mean = (min if minimize else max)(row[f"Mean{metric}"] for row in defined)
            best = next((row for row in defined if row[f"Mean{metric}"] == best_mean
                         and np.isfinite(row[f"SD{metric}"])), None)
            if best is not None:
                thresholds[metric] = best[f"Mean{metric}"] + (1 if minimize else -1) * best[f"SD{metric}"]
    for row in rows.values():
        row["GroupStatus"] = ("available" if len(thresholds) == len(specs) else
                              "partial_thresholds" if thresholds else "undefined_selection_threshold")
        decisions = []
        for _, metric, minimize, _ in specs:
            threshold, mean = thresholds.get(metric, np.nan), row[f"Mean{metric}"]
            row[f"Best{metric}Threshold"] = threshold
            if not (np.isfinite(threshold) and np.isfinite(mean)):
                decision = "unavailable"
            else:
                passed = mean <= threshold if minimize else mean >= threshold
                decision = "passed" if passed else "failed"
            row[f"{metric}Condition"] = decision
            decisions.append(decision)
        row["SelectedWithinGroup"] = all(decision == "passed" for decision in decisions)
        qualifies_descriptively = ("failed" not in decisions
                                   and any(row[f"Valid{metric}Folds"] for _, metric, _, _ in specs))
        row["ContributesWithinGroup"] = qualifies_descriptively
        row["CandidateStatus"] = ("confirmed" if row["SelectedWithinGroup"] else
                                  "provisional" if qualifies_descriptively and "passed" in decisions else
                                  "descriptive_only" if qualifies_descriptively else
                                  "rejected" if "failed" in decisions else "no_valid_metrics")
    return rows


def _consensus_candidates(prefix, task, *, write=True):
    from core.sample_feasibility import summarize_fold_metric

    specs = _CONSENSUS_METRICS[task]
    rows, model_folds, names = [], {}, {}
    missing_errors = {}
    for path in sorted(glob.glob(f"{prefix}_*_outer_fold_metrics.csv")):
        df = _read_csv(path)
        if df is None or df.empty:
            raise ValueError(f"Missing or empty outer-fold metrics in '{path}'.")
        filename_model = Path(path).name.removeprefix(f"{Path(prefix).name}_").removesuffix("_outer_fold_metrics.csv")
        required = {"Model", *(column for column, _, _, _ in specs)}
        if not required.issubset(df):
            raise ValueError(f"Missing {task} Consensus metric columns in '{path}': {sorted(required - set(df))}.")
        _validate_supplied_identity(df, filename_model, task, context=path)
        identity = _model_identity(filename_model)
        if identity in model_folds:
            raise ValueError("Duplicate model identity in Consensus evidence.")
        folds = _metric_fold_ids(df, path)
        model_folds[identity] = folds
        name = names[identity] = str(df["Model"].iloc[0])
        row = {"Model": name, "OuterFolds": len(df), "IsConsensusCandidate": False}
        for column, metric, _, undefined in specs:
            values = _consensus_metric(df, column, path, undefined_allowed=undefined or task == "regression")
            if not undefined and values.isna().any():
                if folds is None:
                    raise ValueError(f"Invalid {column} evidence for consensus in '{path}'.")
                missing_errors[identity, metric] = set(folds[values.isna()])
            valid = values.dropna()
            invalid_range = (not valid.between(0, 1).all() if metric in {"AUC", "WeightedF1"}
                             else valid.lt(0).any() if metric in {"RMSE", "MAE"} else valid.gt(1).any())
            if invalid_range:
                raise ValueError(f"Out-of-range held-out {column} evidence for Consensus in '{path}'.")
            mean, sd, count = summarize_fold_metric(values)
            row.update({f"Mean{metric}": mean, f"SD{metric}": sd, f"Valid{metric}Folds": count})
        rows.append(row)
    audit = {}
    designs = _verified_consensus_models(prefix, task, model_folds, audit=audit)
    for row in rows:
        model = _model_identity(row["Model"])
        evidence = audit["models"][model]
        row["InputSHA256"] = evidence["scope"][0] if evidence["scope"] is not None else ""
        row["PerformanceEvidence"] = "legacy_outer_fold_metrics"
        scores = evidence["fold_scores"]
        for _, metric, _, _ in specs:
            missing = missing_errors.get((model, metric))
            if missing and (scores is None or missing != {
                    fold for fold, values in scores.values() if np.isnan(values[metric])}):
                raise ValueError(f"Invalid {metric} evidence for consensus in '{model}'.")
        if scores is not None:
            row["PerformanceEvidence"] = "verified_held_out_predictions"
            for _, metric, _, _ in specs:
                mean, sd, count = summarize_fold_metric([values[metric] for _, values in scores.values()])
                row.update({f"Mean{metric}": mean, f"SD{metric}": sd, f"Valid{metric}Folds": count})
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        metrics = pd.DataFrame(columns=["Model", "OuterFolds", "InputSHA256", "PerformanceEvidence",
                                        *(field for _, metric, _, _ in specs for field in
                                          (f"Mean{metric}", f"SD{metric}", f"Valid{metric}Folds"))])
        metrics = _select_unified_consensus(metrics, specs, prefix, task, input_sha256=audit["input_sha256"],
                                            primary_available=not audit["missing_fold_metrics"])
        if audit["deferred"] and not metrics["SelectionLevel"].isin([2, 3]).any():
            raise ValueError(audit["deferred"][0])
        metrics["EvaluationDesignComparable"] = False
        metrics["ConsensusSelectionWarning"] = "No separate outer-fold evidence for threshold evaluation."
        compared = pd.DataFrame(columns=["Model", "ComparisonGroup", "CommonFolds", "CommonSamples",
                                         "GroupStatus", "SelectedWithinGroup", "ContributesWithinGroup"])
        if write:
            metrics.to_csv(f"{prefix}_consensus_model_candidates.csv", index=False)
            compared.to_csv(f"{prefix}_consensus_comparative_metrics.csv", index=False)
        return metrics.loc[metrics["IsPerformanceSelected"].astype(bool), "Model"].tolist(), metrics, compared
    verified = {model for design in designs.values() for model in design}
    comparison = []
    for design, group in sorted(designs.items(), key=lambda item: tuple(sorted(item[1]))):
        for members in _comparison_groups(group, specs):
            group_id = 1 + len({row["ComparisonGroup"] for row in comparison})
            compared = _compare_consensus_group(group, members, specs, group_id, design[0])
            comparison.extend({"Model": names[model], **row} for model, row in compared.items())
    paired = {row["Model"]: row for row in comparison}
    metrics = _select_unified_consensus(metrics, specs, prefix, task, input_sha256=audit["input_sha256"],
                                        primary_available=not audit["missing_fold_metrics"])
    if audit["deferred"] and not metrics["SelectionLevel"].isin([2, 3]).any():
        raise ValueError(audit["deferred"][0])
    metrics["EvaluationDesignComparable"] = metrics["Model"].isin(paired)
    for column in ("CommonFolds", "CommonSamples", "CommonFoldIDs"):
        metrics[f"Comparison{column}"] = metrics["Model"].map({name: row[column] for name, row in paired.items()})
    metrics["ConsensusSelectionWarning"] = [
        "" if _model_identity(model) in verified else "Historical or unpaired individual evidence; paired inference unavailable."
        for model in metrics["Model"]
    ]
    compared = pd.DataFrame(comparison) if comparison else pd.DataFrame(
        columns=["Model", "ComparisonGroup", "CommonFolds", "CommonSamples", "GroupStatus", "SelectedWithinGroup",
                 "ContributesWithinGroup"])
    if write:
        compared.to_csv(f"{prefix}_consensus_comparative_metrics.csv", index=False)
        metrics.to_csv(f"{prefix}_consensus_model_candidates.csv", index=False)
    return metrics.loc[metrics["IsPerformanceSelected"], "Model"].tolist(), metrics, compared


def _select_unified_consensus(metrics, specs, prefix, task, *, input_sha256=None, primary_available=True):
    from core.overall_benchmark import _COMPONENT_FIELDS, benchmark_relative_cutoff, read_benchmark_fallback

    metrics = metrics.sort_values("Model", kind="stable").copy()
    joint = pd.Series(True, index=metrics.index)
    for _, metric, minimize, _ in specs:
        field = f"Mean{metric}"
        valid = metrics.loc[metrics[field].notna()]
        # A valid sample SD can itself exceed float64 (or round below
        # its range). summarize_fold_metric returns NA, not zero, then.
        if np.isinf(metrics[f"SD{metric}"].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite sample SD for {metric} in Consensus.")
        best = (valid[field].idxmin() if minimize else valid[field].idxmax()) if not valid.empty else None
        threshold, basis = np.nan, "undefined"
        if best is not None and primary_available:
            threshold = metrics.at[best, field]
            sd = metrics.at[best, f"SD{metric}"]
            if np.isfinite(sd):
                threshold = float(threshold) + (float(sd) if minimize else -float(sd))
                basis = "best_mean_and_sample_sd"
            else:
                basis = "best_mean_only"
        passed = metrics[field].le(threshold) if minimize else metrics[field].ge(threshold)
        if np.isinf(threshold):
            # Every finite observation meets this out-of-range bound.
            basis = "best_mean_and_sample_sd_outside_float64"
            threshold = np.nan
        metrics[f"Best{metric}Threshold"] = threshold
        metrics[f"{metric}ThresholdBasis"] = basis
        metrics[f"{metric}Condition"] = np.where(metrics[field].isna() | (basis == "undefined"), "unavailable",
                                                  np.where(passed, "passed", "failed"))
        joint &= passed
    metrics["IsConsensusCandidate"] = joint
    metrics["IsPerformanceSelected"] = joint
    metrics["SelectionReason"] = np.where(joint, "joint_thresholds", "")
    metrics["SelectionLevel"] = pd.Series(1, index=metrics.index, dtype="Int64").where(joint)
    if joint.any():
        return metrics
    base = Path(prefix)
    localized = base.with_name(f"{base.name}_input.csv")
    if input_sha256 is None and localized.is_file():
        input_sha256 = file_sha256(localized)
    benchmark, ties = read_benchmark_fallback(base.parent, base.name, task, input_sha256=input_sha256)
    scores = None if benchmark is None else pd.to_numeric(benchmark["RelativePerformanceScore"], errors="raise")
    complete = scores is not None and not scores.empty and scores.notna().all()
    level = 2 if complete else 3 if ties else None
    if complete:
        best, threshold, selected = benchmark_relative_cutoff(benchmark, task)
    else:
        best, threshold, selected = np.nan, np.nan, ties
    status = ("available" if complete else "no_verified_benchmark_population" if scores is None
              else "incomplete_benchmark_components" if ties else "no_rankable_benchmark_metrics")
    additional = ([] if benchmark is None else benchmark["Model"].tolist()) + ties
    model_names = {_model_identity(name): name for name in metrics["Model"]}
    new = {}
    for model in additional:
        key = _model_identity(model)
        if key not in model_names:
            model_names[key] = model
            new[key] = {"Model": model, "PerformanceEvidence": "published_overall_benchmark_only",
                        "IsConsensusCandidate": False, "IsPerformanceSelected": False}
            for _, metric, _, _ in specs:
                new[key][f"{metric}Condition"] = "unavailable"
                new[key][f"{metric}ThresholdBasis"] = "undefined"
    if new:
        metrics = pd.concat([metrics, pd.DataFrame(new.values())], ignore_index=True)
    metrics["Level2Availability"] = status
    metrics["BestRelativePerformanceScore"] = best
    metrics["RelativePerformanceThreshold"] = threshold
    if benchmark is not None:
        fields = ["Rank", *_COMPONENT_FIELDS[task], "RelativePerformanceScore", "RelativePerformanceStatus",
                  "RelativePerformanceBasis", "ReferenceRMSE", "ReferenceMAE", "ReferenceEvidenceScope",
                  "ReferenceEvidenceSource", "ReferenceEvaluatedSamples", "EvaluatedSamples", "EvaluatedFolds",
                  *_COMPONENT_FIELDS[task].values()]
        evidence = benchmark.set_index(benchmark["Model"].map(_model_identity))
        for field in filter(evidence.columns.__contains__, fields):
            column = f"Benchmark{field}" if field in {"Rank", "EvaluatedSamples", "EvaluatedFolds", *_COMPONENT_FIELDS[task].values()} else field
            metrics[column] = metrics["Model"].map(_model_identity).map(evidence[field])
    chosen = metrics["Model"].map(_model_identity).isin({_model_identity(name) for name in selected})
    if level is not None:
        metrics.loc[chosen, "IsPerformanceSelected"] = True
        metrics.loc[chosen, "SelectionLevel"] = level
        metrics.loc[chosen, "SelectionReason"] = (
            "benchmark_relative_performance" if level == 2 else
            "benchmark_descriptive_individual_metrics" if benchmark is not None and "Rank" not in benchmark
            else "published_overall_benchmark_rank"
        )
    return metrics


def _classification_candidates(prefix: str) -> tuple[list[str], pd.DataFrame]:
    selected, metrics, _ = _consensus_candidates(prefix, "classification")
    return selected, metrics


def _regression_candidates(prefix: str) -> tuple[list[str], pd.DataFrame]:
    selected, metrics, _ = _consensus_candidates(prefix, "regression")
    return selected, metrics


def _canonical_importance_type(value: object) -> str:
    text = str(value or "").strip()
    lower = text.lower()
    if is_true_shap_source(text):
        return "SHAP"
    if "coef" in lower:
        return "CoefficientMagnitude"
    if "gain" in lower:
        return "GainImportance"
    if "featureimportance" in lower or "feature_importance" in lower:
        return "NativeFeatureImportance"
    if "native" in lower or "estimator" in lower:
        return "NativeEstimatorImportance"
    if "uniform" in lower:
        return "UniformFallback"
    return text or "ModelSpecificImportance"


def _standardize_global_importance(df: pd.DataFrame, model: str, task: str | None = None) -> pd.DataFrame:
    _validate_supplied_identity(df, model, task)
    protein_col = _protein_col(df)
    if protein_col is None:
        raise ValueError("Global importance evidence is missing protein identities.")
    value_column = next((name for name in ("ImportanceValue", "MeanImportance", "MeanAbsSHAP", "Global Mean", "Mean SHAP Value", "Mean SHAP Value for Global") if name in df), None)
    if value_column is None:
        legacy_class_columns = [name for name in df if str(name).startswith("Mean SHAP Value for ")]
        if not legacy_class_columns:
            raise ValueError("Global importance evidence is missing an importance value column.")
        class_values = df[legacy_class_columns].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(class_values.to_numpy(dtype=float)).all():
            raise ValueError("Invalid legacy class-importance evidence.")
        values = class_values.mean(axis=1)
    else:
        values = pd.to_numeric(df[value_column], errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid non-finite or non-numeric importance evidence in {value_column}.")
    if df[protein_col].isna().any() or df[protein_col].astype(str).str.strip().eq("").any():
        raise ValueError("Global importance evidence has missing protein identities.")
    source_col = next(
        (column for column in ("ImportanceType", "Importance_Source", "ImportanceSource") if column in df.columns),
        None,
    )
    default_source = "ModelSpecificImportance"
    source = (
        df[source_col].map(_canonical_importance_type)
        if source_col
        else pd.Series([default_source] * len(df), index=df.index)
    )
    source = _respect_explicit_shap_flag(df, source)
    true_shap = source.eq("SHAP")
    if (true_shap & values.lt(0)).any():
        raise ValueError("Mean absolute SHAP importance must be nonnegative.")
    _validate_raw_shap_fields(df, true_shap, values, model)
    out = pd.DataFrame({
        "Model": model,
        "Protein": df[protein_col].astype(str),
        "MeanImportance": values,
        "ImportanceType": source,
        "ImportanceSource": source,
        "IsTrueSHAP": true_shap,
        "AttributionScale": df.get("AttributionScale", pd.Series("", index=df.index)).fillna("").where(true_shap, ""),
        "MeanSHAP": values.where(true_shap),
        "FeatureRole": df["FeatureRole"] if "FeatureRole" in df.columns else "BIOMARKER",
    })
    out = out.loc[out["FeatureRole"].eq("BIOMARKER")].copy()
    out = out.loc[~out["Protein"].map(is_component_feature).astype(bool)]
    if out["Protein"].duplicated().any():
        raise ValueError("Duplicate protein identity in global importance evidence.")
    if not out.empty:
        assert_protein_level_features(out["Protein"].tolist(), "Consensus importance")
    out = out.sort_values("MeanImportance", ascending=False).reset_index(drop=True)
    out["Rank"] = out["MeanImportance"].rank(method="average", ascending=False)
    return out


def _standardize_shap(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """Compatibility wrapper; provenance is resolved by the generic implementation."""
    return _standardize_global_importance(df, model)


def _read_final_importance(path, model, task, *, class_errors=None, source_records=None, run_prefix=None,
                           device_record=None):
    from core.shap_plotting import (
        published_shap_source, require_shap_device_table, shap_device_record_for_source, verify_published_shap_table,
    )

    try:
        df = _read_csv(path)
        if df is None:
            raise ValueError("Missing table for declared SHAP cohort evidence.")
        issues = [] if class_errors is None else class_errors
        source = published_shap_source(Path(path))
        record = verify_published_shap_table(source, localized=True, statistics_only=True, class_errors=issues)
        if record is None and {"IsTrueSHAP", "AttributionScale", "Model", "Task"}.issubset(df):
            true_shap = df["IsTrueSHAP"].astype(str).str.casefold().eq("true")
            if (true_shap & df["AttributionScale"].fillna("").ne("")).any():
                stem = source.name.removesuffix("_shap_values.csv")
                if stem.endswith("_VAE_MLP_reg"):
                    stem = stem.removesuffix("_VAE_MLP_reg") + "_vae_reg"
                fit = source.with_name(stem + "_manifest.json")
                if fit.is_file() and "fitted_artifact_sha256" in json.loads(fit.read_text(encoding="utf-8")):
                    raise ValueError("Missing scientific declaration for current fitted SHAP evidence.")
        if run_prefix is not None:
            guard = device_record if device_record is not None else shap_device_record_for_source(source, run_prefix, model)
            binding = (record or {}).get("shap_evidence", {})
            require_shap_device_table(guard, binding, source)
            if guard is not None and task is not None:
                from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report
                from engines.report.publication_export import _validate_report_shap_fit

                locations = {f"{task}_shap", "biomarker_reliability"}
                owner = next((folder for folder in source.parents if folder.name in locations), None)
                if owner is not None:
                    fit = binding.get("fitted_manifest")
                    _validate_report_shap_fit(owner.parent, run_prefix, task, model, _model_aliases_for_report(model),
                                              [fit] if fit is not None else [])
        if source_records is not None and record is not None:
            source_records.append(record)
        if class_errors is None and issues:
            warnings.warn("; ".join(issues), RuntimeWarning, stacklevel=2)
        return _standardize_global_importance(df, model, task)
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid scientific importance evidence '{path}': {exc}") from exc


def _load_global_importance(prefix: str, task: str | None = None, *, fallback: bool = True,
                            rejected: dict[str, str] | None = None) -> dict[str, pd.DataFrame]:
    from core.shap_plotting import read_shap_device_record, shap_device_record_path

    tables: dict[str, pd.DataFrame] = {}
    run_prefix = Path(prefix).name
    directory = Path(prefix).parent.resolve()
    paths = {Path(path) for path in glob.glob(f"{prefix}_*_shap_values.csv")}
    for suffix in ("_shap_cohort_evidence.json", "_shap_cohort_evidence.npz"):
        paths.update(Path(path).with_name(Path(path).name.removesuffix(suffix) + "_shap_values.csv")
                     for path in glob.glob(f"{prefix}_*{suffix}"))
    if directory.name in {"classification_shap", "regression_shap"}:
        for path in Path(prefix).parent.glob(f"*/{run_prefix}_*_shap_values.csv"):
            model = path.name.removeprefix(f"{run_prefix}_").removesuffix("_shap_values.csv")
            if (_model_identity(path.parent.name) == _model_identity(model)
                    and shap_device_record_path(directory, run_prefix, model).is_file()):
                paths.add(path)
    owners = {}
    for path in sorted(paths):
        if re.search(r"_fold\d+_shap_values\.csv$", Path(path).name):
            continue
        model = Path(path).name.removeprefix(f"{Path(prefix).name}_").removesuffix("_shap_values.csv")
        identity = _model_identity(model)
        owners.setdefault(identity, []).append((model, path))
    tasks = (task,) if task else ("classification", "regression")
    roots = {directory, *(directory.parent / f"{current}_shap" for current in tasks)}
    for identity, candidates in owners.items():
        try:
            guards = [record for root in sorted(roots) if (record := read_shap_device_record(root, run_prefix, identity))]
            if any(record != guards[0] for record in guards[1:]):
                raise ValueError(f"Conflicting device-dependent SHAP evidence for {identity}.")
            guard = guards[0] if guards else None
            if len(candidates) == 1:
                model, path = candidates[0]
                standardized = _read_final_importance(path, model, task, run_prefix=run_prefix, device_record=guard)
            else:
                if guard is None:
                    raise ValueError("Duplicate model identity in scientific importance evidence.")
                verified, invalid = [], []
                for model, path in candidates:
                    try:
                        verified.append((model, _read_final_importance(path, model, task, run_prefix=run_prefix,
                                                                      device_record=guard)))
                    except ValueError as exc:
                        invalid.append(exc)
                if not verified:
                    raise ValueError("; ".join(map(str, invalid)))
                if len(verified) != 1:
                    raise ValueError("Duplicate verified model identity in scientific importance evidence.")
                model, standardized = verified[0]
                for exc in invalid:
                    warnings.warn(str(exc), RuntimeWarning, stacklevel=2)
        except (ValueError, OSError) as exc:
            if rejected is None:
                raise
            reason = str(exc)
            rejected[identity] = reason
            warnings.warn(reason, RuntimeWarning, stacklevel=2)
            continue
        tables[model] = standardized
    if any(not table.empty for table in tables.values()) or not fallback:
        return tables
    return _load_fold_importance(prefix)


def _load_fold_importance(prefix: str, *, folds=None) -> dict[str, pd.DataFrame]:
    folds = _load_fold_biomarkers(prefix, top_n=None, optional=True) if folds is None else folds
    columns = ["Model", "Protein", "MeanImportance", "ImportanceType", "ImportanceSource", "IsTrueSHAP", "MeanSHAP", "Rank",
               "HasPositiveTrueSHAPEvidence", "WithinModelImportance", "ValidAttributionFolds", "AttributionScale",
               "ObservedFoldMeanAbsSHAP", "ValidTrueSHAPFolds"]
    # A model with successful empty selections has measured absence, not missing attribution.
    tables = {model: _empty_evidence(columns) for model in folds.attrs.get("model_fold_counts", {})}
    if folds.empty:
        return tables
    for model, group in folds.groupby("Model"):
        tables.pop(_model_identity(model), None)
        scales = group.get("AttributionScale", pd.Series("", index=group.index)).fillna("")
        group = group.assign(
            _PositiveSHAP=group["ImportanceType"].eq("SHAP") & group["ImportanceValue"].gt(0),
            _Relative=group.groupby("Fold")["ImportanceValue"].transform(_normalize_available),
            _RawSHAP=group["ImportanceValue"].where(group["ImportanceType"].eq("SHAP")),
            _SHAPScale=scales.where(group["ImportanceType"].eq("SHAP") & group["ImportanceValue"].notna()),
        )
        tmp = group.groupby("Protein").agg(
            MeanImportance=("ImportanceValue", "mean"),
            Rank=("Rank", "mean"),
            ImportanceType=("ImportanceType", lambda values: ";".join(sorted(set(map(_canonical_importance_type, values))))),
            HasPositiveTrueSHAPEvidence=("_PositiveSHAP", "any"),
            WithinModelImportance=("_Relative", "mean"),
            ValidAttributionFolds=("_Relative", "count"),
            ObservedFoldMeanAbsSHAP=("_RawSHAP", "mean"),
            ValidTrueSHAPFolds=("_RawSHAP", "count"),
            _ScaleCount=("_SHAPScale", "nunique"),
            AttributionScale=("_SHAPScale", "first"),
        ).reset_index().sort_values(["WithinModelImportance", "Rank", "Protein"], ascending=[False, True, True])
        mixed_units = tmp["_ScaleCount"].gt(1)
        mixed_types = tmp["ImportanceType"].str.contains(";", regex=False)
        tmp.loc[mixed_types | mixed_units, "MeanImportance"] = np.nan
        tmp.loc[mixed_units, "ObservedFoldMeanAbsSHAP"] = np.nan
        tmp["ImportanceSource"] = tmp["ImportanceType"]
        tmp["IsTrueSHAP"] = tmp["ImportanceType"].eq("SHAP")
        tmp["MeanSHAP"] = tmp["MeanImportance"].where(tmp["IsTrueSHAP"])
        tmp["AttributionScale"] = tmp["AttributionScale"].fillna("").where(~mixed_units, "")
        tmp["Model"] = str(model)
        tmp["Rank"] = tmp["WithinModelImportance"].rank(method="average", ascending=False)
        tables[str(model)] = tmp[columns]
    return tables


def _load_global_shap(prefix: str) -> dict[str, pd.DataFrame]:
    """Compatibility alias for callers using the historical function name."""
    return _load_global_importance(prefix)


def _available_model_attribution(final_tables, fold_tables):
    """Keep the protein union, taking the fold statistic wherever it is defined."""
    def indexed(tables):
        result = {}
        for model, table in tables.items():
            identity = _model_identity(model)
            if identity in result:
                raise ValueError(f"Duplicate model identity in attribution evidence: {model}.")
            result[identity] = (model, table)
        return result

    def source(table):
        if table.empty:
            return _empty_evidence(["MeanImportance", "MeanSHAP", "Rank", "IsTrueSHAP",
                                         "ImportanceType", "ImportanceSource", "WithinModelImportance",
                                         "HasPositiveTrueSHAPEvidence", "ValidAttributionFolds",
                                         "ObservedFoldMeanAbsSHAP", "ValidTrueSHAPFolds",
                                         "AttributionScale"]).rename_axis("Protein")
        relative, positive = _model_relative_values(table)
        result = table.assign(WithinModelImportance=relative, HasPositiveTrueSHAPEvidence=positive).set_index("Protein")
        if not result.index.is_unique:
            raise ValueError("Duplicate protein identities in attribution evidence.")
        return result

    final, folds = indexed(final_tables), indexed(fold_tables)
    available = {}
    for identity in dict.fromkeys([*folds, *final]):
        name = final[identity][0] if identity in final else folds[identity][0]
        fold = source(folds.get(identity, (name, pd.DataFrame()))[1])
        fitted = source(final.get(identity, (name, pd.DataFrame()))[1])
        proteins = fold.index.union(fitted.index, sort=False)
        fold, fitted = fold.reindex(proteins), fitted.reindex(proteins)
        fold_relative = pd.to_numeric(fold["WithinModelImportance"])
        final_relative = pd.to_numeric(fitted["WithinModelImportance"])
        use_fold = fold_relative.notna()
        fold_positive = fold["HasPositiveTrueSHAPEvidence"].eq(True).fillna(False)
        final_positive = fitted["HasPositiveTrueSHAPEvidence"].eq(True).fillna(False)
        records = pd.DataFrame({
            "Model": name,
            "FoldNormalizedImportance": fold_relative,
            "FinalNormalizedImportance": final_relative,
            "WithinModelImportance": fold_relative.fillna(final_relative),
            "ValidAttributionFolds": fold["ValidAttributionFolds"].fillna(0).astype(int),
            "AttributionSource": np.select([use_fold, final_relative.notna()], ["outer_fold", "final_fallback"],
                                           default="unavailable"),
            "FoldMeanAbsSHAP": fold.get("ObservedFoldMeanAbsSHAP", fold["MeanSHAP"]),
            "FoldAttributionScale": fold["AttributionScale"],
            "ValidTrueSHAPFolds": fold.get("ValidTrueSHAPFolds", pd.Series(0, index=proteins)).fillna(0).astype(int),
            "FinalMeanAbsSHAP": fitted["MeanSHAP"],
            "FinalAttributionScale": fitted.get("AttributionScale", pd.Series(None, index=proteins, dtype=object)),
            "FoldImportanceSource": fold["ImportanceSource"],
            "FinalImportanceSource": fitted["ImportanceSource"],
            "HasPositiveFoldTrueSHAPEvidence": fold_positive,
            "HasPositiveFinalTrueSHAPEvidence": final_positive,
            "HasPositiveTrueSHAPEvidence": fold_positive | final_positive,
        }, index=proteins)
        for column in ("MeanImportance", "MeanSHAP", "Rank", "ImportanceType", "ImportanceSource", "IsTrueSHAP"):
            records[column] = fold[column].where(use_fold, fitted[column])
        records["IsTrueSHAP"] = records["IsTrueSHAP"].eq(True)
        available[name] = records.reset_index()
    return available


def _model_relative_values(table):
    raw = table["MeanImportance"]
    positive = table.get("HasPositiveTrueSHAPEvidence", table["IsTrueSHAP"] & raw.gt(0)).eq(True).fillna(False)
    relative = table["WithinModelImportance"] if "WithinModelImportance" in table else _normalize_available(raw)
    return relative, positive


def _relative_attribution_records(tables):
    frames = []
    identities = set()
    for model, table in tables:
        identity = _model_identity(model)
        if identity in identities:
            raise ValueError(f"Duplicate contributing model identity in attribution evidence: {model}.")
        identities.add(identity)
        if table.empty:
            continue
        if table["Protein"].duplicated().any():
            raise ValueError(f"Duplicate protein evidence for {model}.")
        relative, positive = _model_relative_values(table)
        frames.append(table.assign(Model=model, WithinModelImportance=relative,
                                   PositiveTrueSHAPModel=model).assign(
            PositiveTrueSHAPModel=lambda df: df["PositiveTrueSHAPModel"].where(positive)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


_ATTRIBUTION_SOURCE_COUNTS = {
    "FoldAttributionModelCount": ("FoldNormalizedImportance", "count"),
    "FinalAttributionModelCount": ("FinalNormalizedImportance", "count"),
    "PositiveFoldTrueSHAPModelCount": ("HasPositiveFoldTrueSHAPEvidence", "sum"),
    "PositiveFinalTrueSHAPModelCount": ("HasPositiveFinalTrueSHAPEvidence", "sum"),
}


def _attribution_scope(tables):
    normalized_sources = set()
    for _, table in tables:
        normalized_sources.update(table["AttributionSource"])
    if {"outer_fold", "final_fallback"} <= normalized_sources:
        return "mixed_model_attribution"
    return "final_model_attribution" if "final_fallback" in normalized_sources else "outer_fold_biomarker_evidence"


def _supporting_model_list(values):
    return ";".join(sorted(set(values.dropna().astype(str))))


def _mixed_attribution_sources(prefix, task, models, *, require_provenance=True):
    """Never pool source-tagged attribution with conflicting or unbound evidence."""
    from core.overall_benchmark import _oof_descriptive_scope

    identities = {_model_identity(model) for model in models}
    sources, seen = {}, set()
    base = Path(prefix)
    for path in base.parent.glob(f"{base.name}_*_manifest.json"):
        identity = _model_identity(path.name[len(base.name) + 1:-len("_manifest.json")])
        if identity not in identities:
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or _model_identity(record.get("model", "")) != identity
                or (task is not None and record.get("task") != task) or identity in seen):
            raise ValueError(f"Conflicting attribution provenance in {path}.")
        seen.add(identity)
        scope = _oof_descriptive_scope(record, path)
        if scope is not None:
            sources[identity] = (record.get("task"), scope[0])
    if not sources:
        return require_provenance and len(identities) > 1
    return bool(sources) and (set(sources) != identities or len(set(sources.values())) != 1)


def _group_stability(folds, models):
    model_ids = {_model_identity(model) for model in models}
    membership = folds.attrs.get("biomarker_fold_membership", {})
    count = sum(len(indices) for model, indices in membership.items() if model in model_ids)
    subset = folds.reindex(columns=["Model", "Fold", "Protein", "Rank", "ImportanceValue", "Importance_Source", "AttributionScale"])
    subset = subset.loc[subset["Model"].map(_model_identity).isin(model_ids)].copy()
    subset["FoldKey"] = pd.Series([_fold_key(row) for _, row in subset.iterrows()],
                                  index=subset.index, dtype=object)
    return _stability_frequency(subset, count), count


_CONSENSUS_COLUMNS = [
    "Protein", "SupportingModels", "NumberSupportingModels", "SupportFrequency", "MeanImportance", "MeanSHAP",
    "MeanRank", "RankSD", "StabilityScore", "ConsensusScore", "ImportanceType", "ImportanceSource",
    "IsTrueSHAP", "RecommendedCandidate", "MeanNormalizedImportance", "NormalizedImportance",
    "EvaluatedSelectionModels", "EvaluatedAttributionModels", "AttributionScope", "ImportanceBasis", "EvaluatedBiomarkerFolds",
    "BiomarkerFoldSupportCount",
    "AttributionModelCount", "PositiveTrueSHAPModelCount", "TrueSHAPSupportingModels", *_ATTRIBUTION_SOURCE_COUNTS,
]


def _group_biomarker_consensus(resolved, scope, stability):
    candidates = [model for model, _ in resolved]
    if len(candidates) != len({_model_identity(model) for model in candidates}):
        raise ValueError("Duplicate contributing model identity in Consensus group.")
    if len(candidates) < 2:
        return _empty_evidence(_CONSENSUS_COLUMNS)
    combined = _relative_attribution_records(resolved)
    if combined.empty:
        return _empty_evidence(_CONSENSUS_COLUMNS)
    # Legacy rank-only selections are valid stability evidence, not measured attribution.
    selection = combined.groupby("Protein")["Model"].agg(SupportingModels=_supporting_model_list,
                                                         NumberSupportingModels="nunique")
    combined = combined.loc[combined["WithinModelImportance"].notna()]
    attribution_models = combined["Model"].nunique()
    if attribution_models < 2:
        return _empty_evidence(_CONSENSUS_COLUMNS)
    consensus = combined.groupby("Protein").agg(
        MeanRank=("Rank", "mean"),
        RankSD=("Rank", "std"),
        MeanNormalizedImportance=("WithinModelImportance", "mean"),
        AttributionModelCount=("WithinModelImportance", "count"),
        PositiveTrueSHAPModelCount=("PositiveTrueSHAPModel", "count"),
        TrueSHAPSupportingModels=("PositiveTrueSHAPModel", _supporting_model_list),
        IsTrueSHAP=("IsTrueSHAP", "all"),
        ImportanceType=("ImportanceType", lambda s: ";".join(sorted(set(map(str, s))))),
        ImportanceSource=("ImportanceSource", lambda s: ";".join(sorted(set(map(str, s))))),
        **{key: value for key, value in _ATTRIBUTION_SOURCE_COUNTS.items() if value[0] in combined},
    ).join(selection, validate="one_to_one").reset_index()
    # Retain the legacy columns for readers, not as cross-model raw statistics.
    consensus["MeanImportance"] = np.nan
    consensus["SupportFrequency"] = consensus["NumberSupportingModels"] / len(candidates)
    consensus["EvaluatedSelectionModels"] = len(candidates)
    consensus["EvaluatedAttributionModels"] = attribution_models
    consensus["AttributionScope"] = scope
    consensus["ImportanceBasis"] = "within_model_normalized"
    consensus["NormalizedImportance"] = consensus["MeanNormalizedImportance"]
    consensus = consensus.merge(stability, on="Protein", how="left", validate="one_to_one")
    consensus["MeanSHAP"] = consensus["MeanImportance"].where(consensus["IsTrueSHAP"])
    consensus["ConsensusScore"] = 0.45 * consensus["SupportFrequency"] + 0.35 * consensus["MeanNormalizedImportance"] + 0.20 * (1 - robust_minmax(consensus["MeanRank"]))
    consensus["RecommendedCandidate"] = consensus["ConsensusScore"] >= consensus["ConsensusScore"].quantile(0.75)
    consensus["Feature"] = consensus["Protein"]
    return consensus.sort_values(["ConsensusScore", "SupportFrequency", "NormalizedImportance", "Protein"],
                                 ascending=[False, False, False, True])


def _consensus_attribution(models, final_tables, fold_tables):
    def index(tables):
        result = {_model_identity(model): table for model, table in tables.items()}
        if len(result) != len(tables):
            raise ValueError("Duplicate model identity in Consensus attribution evidence.")
        return result

    final, folded = index(final_tables), index(fold_tables)
    final_only, fold_only = {}, {}
    for name in models:
        identity = _model_identity(name)
        table = final.get(identity)
        if table is not None:
            true_shap = table.loc[table["IsTrueSHAP"]].copy()
            if not true_shap.empty:
                true_shap["Rank"] = true_shap["MeanImportance"].rank(method="average", ascending=False)
                final_only[name] = true_shap
                continue
        if identity in folded:
            fold_only[name] = folded[identity]
        elif table is not None and table.empty:
            final_only[name] = table
    return list(_available_model_attribution(final_only, fold_only).items())


def read_biomarker_analysis(table):
    """Read the canonical mode; absence identifies a historical report."""
    if table is None or not {"Metric", "Value"}.issubset(table) or not table["Metric"].eq("Analysis Mode").any():
        return None
    if table["Metric"].duplicated().any():
        raise ValueError("Duplicate canonical biomarker analysis summary fields.")
    data = table.set_index("Metric")["Value"].fillna("").astype(str)
    mode = data["Analysis Mode"]
    models = data["Attribution Models"].split(";") if data["Attribution Models"] else []
    selected = data["Performance-selected Models"].split(";") if data["Performance-selected Models"] else []
    if (mode not in {"single_model", "multi_model", "unavailable"} or
            (mode == "single_model" and len(models) != 1) or (mode == "multi_model" and len(models) < 2) or
            (mode == "unavailable" and models) or not set(models).issubset(selected) or
            any(not name.strip() for name in selected) or len(set(models)) != len(models) or
            len({_model_identity(name) for name in selected}) != len(selected)):
        raise ValueError("Invalid canonical biomarker analysis mode or model identity.")
    return mode, models, selected


def run_consensus(prefix: str, task: str = "classification") -> tuple[pd.DataFrame, pd.DataFrame]:
    from tempfile import TemporaryDirectory

    from core.publication_utils import PLOT_FORMATS, commit_figure_files

    selected, metrics, compared = _consensus_candidates(prefix, task, write=False)
    rejected = {}
    final_tables = _load_global_importance(prefix, task=task, fallback=False, rejected=rejected)
    all_folds = _load_fold_biomarkers(prefix, top_n=None, optional=True)
    resolved = _consensus_attribution(selected, final_tables, _load_fold_importance(prefix, folds=all_folds))
    usable = [(name, table) for name, table in resolved if table["WithinModelImportance"].notna().any()]
    contributors = [name for name, _ in usable]
    source_by_model = {name: _attribution_scope([(name, table)]) for name, table in usable}
    metrics["ProvidesConsensusAttribution"] = metrics["Model"].isin(contributors)
    if rejected:
        metrics["RejectedFinalAttribution"] = metrics["Model"].map(_model_identity).map(rejected)
    metrics["ConsensusAttributionSource"] = metrics["Model"].map(source_by_model)
    mode = "multi_model" if len(usable) >= 2 else "single_model" if usable else "unavailable"
    scope = _attribution_scope(usable) if usable else "unavailable"
    selection_models = [name for name, _ in resolved]
    stability_models = selection_models if mode == "multi_model" else contributors
    stability, fold_count = _group_stability(all_folds, stability_models)
    selected_stability = stability.assign(Model=contributors[0], Task=task) if mode == "single_model" else None
    stability = stability[["Protein", "StabilityScore", "EvaluatedBiomarkerFolds", "Frequency"]].rename(
        columns={"Frequency": "BiomarkerFoldSupportCount"})
    if mode == "multi_model":
        consensus = _group_biomarker_consensus(resolved, scope, stability)
    elif mode == "single_model":
        name, importance = usable[0]
        consensus = importance.assign(NormalizedImportance=importance["WithinModelImportance"],
                                      ConsensusScore=np.nan, SupportFrequency=np.nan, SupportingModels=name,
                                      AttributionScope=scope, ImportanceBasis="within_model_normalized").merge(
            stability, on="Protein", how="left", validate="one_to_one")
    else:
        consensus = _empty_evidence(_CONSENSUS_COLUMNS)
    consensus["EvaluatedBiomarkerFolds"] = fold_count
    if fold_count:
        consensus["BiomarkerFoldSupportCount"] = consensus["BiomarkerFoldSupportCount"].fillna(0).astype(int)
    consensus["AnalysisMode"], consensus["ContributingModels"], consensus["Task"] = mode, ";".join(contributors), task
    details = metrics.loc[metrics["IsPerformanceSelected"].astype(bool), ["Model", "SelectionReason"]]
    reason = "; ".join(f"{name}: {cause}" for name, cause in details.itertuples(index=False, name=None))
    summary = pd.DataFrame([
        ("Analysis Mode", mode), ("Task", task), ("Performance-selected Models", ";".join(selected)),
        ("Selection Evidence Models", ";".join(selection_models)),
        ("Attribution Models", ";".join(contributors)), ("Selection Reason", reason),
        ("Attribution Scope", scope), ("Evaluated Selection Models", len(resolved)),
        ("Evaluated Attribution Models", len(usable)), ("Consensus Biomarkers", len(consensus) if mode == "multi_model" else 0),
        ("Model-scoped Biomarkers", len(consensus)), ("Mean Consensus Score", consensus["ConsensusScore"].mean()),
    ], columns=["Metric", "Value"])
    for identity, reason in rejected.items():
        summary.loc[len(summary)] = [f"Rejected Final Attribution: {identity}", reason]
    for column, label in (("SelectionLevel", "Selection Level"), ("Level2Availability", "Relative Score Availability"),
                          ("BestRelativePerformanceScore", "Best Relative Performance"), ("RelativePerformanceThreshold", "Relative Performance Threshold")):
        if column in metrics:
            values = metrics[column].dropna().unique()
            if len(values):
                summary.loc[len(summary)] = [label, values[0]]
    base = Path(prefix)
    figure_kinds = ("consensus_biomarker_ranking", "consensus_frequency_plot")
    tables = {"consensus_model_candidates": metrics, "consensus_candidate_model_metrics": metrics,
              "consensus_comparative_metrics": compared, "consensus_biomarkers": consensus,
              "consensus_biomarker_summary": summary, "consensus_selected_model_stability": selected_stability}
    stale = [f"consensus_group_{kind}.csv" for kind in ("biomarkers", "summary")]
    if selected_stability is None:
        stale.append("consensus_selected_model_stability.csv")
    with TemporaryDirectory(prefix=".consensus-stage-", dir=base.parent) as directory:
        stage = Path(directory)
        for name, table in tables.items():
            if table is not None:
                table.to_csv(stage / f"{base.name}_{name}.csv", index=False)
        if mode == "multi_model":
            labels = _reliability_display_names(prefix, consensus["Protein"], rejected=rejected)
            _plot_consensus_bar(consensus, str(stage / f"{base.name}_{figure_kinds[0]}.png"),
                                len(resolved), display_names=labels)
            _plot_bar(consensus.sort_values(["SupportFrequency", "ConsensusScore"], ascending=False), "SupportFrequency",
                      "Protein", "Consensus Support Frequency", str(stage / f"{base.name}_{figure_kinds[1]}.png"),
                      subtitle=f"Attribution models: {';'.join(contributors)}",
                      x_label=f"Supporting models (proportion of {len(resolved)})", display_names=labels)
        for kind in figure_kinds:
            names = [f"{kind}.{ext}" for ext in (*PLOT_FORMATS, "figure-formats.json")]
            members = [stage / f"{base.name}_{name}" for name in names]
            present = [member.is_file() for member in members]
            if any(present) and not all(present):
                raise ValueError(f"Incomplete staged Consensus figure: {kind}")
            if not any(present):
                stale.extend(names)
        obsolete = set()
        for name in stale:
            path, alias = base.parent / f"{base.name}_{name}", base.parent / name
            if path.is_file() and alias.is_file() and file_sha256(path) == file_sha256(alias):
                obsolete.add(alias)
            if path.exists() or path.is_symlink():
                obsolete.add(path)
        commit_figure_files({base.parent / item.name: item for item in stage.iterdir()}, remove=tuple(sorted(obsolete)))
    return consensus, metrics


def _score_recommendations(table, *, single_model=False):
    table = table.copy()
    table["RecommendedBiomarkerScore"] = recommendation_score(
        table["NormalizedImportance"], table["ConsensusScore"], table["StabilityScore"], single_model=single_model,
    )
    table["ConfidenceScore"] = (100 * _normalize_available(table["RecommendedBiomarkerScore"])).round(2)
    table["Recommended"] = table["RecommendedBiomarkerScore"].ge(table["RecommendedBiomarkerScore"].quantile(0.75))
    table["Feature"] = table["Protein"]
    table["FeatureRole"] = "BIOMARKER"
    return table.sort_values(["RecommendedBiomarkerScore", "ConfidenceScore"], ascending=False)


def _group_recommendations(prefix, task=None):
    consensus = _read_csv(f"{prefix}_consensus_group_biomarkers.csv")
    if consensus is None:
        consensus = pd.DataFrame(columns=["Task", "ComparisonGroup", *_CONSENSUS_COLUMNS])
    required = {"ComparisonGroup", "Protein", "NormalizedImportance", "ConsensusScore", "StabilityScore"}
    if not required.issubset(consensus):
        raise ValueError("Group-specific recommendation input lacks its scoped Consensus evidence.")
    if not consensus.empty:
        consensus["ComparisonGroup"] = _validated_folds(consensus["ComparisonGroup"], "Consensus group identity")
        if consensus["Protein"].isna().any() or consensus.duplicated(["ComparisonGroup", "Protein"]).any():
            raise ValueError("Invalid or duplicate protein identity within a Consensus group.")
        summary = _read_csv(f"{prefix}_consensus_group_summary.csv")
        identity = ["Task", "InputSHA256", "AttributionScope", "ContributingModels", "EvaluatedAttributionModels"]
        selection_count = ("EvaluatedSelectionModels" if "EvaluatedSelectionModels" in consensus or
                           (summary is not None and "EvaluatedSelectionModels" in summary) else "EvaluatedAttributionModels")
        if selection_count not in identity:
            identity.append(selection_count)
        if summary is None or not set(["ComparisonGroup", *identity]).issubset(summary) or not set(identity).issubset(consensus):
            raise ValueError("Missing group-specific Consensus scope provenance.")
        summary["ComparisonGroup"] = _validated_folds(summary["ComparisonGroup"], "Consensus summary groups", unique=True)
        summaries = summary.set_index("ComparisonGroup")
        for group_id, group in consensus.groupby("ComparisonGroup"):
            keys = group[identity].drop_duplicates()
            if group_id not in summaries.index or len(keys) != 1 or keys.isna().any(axis=None):
                raise ValueError(f"Ambiguous Consensus scope for group {group_id}.")
            scope = keys.iloc[0]
            names = {_model_identity(name) for name in scope["ContributingModels"].split(";") if name}
            if (any(scope[key] != summaries.loc[group_id, key] for key in identity)
                    or (task is not None and scope["Task"] != task)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(scope["InputSHA256"]))
                    or len(names) < 2 or len(names) != scope[selection_count]
                    or not 1 <= scope["EvaluatedAttributionModels"] <= scope[selection_count]):
                raise ValueError(f"Incompatible Consensus scope for group {group_id}.")
    for column in ("NormalizedImportance", "ConsensusScore", "StabilityScore"):
        consensus[column] = _consensus_metric(consensus, column, "group-specific recommendation evidence", undefined_allowed=True)
    tables = [_score_recommendations(group) for _, group in consensus.groupby("ComparisonGroup", sort=True)]
    result = pd.concat(tables, ignore_index=True) if tables else _score_recommendations(consensus)
    result.to_csv(f"{prefix}_{GROUP_RECOMMENDATION_SUFFIX}", index=False)
    return result


def run_recommended(prefix: str, *, task: str | None = None) -> pd.DataFrame:
    from engines.report.publication_export import _device_derived_shap_exclusions

    scope = Path(prefix).resolve()
    root = scope.parent.parent if scope.parent.name == "biomarker_reliability" else scope.parent
    if "consensus" in _device_derived_shap_exclusions(root, scope.name, task)[0]:
        raise ValueError(f"{prefix}: cached Consensus depends on rejected SHAP; recompute Consensus before Recommendation.")
    record = Path(f"{prefix}_{GROUP_RECOMMENDATION_RECORD}")
    record.unlink(missing_ok=True)
    consensus = _read_csv(f"{prefix}_consensus_biomarkers.csv")
    frequency = _read_csv(f"{prefix}_biomarker_frequency.csv")
    summary = _read_csv(f"{prefix}_consensus_biomarker_summary.csv")
    analysis = read_biomarker_analysis(summary)
    mode, contributing, selected = analysis or ("legacy", [], [])
    if analysis is not None:
        declared_task = summary.loc[summary["Metric"].eq("Task"), "Value"].tolist()
        if (len(declared_task) != 1 or declared_task[0] not in _CONSENSUS_METRICS
                or (task is not None and declared_task[0] != task)):
            raise ValueError("Canonical biomarker analysis has the wrong task.")
        task = declared_task[0]
        if (consensus is None or not {"AnalysisMode", "ContributingModels", "Task", "ConsensusScore"}.issubset(consensus)
                or not consensus["AnalysisMode"].eq(mode).all() or not consensus["Task"].eq(task).all()
                or not consensus["ContributingModels"].eq(";".join(contributing)).all()
                or (mode != "multi_model" and consensus["ConsensusScore"].notna().any())
                or (mode == "unavailable" and not consensus.empty)):
            raise ValueError("Canonical biomarker table contradicts its declared analysis.")
        folds = _load_fold_biomarkers(prefix, top_n=None, optional=True)
        stability_models = summary.loc[summary["Metric"].eq("Selection Evidence Models"), "Value"].fillna("").tolist()
        if len(stability_models) != 1:
            raise ValueError("Missing model identity for canonical Stability evidence.")
        stability_models = stability_models[0].split(";") if stability_models[0] else []
        if (not set(contributing).issubset(stability_models) or not set(stability_models).issubset(selected)
                or len(stability_models) != len(set(stability_models))):
            raise ValueError("Canonical Stability scope disagrees with model selection.")
        if mode != "multi_model":
            stability_models = contributing
        frequency, _ = _group_stability(folds, stability_models)
        frequency = frequency.rename(columns={"Frequency": "BiomarkerFoldSupportCount"})
    else:
        folds = None
    final_tables = _load_global_importance(prefix, task=task, fallback=False, rejected={})
    fold_tables = _load_fold_importance(prefix, folds=folds)
    importance_tables = _available_model_attribution(final_tables, fold_tables)
    components = [frame.assign(AttributionScope=scope) for scope, tables in
                  (("final_model_attribution", final_tables), ("outer_fold_biomarker_evidence", fold_tables))
                  for frame in tables.values()]
    evidence = (pd.concat(components, ignore_index=True) if components else _empty_evidence(
        ["Model", "Protein", "MeanImportance", "Rank", "ImportanceSource", "IsTrueSHAP", "AttributionScope"]))
    evidence.to_csv(f"{prefix}_independent_biomarker_evidence.csv", index=False)
    mixed_sources = analysis is None and _mixed_attribution_sources(prefix, task, importance_tables)
    model_evidence = _relative_attribution_records(importance_tables.items())
    if model_evidence.empty:
        model_evidence = _empty_evidence(["Model", "Protein", "AttributionSource", "WithinModelImportance",
                                               "FoldNormalizedImportance", "FinalNormalizedImportance", "ValidAttributionFolds"])
    model_evidence.to_csv(f"{prefix}_model_attribution_evidence.csv", index=False)
    importance_df = pd.DataFrame() if mixed_sources else model_evidence
    scoped_tables = importance_tables
    if analysis is not None:
        identities = {_model_identity(name) for name in contributing}
        scoped_tables = {name: table for name, table in importance_tables.items() if _model_identity(name) in identities}
        importance_df = _relative_attribution_records(scoped_tables.items())
    if mixed_sources:
        frequency = None  # Scoped group stability is carried by group recommendations.
    if not importance_df.empty:
        importance_summary = importance_df.groupby("Protein").agg(
            MeanImportance=("MeanImportance", "mean"),
            WithinModelImportance=("WithinModelImportance", "mean"),
            AttributionModelCount=("WithinModelImportance", "count"),
            PositiveTrueSHAPModelCount=("PositiveTrueSHAPModel", "count"),
            TrueSHAPSupportingModels=("PositiveTrueSHAPModel", _supporting_model_list),
            MeanRank=("Rank", "mean"),
            SupportingModels=("Model", lambda s: ";".join(sorted(set(map(str, s))))),
            IsTrueSHAP=("IsTrueSHAP", "all"),
            ImportanceType=("ImportanceType", lambda s: ";".join(sorted(set(map(str, s))))),
            ImportanceSource=("ImportanceSource", lambda s: ";".join(sorted(set(map(str, s))))),
            **_ATTRIBUTION_SOURCE_COUNTS,
        ).reset_index()
        if importance_df["Model"].nunique() > 1:
            importance_summary["MeanImportance"] = np.nan
        importance_summary["MeanSHAP"] = importance_summary["MeanImportance"].where(importance_summary["IsTrueSHAP"])
    else:
        importance_summary = _empty_evidence(["Protein", "MeanImportance", "MeanSHAP", "MeanRank", "SupportingModels", "IsTrueSHAP", "ImportanceType", "ImportanceSource"])
    proteins = set()
    for table in (importance_summary, consensus, frequency):
        if table is not None and "Protein" in table:
            if table["Protein"].isna().any():
                raise ValueError("Missing protein identity in Recommendation evidence.")
            proteins.update(table["Protein"])
    recommended = pd.DataFrame({"Protein": pd.Series(sorted(proteins), dtype=object)})
    recommended = recommended.merge(importance_summary, on="Protein", how="left", validate="one_to_one")
    scoped_folds = {name: table for name, table in fold_tables.items() if analysis is None or _model_identity(name) in identities}
    if scoped_folds:
        fold_evidence = pd.concat(scoped_folds.values(), ignore_index=True)
        fold_components = fold_evidence.groupby("Protein", as_index=False).agg(FoldEvidenceModels=("Model", "nunique"))
        recommended = recommended.merge(fold_components, on="Protein", how="left", validate="one_to_one")
    if consensus is not None and "Protein" in consensus.columns:
        keep = [c for c in ["Protein", "ConsensusScore", "SupportFrequency", "NumberSupportingModels", "SupportingModels"] if c in consensus.columns]
        recommended = recommended.merge(
            consensus[keep].rename(
                columns={
                    "SupportFrequency": "ConsensusSupportFrequency",
                    "NumberSupportingModels": "ConsensusNumberSupportingModels",
                    "SupportingModels": "ConsensusSupportingModels",
                }
            ),
            on="Protein",
            how="left", validate="one_to_one",
        )
    if frequency is not None and "Protein" in frequency.columns:
        keep = [c for c in ["Protein", "StabilityScore", "BiomarkerStabilityScore", "SupportFrequency", "NumberSupportingModels", "SupportingModels"] if c in frequency.columns]
        recommended = recommended.merge(
            frequency[keep].rename(columns={"SupportingModels": "StabilitySupportingModels"}),
            on="Protein", how="left", validate="one_to_one",
        )
    # Absence from candidate attribution does not establish a measured composite score of zero.
    recommended["ConsensusScore"] = _numeric_or_default(recommended, "ConsensusScore", np.nan)
    recommended["StabilityScore"] = (
        _numeric_or_default(recommended, "StabilityScore", np.nan)
        if "StabilityScore" in recommended.columns
        else _numeric_or_default(recommended, "BiomarkerStabilityScore", np.nan)
    )
    if analysis is not None:
        for column in ("EvaluatedBiomarkerFolds", "BiomarkerFoldSupportCount"):
            if column in frequency:
                recommended[column] = recommended["Protein"].map(frequency.set_index("Protein")[column])
    recommended["MeanImportance"] = _numeric_or_default(recommended, "MeanImportance", np.nan)
    recommended["IsTrueSHAP"] = recommended.get("IsTrueSHAP", pd.Series(False, index=recommended.index)).fillna(False).astype(bool)
    recommended["MeanSHAP"] = recommended["MeanImportance"].where(recommended["IsTrueSHAP"])
    recommended["MeanRank"] = _numeric_or_default(recommended, "MeanRank", np.nan)
    stability_support = _numeric_or_default(recommended, "SupportFrequency", np.nan)
    consensus_support = _numeric_or_default(recommended, "ConsensusSupportFrequency", np.nan)
    recommended["SupportFrequency"] = stability_support.fillna(consensus_support)
    stability_models = _numeric_or_default(recommended, "NumberSupportingModels", np.nan)
    consensus_models = _numeric_or_default(recommended, "ConsensusNumberSupportingModels", np.nan)
    recommended["NumberSupportingModels"] = stability_models.fillna(consensus_models).astype("Int64")
    consensus_model_names = _text_or_default(recommended, "ConsensusSupportingModels", "")
    # The displayed model names must describe the same population as the count.
    recommended["SupportingModels"] = consensus_model_names.where(
        stability_models.isna(), _text_or_default(recommended, "StabilitySupportingModels", ""),
    )
    recommended["ImportanceType"] = _text_or_default(recommended, "ImportanceType", "ModelSpecificImportance")
    recommended["ImportanceSource"] = _text_or_default(recommended, "ImportanceSource", "ModelSpecificImportance")
    recommended["NormalizedImportance"] = _numeric_or_default(recommended, "WithinModelImportance", np.nan)
    recommended["PositiveTrueSHAPModelCount"] = _numeric_or_default(recommended, "PositiveTrueSHAPModelCount").fillna(0).astype(int)
    recommended["TrueSHAPSupportingModels"] = _text_or_default(recommended, "TrueSHAPSupportingModels")
    recommended["AttributionScope"] = pd.Series(
        _attribution_scope(scoped_tables.items()),
        index=recommended.index,
    ).where(recommended["NormalizedImportance"].notna())
    if analysis is not None:
        recommended["AnalysisMode"] = mode
        recommended["ContributingModels"] = ";".join(contributing)
        recommended["PerformanceSelectedModels"] = ";".join(selected)
        if mode == "unavailable":
            if not recommended.empty:
                raise ValueError("Unavailable canonical biomarker analysis contains Recommendation candidates.")
        else:
            recommended = _score_recommendations(recommended, single_model=mode == "single_model")
        # Keep a valid empty artifact for the historical group-output interface.
        _empty_evidence(["ComparisonGroup", "Protein", "NormalizedImportance", "ConsensusScore",
                              "StabilityScore", "RecommendedBiomarkerScore"]).to_csv(
            f"{prefix}_{GROUP_RECOMMENDATION_SUFFIX}", index=False)
    elif consensus is not None and not consensus.empty and "ComparisonGroup" in consensus:
        scope = _group_recommendations(prefix, task=task)
        group_ids = consensus["ComparisonGroup"].unique()
        if len(group_ids) != 1:
            raise ValueError("Canonical Recommendation cannot combine multiple Consensus groups.")
        scoped = scope.loc[scope["ComparisonGroup"].eq(group_ids[0])]
        if set(scoped["Protein"]) != set(consensus["Protein"]):
            raise ValueError("Canonical and scoped Consensus biomarker identities do not agree.")
        independent = recommended.loc[~recommended["Protein"].isin(scoped["Protein"])].copy()
        independent["ConsensusScore"] = np.nan
        recommended = pd.concat([scoped, _score_recommendations(independent)], ignore_index=True)
    else:
        _group_recommendations(prefix, task=task)
        recommended = _score_recommendations(recommended)
    columns = ["Protein", "ConfidenceScore", "ConsensusScore", "StabilityScore", "MeanImportance", "NormalizedImportance", "MeanSHAP", "MeanRank", "SupportFrequency", "NumberSupportingModels", "SupportingModels", "ConsensusSupportingModels", "ImportanceType", "ImportanceSource", "IsTrueSHAP", "FeatureRole", "Recommended", "RecommendedBiomarkerScore", "Feature", "AttributionScope", "FoldEvidenceModels", "ComparisonGroup", "EvaluatedBiomarkerFolds", "BiomarkerFoldSupportCount", "ContributingModels", "ImportanceBasis"]
    columns.extend(("EvaluatedSelectionModels", "EvaluatedAttributionModels", "AttributionModelCount",
                    "PositiveTrueSHAPModelCount", "TrueSHAPSupportingModels",
                    "AnalysisMode", "PerformanceSelectedModels", "ConsensusNumberSupportingModels",
                    *_ATTRIBUTION_SOURCE_COUNTS))
    recommended = (_empty_evidence(columns) if mode == "unavailable" else
                   recommended[[c for c in columns if c in recommended.columns]])
    recommended.to_csv(f"{prefix}_recommended_biomarkers.csv", index=False)
    if recommended.empty:
        _remove_owned_reliability_figures(prefix, ("recommended_biomarkers",))
    else:
        _plot_bar(recommended, "RecommendedBiomarkerScore", "Protein", "Recommended Biomarkers",
                  f"{prefix}_recommended_biomarkers.png",
                  subtitle=("Selected-model normalized importance and stability (no cross-model consensus)."
                            if mode == "single_model" else
                            "Integrated protein-level model attribution, stability, and consensus support."),
                  display_names=_reliability_display_names(prefix, recommended["Protein"]))
    output = Path(f"{prefix}_{GROUP_RECOMMENDATION_SUFFIX}")
    record.write_text(json.dumps({
        "prefix": Path(prefix).name, "task": task, "contract": GROUP_RECOMMENDATION_CONTRACT,
        "status": "available", "name": output.name, "sha256": file_sha256(output),
    }, indent=2) + "\n", encoding="utf-8")
    return recommended


def _numeric_or_default(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column in df.columns:
        return _consensus_metric(df, column, "biomarker evidence", undefined_allowed=True).fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def _text_or_default(df: pd.DataFrame, column: str, default: str = "") -> pd.Series:
    if column in df.columns:
        return df[column].fillna(default).astype(str)
    return pd.Series([default] * len(df), index=df.index, dtype=str)


def _excel_col(idx: int) -> str:
    letters = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _cell_xml(value, row_idx: int, col_idx: int) -> str:
    ref = f"{_excel_col(col_idx)}{row_idx}"
    if pd.isna(value):
        return f'<c r="{ref}"/>'
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return f'<c r="{ref}"><v>{float(value)}</v></c>'
    return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'


def write_simple_xlsx(path: str, sheets: dict[str, pd.DataFrame]) -> None:
    safe_names = []
    for idx, name in enumerate(sheets, start=1):
        clean = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)[:31] or f"Sheet{idx}"
        if clean in safe_names:
            clean = f"{clean[:27]}_{idx}"
        safe_names.append(clean)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "<?xml version='1.0' encoding='UTF-8'?><Types xmlns='http://schemas.openxmlformats.org/package/2006/content-types'><Default Extension='rels' ContentType='application/vnd.openxmlformats-package.relationships+xml'/><Default Extension='xml' ContentType='application/xml'/><Override PartName='/xl/workbook.xml' ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml'/>" + "".join(f"<Override PartName='/xl/worksheets/sheet{i}.xml' ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml'/>" for i in range(1, len(safe_names) + 1)) + "</Types>")
        zf.writestr("_rels/.rels", "<?xml version='1.0' encoding='UTF-8'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'><Relationship Id='rId1' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument' Target='xl/workbook.xml'/></Relationships>")
        zf.writestr("xl/_rels/workbook.xml.rels", "<?xml version='1.0' encoding='UTF-8'?><Relationships xmlns='http://schemas.openxmlformats.org/package/2006/relationships'>" + "".join(f"<Relationship Id='rId{i}' Type='http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet' Target='worksheets/sheet{i}.xml'/>" for i in range(1, len(safe_names) + 1)) + "</Relationships>")
        zf.writestr("xl/workbook.xml", "<?xml version='1.0' encoding='UTF-8'?><workbook xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main' xmlns:r='http://schemas.openxmlformats.org/officeDocument/2006/relationships'><sheets>" + "".join(f"<sheet name='{escape(name)}' sheetId='{i}' r:id='rId{i}'/>" for i, name in enumerate(safe_names, start=1)) + "</sheets></workbook>")
        for idx, ((_, df), _) in enumerate(zip(sheets.items(), safe_names), start=1):
            columns = list(df.columns)
            rows = ["<row r='1'>" + "".join(_cell_xml(col, 1, c) for c, col in enumerate(columns)) + "</row>"]
            for r, (_, row) in enumerate(df.iterrows(), start=2):
                rows.append(f"<row r='{r}'>" + "".join(_cell_xml(row[col], r, c) for c, col in enumerate(columns)) + "</row>")
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", "<?xml version='1.0' encoding='UTF-8'?><worksheet xmlns='http://schemas.openxmlformats.org/spreadsheetml/2006/main'><sheetData>" + "".join(rows) + "</sheetData></worksheet>")


def write_publication_summary(prefix: str, task: str = "classification", input_csv: str | None = None) -> None:
    file_map = {
        "Individual Fold Metrics": f"{prefix}_consensus_model_candidates.csv",
        "Selected Model Stability": f"{prefix}_consensus_selected_model_stability.csv",
        "Verified Fold Comparisons": f"{prefix}_consensus_comparative_metrics.csv",
        "Consensus Group Biomarkers": f"{prefix}_consensus_group_biomarkers.csv",
        "Consensus Group Availability": f"{prefix}_consensus_group_summary.csv",
        "Group Recommendations": f"{prefix}_{GROUP_RECOMMENDATION_SUFFIX}",
        "Independent Biomarker Evidence": f"{prefix}_independent_biomarker_evidence.csv",
        "Model Attribution Evidence": f"{prefix}_model_attribution_evidence.csv",
        "Consensus Biomarkers": f"{prefix}_consensus_biomarkers.csv",
        "Consensus Summary": f"{prefix}_consensus_biomarker_summary.csv",
        "Biomarker Frequency": f"{prefix}_biomarker_frequency.csv",
        "Stability Summary": f"{prefix}_biomarker_stability_summary.csv",
        "Recommended Biomarkers": f"{prefix}_recommended_biomarkers.csv",
        "Hub Proteins": f"{prefix}_hub_proteins.csv",
        "Consensus Hub Proteins": f"{prefix}_consensus_hub_proteins.csv",
    }
    sheets = {name: df for name, path in file_map.items() if (df := _read_csv(path)) is not None and not df.empty}
    summary_rows = [{"Field": "Task", "Value": task}, {"Field": "Prefix", "Value": prefix}]
    analysis = read_biomarker_analysis(sheets.get("Consensus Summary"))
    if analysis is not None:
        mode, contributing, selected = analysis
        summary_rows.extend([
            {"Field": "Biomarker Analysis Mode", "Value": mode},
            {"Field": "Performance-selected Models", "Value": ";".join(selected)},
            {"Field": "Attribution Models", "Value": ";".join(contributing)},
        ])
    if input_csv and os.path.exists(input_csv):
        df = pd.read_csv(input_csv)
        summary_rows += [
            {"Field": "Dataset", "Value": input_csv},
            {"Field": "Samples", "Value": len(df)},
            {"Field": "Features", "Value": len([c for c in df.columns if c not in {"SampleID", "Label"}])},
        ]
    rec = sheets.get("Recommended Biomarkers")
    if rec is not None and "RecommendedBiomarkerScore" in rec:
        ranked = rec.loc[_consensus_metric(rec, "RecommendedBiomarkerScore", prefix, undefined_allowed=True).notna()]
        if not ranked.empty:
            summary_rows.append({"Field": "Top Recommended Biomarker", "Value": ranked.iloc[0].get("Protein", "")})
    cand = sheets.get("Individual Fold Metrics")
    if cand is not None and not cand.empty:
        regression = task == "regression" or (task == "ppi" and "MeanRMSE" in cand)
        metrics = [("MeanRMSE", True), ("MeanMAE", True), ("MeanR2", False)] if regression else [("MeanAUC", False), ("MeanWeightedF1", False)]
        compared = sheets.get("Verified Fold Comparisons")
        if compared is not None and compared["ComparisonGroup"].nunique() == 1:
            order = [name for name, _ in metrics]
            best = compared.sort_values([*order, "Model"], ascending=[*(direction for _, direction in metrics), True]).iloc[0]
            summary_rows.append({"Field": "Best Model", "Value": best["Model"]})
            summary_rows.append({"Field": "Best Model Basis", "Value": (
                f"Verified group {best['ComparisonGroup']}, model-specific valid outer folds; not pooled OOF ranking."
            )})
        else:
            summary_rows.append({"Field": "Model Comparison Availability", "Value": "No single verified shared Consensus comparison."})
    summary = pd.DataFrame(summary_rows)
    sheets = {"Publication Summary": summary, **sheets}
    summary.to_csv(f"{prefix}_publication_summary.csv", index=False)
    if not sheets:
        return
    out = f"{prefix}_publication_summary.xlsx"
    try:
        with pd.ExcelWriter(out) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name[:31], index=False)
    except Exception:
        write_simple_xlsx(out, sheets)


def run_publication_biomarker_analysis(prefix: str, task: str = "classification", input_csv: str | None = None) -> None:
    run_stability(prefix)
    run_consensus(prefix, task=task)
    run_recommended(prefix, task=task)
    write_publication_summary(prefix, task=task, input_csv=input_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate biomarker stability, consensus, and recommended biomarker outputs.")
    parser.add_argument("--input", default=None, help="Task input directory containing SHAP and model metric artifacts.")
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("-t", "--task", default="classification", choices=["classification", "regression"])
    parser.add_argument("-i", "--csv", default=None)
    args = parser.parse_args()
    prefix = build_output_prefix(args.input or args.csv, args.prefix)
    set_global_seed(args.seed)
    outdir = task_output_dir(args.outdir, "biomarker_reliability")
    stage_task_inputs(args.input, outdir, prefix)
    with task_run_context(args.outdir, "biomarker_reliability"):
        run_publication_biomarker_analysis(prefix, args.task, args.csv)


if __name__ == "__main__":
    main()
