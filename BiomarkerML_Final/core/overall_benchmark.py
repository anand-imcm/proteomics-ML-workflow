from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_ROOT = Path(__file__).resolve().parent
ROOT = SCRIPT_ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.classification_metrics import classification_sensitivity_specificity

try:
    from .publication_utils import (
        _display_scale,
        DEFAULT_RANDOM_STATE,
        POOLED_OOF_SCOPE,
        PUBLICATION_COLORS,
        add_bar_value_labels,
        add_common_cli_arguments,
        build_output_prefix,
        write_metric_figure_bundle,
        configure_publication_plots,
        plot_metric_bars,
        set_global_seed,
        style_publication_axis,
        task_output_dir,
        task_run_context,
        write_artifact_alias,
    )
except ImportError:
    from publication_utils import (
        _display_scale,
        DEFAULT_RANDOM_STATE,
        POOLED_OOF_SCOPE,
        PUBLICATION_COLORS,
        add_bar_value_labels,
        add_common_cli_arguments,
        build_output_prefix,
        write_metric_figure_bundle,
        configure_publication_plots,
        plot_metric_bars,
        set_global_seed,
        style_publication_axis,
        task_output_dir,
        task_run_context,
        write_artifact_alias,
    )


def run_overall_benchmark_task(args) -> None:
    prefix = build_output_prefix(args.input, args.prefix)
    source = Path(args.input).resolve()
    dataset = getattr(args, "dataset", None)
    reference_input = Path(dataset).resolve() if dataset is not None and args.task == "regression" else None
    if not source.is_dir():
        raise SystemExit(f"ERROR: Model-output directory not found: {source}")
    if getattr(args, "isolate_inputs", False):
        localized = Path(args.outdir).resolve() / "overall_benchmark" / "_localized_models"
        if source == localized or source in localized.parents:
            raise SystemExit("ERROR: Benchmark input must be a model-task directory, not an ancestor of its output directory.")
        if localized.exists():
            raise SystemExit(f"ERROR: Benchmark localized-input directory already exists: {localized}")
        localized.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, localized)
        source = localized
    set_global_seed(getattr(args, "seed", DEFAULT_RANDOM_STATE))
    task_output_dir(args.outdir, "overall_benchmark")
    with task_run_context(args.outdir, "overall_benchmark"):
        if args.task == "classification":
            run_classification_benchmark(prefix, source)
        else:
            run_regression_benchmark(prefix, source, reference_input=reference_input)


_RANK_CRITERIA = {
    "classification": (["OOF AUC", "Weighted F1", "Accuracy"], [False, False, False]),
    "regression": (["RMSE", "R2"], [True, False]),
}
_REFERENCE_SCOPE = "pooled_oof_outer_training_mean_and_median"
_COMPONENT_FIELDS = {
    "classification": {"AUCRelativeScore": "OOF AUC", "F1RelativeScore": "Weighted F1"},
    "regression": {"RMSERelativeScore": "RMSE", "MAERelativeScore": "MAE", "R2RelativeScore": "R2"},
}


def rank_benchmark_evidence(table: pd.DataFrame, task: str) -> pd.DataFrame:
    """Apply the existing ranking, independently of the Consensus composite."""
    fields, directions = _RANK_CRITERIA[task]
    return table.sort_values([*fields, "Model"], ascending=[*directions, True])


def _bounded_reference_error(error, reference):
    result = pd.Series(np.nan, index=error.index, dtype=float)
    available = error.notna() & reference.notna()
    zero = available & reference.eq(0)
    result.loc[zero] = error.loc[zero].eq(0).astype(float)
    small = available & reference.gt(0) & error.le(reference)
    large = available & reference.gt(0) & error.gt(reference)
    result.loc[small] = 1 / (1 + error.loc[small] / reference.loc[small])
    ratio = reference.loc[large] / error.loc[large]
    result.loc[large] = ratio / (1 + ratio)
    return result


def benchmark_relative_performance(table, task):
    """Compute the descriptive fallback score using only published Benchmark quantities."""
    result = table.copy()

    def metric(column, lower=None, upper=None):
        values = pd.to_numeric(result[column], errors="raise") if column in result else pd.Series(np.nan, index=result.index)
        defined = values.dropna()
        if (not np.isfinite(defined.to_numpy(dtype=float)).all()
                or (lower is not None and defined.lt(lower).any())
                or (upper is not None and defined.gt(upper).any())):
            raise ValueError(f"Invalid published Benchmark {column} for Consensus.")
        return values

    fields = _COMPONENT_FIELDS[task]
    if task == "classification":
        for component, label in fields.items():
            values = metric(label, 0, 1)
            best = values.max()
            result[component] = values.where(values.isna(), 1.) if best == 0 else values / best
        basis = "pooled_benchmark_auc_and_weighted_f1_relative_to_best"
    else:
        scope = result.get("ReferenceEvidenceScope", pd.Series(None, index=result.index, dtype=object))
        result["ReferenceEvidenceScope"] = scope
        for label in ("RMSE", "MAE"):
            value, reference = metric(label, 0), metric(f"Reference{label}", 0)
            if (reference.notna() & ~scope.eq(_REFERENCE_SCOPE)).any():
                raise ValueError(f"Unverified published Benchmark Reference{label} scope.")
            result[f"Reference{label}"] = reference
            result[f"{label}RelativeScore"] = _bounded_reference_error(value, reference)
        # A historical CSV may infer an integer dtype; subtract in float64
        # so a valid very negative R2 cannot wrap the denominator.
        result["R2RelativeScore"] = 1 / (2 - metric("R2", upper=1).astype(float))
        basis = "pooled_benchmark_outer_training_reference_and_r2"
    result["RelativePerformanceScore"] = result[list(fields)].mean(axis=1, skipna=False)
    result["RelativePerformanceStatus"] = np.where(result["RelativePerformanceScore"].notna(), "available", "incomplete_components")
    result["RelativePerformanceBasis"] = basis
    return result


def benchmark_relative_cutoff(table, task):
    """Compare complete composites before rounding ratios, sums or the cutoff."""
    from fractions import Fraction

    def values(key):
        return [Fraction(str(x)) for x in table[key]]

    if task == "classification":
        auc, f1 = values("OOF AUC"), values("Weighted F1")
        best_auc, best_f1 = max(auc), max(f1)
        scores = [((a / best_auc if best_auc else Fraction(1)) +
                   (f / best_f1 if best_f1 else Fraction(1))) / 2 for a, f in zip(auc, f1)]
    else:
        def bounded(error, reference):
            return reference / (reference + error) if reference or error else Fraction(1)

        scores = [(bounded(r, rr) + bounded(m, rm) + 1 / (2 - r2)) / 3
                  for r, rr, m, rm, r2 in zip(values("RMSE"), values("ReferenceRMSE"),
                                              values("MAE"), values("ReferenceMAE"), values("R2"))]
    best = max(scores)
    cutoff = best * Fraction(9, 10)
    return float(best), float(cutoff), [model for model, q in zip(table["Model"], scores) if q >= cutoff]


def benchmark_selection_filenames(prefix: str, task: str) -> tuple[str, str]:
    return f"{prefix}_{task}_model_ranking.csv", f"{prefix}_{task}_best_model_summary.json"


def benchmark_evidence_filenames(prefix, task):
    return (*benchmark_selection_filenames(prefix, task), f"{prefix}_{task}_individual_oof_metrics.csv")


def _write_benchmark_selection(prefix, task, ranking, summary, descriptive):
    from core.data_contracts import file_sha256

    _write_table_outputs(prefix, f"{task}_model_ranking.csv", ranking)
    name, _ = benchmark_selection_filenames(prefix, task)
    sources = {scope[0] for _, _, scope in descriptive if scope is not None}
    if len(sources) == 1:
        summary["InputSHA256"] = next(iter(sources))
    summary["RankingSHA256"] = file_sha256(name)
    _write_json_outputs(prefix, f"{task}_best_model_summary.json", summary)


def _publish_benchmark_individual(prefix, task, comparison, descriptive, scope):
    from core.data_contracts import file_sha256

    comparison = benchmark_relative_performance(comparison, task)
    eligible = "same_analysis" if scope == "descriptive" else "single_model" if len(comparison) == 1 else None
    if eligible is None:
        comparison.loc[:, [*_COMPONENT_FIELDS[task], "RelativePerformanceScore"]] = np.nan
        comparison["RelativePerformanceStatus"] = "unverified_common_analysis"
    suffix = f"{task}_individual_oof_metrics.csv"
    _write_table_outputs(prefix, suffix, comparison)
    metadata = {"IndividualOOFSHA256": file_sha256(f"{prefix}_{suffix}")}
    if eligible is not None:
        metadata.update(ConsensusPopulationScope=eligible, Target="Label")
        sources = {plan[0] for _, _, plan in descriptive if plan is not None}
        if len(sources) == 1:
            metadata["InputSHA256"] = next(iter(sources))
    return comparison, metadata


def _read_benchmark_result(directory, prefix, task, *, input_sha256=None):
    """Resolve only published, current-prefix scientific outputs."""
    from core.data_contracts import file_sha256
    from core.task_interfaces import CLASSIFICATION_MODELS, REGRESSION_MODELS

    registered = {_model_identity(name) for name in
                  {"classification": CLASSIFICATION_MODELS, "regression": REGRESSION_MODELS}[task]}
    ranking, declaration = (directory / name for name in benchmark_selection_filenames(prefix, task))
    summary = {}
    if declaration.exists() or declaration.is_symlink():
        summary = json.loads(declaration.read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or summary.get("Task", task) != task:
            raise ValueError(f"Wrong task in Overall Benchmark selection: {declaration}")
        for key in ("Prefix", "RunPrefix"):
            if key in summary and summary[key] != prefix:
                raise ValueError(f"Wrong run prefix in Overall Benchmark selection: {declaration}")
    best = summary.get("BestModel")
    if "BestModel" in summary and (not isinstance(best, str) or _model_identity(best) not in registered):
        raise ValueError(f"Invalid best model in Overall Benchmark selection: {declaration}")
    ranking_hash = summary.get("RankingSHA256")
    if "RankingSHA256" in summary and (not ranking.is_file() or file_sha256(ranking) != ranking_hash):
        raise ValueError(f"Missing or altered Overall Benchmark ranking: {ranking}")

    def verify_source(value, path):
        if (not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None
                or (input_sha256 is not None and value != input_sha256)):
            raise ValueError(f"Wrong input dataset in Overall Benchmark selection: {path}")

    if "InputSHA256" in summary:
        verify_source(summary["InputSHA256"], declaration)
    if "Target" in summary and summary["Target"] != "Label":
        raise ValueError(f"Wrong target in Overall Benchmark selection: {declaration}")
    if summary.get("Metrics") is not None:
        if not isinstance(summary["Metrics"], dict):
            raise ValueError(f"Invalid Overall Benchmark metric declaration: {declaration}")
        for value in summary["Metrics"].values():
            if value is not None and (type(value) not in {int, float} or not math.isfinite(value)):
                raise ValueError(f"Invalid Overall Benchmark metric declaration: {declaration}")
    if summary.get("ComparisonScope") in {"individual", "unavailable"}:
        if best is not None or "RankingSHA256" in summary:
            raise ValueError(f"Contradictory Overall Benchmark selection availability: {declaration}")
        return None, None, summary
    if not ranking.exists() and not ranking.is_symlink():
        return best, None, summary
    if not ranking.is_file():
        raise ValueError(f"Missing or invalid Overall Benchmark ranking: {ranking}")
    table = _read_first_csv([ranking])
    if table is None or table.empty or "Model" not in table or ("Rank" not in table and len(table) != 1):
        raise ValueError(f"Invalid Overall Benchmark ranking schema: {ranking}")
    ranks = pd.to_numeric(table["Rank"], errors="raise") if "Rank" in table else pd.Series(1, index=table.index)
    if sorted(ranks.tolist()) != list(range(1, len(table) + 1)):
        raise ValueError(f"Invalid Overall Benchmark rank identities: {ranking}")
    models = table["Model"].map(_model_identity)
    if not models.isin(registered).all() or models.duplicated().any():
        raise ValueError(f"Invalid or duplicate models in Overall Benchmark ranking: {ranking}")
    for key, identity in (("Task", task), ("RunPrefix", prefix), ("Prefix", prefix)):
        if key in table and not table[key].eq(identity).all():
            raise ValueError(f"Wrong {key} in Overall Benchmark ranking: {ranking}")
    if "ComparisonGroup" in table or ("ComparisonScope" in table and
                                     table["ComparisonScope"].astype(str).str.lower().isin({"individual", "individual oof", "unavailable"}).any()):
        raise ValueError(f"Overall Benchmark ranking does not declare a run-level model selection: {ranking}")
    if "InputSHA256" in table:
        hashes = table["InputSHA256"].dropna().unique()
        if len(hashes) > 1 or (len(hashes) and "InputSHA256" in summary and hashes[0] != summary["InputSHA256"]):
            raise ValueError(f"Conflicting input datasets in Overall Benchmark ranking: {ranking}")
        if len(hashes):
            verify_source(hashes[0], ranking)
    recorded = table.loc[ranks.eq(1), "Model"].item()
    if best is not None and _model_identity(recorded) != _model_identity(best):
        raise ValueError(f"Overall Benchmark rank one disagrees with its best-model summary: {ranking}")
    return recorded, table, summary


def read_benchmark_selection(directory: Path, prefix: str, task: str, *, input_sha256=None) -> str | None:
    """Retain the displayed best-model API; Consensus separately recognizes scientific ties."""
    best, _, _ = _read_benchmark_result(directory, prefix, task, input_sha256=input_sha256)
    return best


def read_benchmark_fallback(directory, prefix, task, *, input_sha256=None):
    from core.data_contracts import file_sha256
    from core.task_interfaces import CLASSIFICATION_MODELS, REGRESSION_MODELS

    best, ranking, summary = _read_benchmark_result(directory, prefix, task, input_sha256=input_sha256)
    table = ranking
    if summary.get("ConsensusPopulationScope") in {"same_analysis", "single_model"}:
        path = directory / benchmark_evidence_filenames(prefix, task)[-1]
        if not path.is_file() or file_sha256(path) != summary.get("IndividualOOFSHA256"):
            raise ValueError(f"Missing or changed published Benchmark fallback evidence: {path}")
        table = _read_first_csv([path])
        registered = CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS
        registered = {_model_identity(model) for model in registered}
        if "Model" not in table or table.empty:
            raise ValueError(f"Missing model identities in published Benchmark fallback evidence: {path}")
        for column, expected in (("Task", task), ("Prefix", prefix), ("RunPrefix", prefix)):
            if column in table and not table[column].eq(expected).all():
                raise ValueError(f"Wrong {column} in published Benchmark fallback evidence: {path}")
        if "InputSHA256" in table:
            hashes = table["InputSHA256"].dropna().unique()
            expected = summary.get("InputSHA256", input_sha256)
            if len(hashes) > 1 or (len(hashes) and (re.fullmatch(r"[a-f0-9]{64}", hashes[0]) is None
                                                  or (expected is not None and hashes[0] != expected))):
                raise ValueError(f"Conflicting input datasets in published Benchmark fallback evidence: {path}")
        identities = table["Model"].map(_model_identity)
        if (not identities.isin(registered).all() or identities.duplicated().any()
                or (summary["ConsensusPopulationScope"] == "single_model" and len(identities) != 1)
                or (ranking is not None and set(identities) != set(ranking["Model"].map(_model_identity)))):
            raise ValueError(f"Inconsistent published Benchmark fallback model population: {path}")
        if (ranking is None and summary["ConsensusPopulationScope"] == "same_analysis"
                and "InputSHA256" not in summary
                and ("InputSHA256" not in table or table["InputSHA256"].isna().any())):
            return None, []  # No authoritative dataset identity for a new cross-model selection.
    ties = [best] if best is not None else []
    fields, _ = _RANK_CRITERIA[task]
    if ranking is not None and set(fields).issubset(ranking):
        quantities = ranking[fields].apply(pd.to_numeric, errors="raise")
        if np.isinf(quantities.to_numpy(dtype=float)).any():
            raise ValueError("Non-finite published Overall Benchmark ranking metric.")
        first = quantities.loc[ranking["Model"].map(_model_identity).eq(_model_identity(best))].iloc[0]
        if first.notna().any():
            matches = quantities.eq(first) | (quantities.isna() & first.isna())
            ties = ranking.loc[matches.all(axis=1), "Model"].tolist()
        else:
            ties = []  # A rank assigned only by model name is not performance evidence.
    elif ranking is None and table is not None:
        # Rank only for descriptive selection; never invent a published Rank
        # or promote these model-specific observations to a paired comparison.
        quantities = table.reindex(columns=fields).apply(pd.to_numeric, errors="raise")
        if np.isinf(quantities.to_numpy(dtype=float)).any():
            raise ValueError("Non-finite published individual Benchmark metric.")
        if task == "classification" and any(
            not quantities[field].dropna().between(0, 1).all() for field in fields
        ):
            raise ValueError("Invalid classification Benchmark ranking metric.")
        if task == "regression" and (quantities["RMSE"].lt(0).any() or quantities["R2"].gt(1).any()):
            raise ValueError("Invalid regression Benchmark ranking metric.")
        if quantities.notna().any().any():
            ranked = rank_benchmark_evidence(quantities.assign(Model=table["Model"]), task)
            first = ranked[fields].iloc[0]
            matches = quantities.eq(first) | (quantities.isna() & first.isna())
            ties = sorted(table.loc[matches.all(axis=1), "Model"])
    if table is not None and ranking is not None and "Rank" in ranking:
        ranks = ranking.set_index(ranking["Model"].map(_model_identity))["Rank"]
        table = table.assign(Rank=table["Model"].map(_model_identity).map(ranks))
    if table is not None:
        required = [*_COMPONENT_FIELDS[task], "RelativePerformanceScore"]
        # Older rankings need not publish a composite. Missing inputs stay
        # unavailable; the authoritative ranking can still support Level 3.
        if task == "regression" and "ConsensusPopulationScope" not in summary and "ReferenceEvidenceScope" not in table:
            # No evidence of training-only references. Never infer their
            # statistical scope merely from a legacy column name.
            table = table.drop(columns=["ReferenceRMSE", "ReferenceMAE"], errors="ignore")
        derived = benchmark_relative_performance(table, task)
        if "ConsensusPopulationScope" not in summary or not set(required).issubset(table):
            table = derived
        scores = table[required].apply(pd.to_numeric, errors="raise")
        complete = scores.iloc[:, :-1].notna().all(axis=1)
        if ((scores.notna() & ((scores < 0) | (scores > 1))).any().any()
                or not complete.equals(scores["RelativePerformanceScore"].notna())
                or not np.allclose(scores.to_numpy(dtype=float), derived[required].to_numpy(dtype=float),
                                   rtol=8 * np.finfo(float).eps, atol=0, equal_nan=True)):
            raise ValueError("Invalid published Benchmark relative-performance score or component availability.")
    return table, ties


def run_classification_benchmark(prefix: str, source_dir: Path = Path(".")) -> None:
    evidence, descriptive = _benchmark_comparison_evidence(prefix, source_dir, "classification")
    rows = []
    roc_curves = []
    for model_dir in _model_directories(source_dir):
        metrics = _read_classification_model(model_dir, prefix)
        if metrics is None:
            continue
        rows.append(metrics)
        _write_classification_publication_metrics(model_dir, prefix, metrics)
        roc_curves.extend(_read_model_roc(model_dir, prefix, metrics["Model"]))

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        _write_json_outputs(prefix, "classification_best_model_summary.json",
                            {"Task": "classification", "ComparisonScope": "unavailable", "Reason": "No held-out model metrics."})
        return
    scope = _descriptive_benchmark_status(descriptive, rows)
    comparison, fallback = _publish_benchmark_individual(prefix, "classification", comparison, descriptive, scope)
    if (scope in {"legacy_unknown", "incompatible", "individual"}
            or not comparison[_RANK_CRITERIA["classification"][0]].notna().any().any()):
        _write_descriptive_groups(prefix, "classification", descriptive, comparison)
        groups = _write_benchmark_comparison_groups(prefix, "classification", evidence)
        _write_table_outputs(prefix, "classification_model_comparison.csv", comparison.assign(ComparisonScope="Individual OOF"))
        _write_json_outputs(prefix, "classification_best_model_summary.json",
                            {"Task": "classification", "ComparisonScope": "individual", "DesignStatus": scope,
                             "VerifiedComparisonGroups": groups, "Reason": _comparison_unavailable_reason(scope, groups), **fallback})
        return
    comparison = rank_benchmark_evidence(comparison, "classification")
    comparison_out = comparison[
        ["Model", "Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC", "Sensitivity", "Specificity"]
    ].copy()
    ranking = comparison[["Model", "Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC"]].copy()
    ranking["Rank"] = np.arange(1, len(ranking) + 1)
    ranking = ranking[["Rank", "Model", "OOF AUC", "Weighted F1", "Accuracy", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC"]]

    best = ranking.iloc[0].to_dict()
    has_auc = np.isfinite(ranking["OOF AUC"]).any()
    summary = {
        "Task": "classification",
        "BestModel": best["Model"],
        "SelectionCriterion": (
            "Highest pooled outer-fold OOF AUC; ties broken by Weighted F1 and then Accuracy."
            if has_auc else "Pooled OOF AUC unavailable; highest Weighted F1, then Accuracy."
        ),
        "Reason": _classification_reason(best),
        "Metrics": _json_metrics(
            comparison.iloc[0].to_dict(),
            ["OOF AUC", "Weighted F1", "Accuracy", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC", "Sensitivity", "Specificity"],
        ),
    }

    summary.update(ComparisonScope="Descriptive: own valid OOF per model", PairedComparison=False,
                   VerifiedComparisonGroups=_write_benchmark_comparison_groups(prefix, "classification", evidence), **fallback)
    comparison_out["ComparisonScope"] = ranking["ComparisonScope"] = summary["ComparisonScope"]
    for column in _coverage_and_fold_columns(comparison):
        if column in comparison:
            comparison_out[column] = comparison[column]
            ranking[column] = comparison[column]
    _write_table_outputs(prefix, "classification_model_comparison.csv", comparison_out)
    _write_benchmark_selection(prefix, "classification", ranking, summary, descriptive)
    _plot_all_model_roc(roc_curves, "Descriptive ROC: model-specific held-out samples", f"{prefix}_all_models_roc_comparison.png")
    _plot_ranking(comparison, "Accuracy", "Accuracy Ranking", f"{prefix}_accuracy_ranking.png", higher_is_better=True, ylim=(0.0, 1.12))
    _plot_ranking(comparison, "Weighted F1", "Weighted F1 Ranking", f"{prefix}_weighted_f1_ranking.png", higher_is_better=True, ylim=(0.0, 1.12))
    _plot_ranking(comparison, "OOF AUC", "Pooled OOF AUC Ranking", f"{prefix}_macro_auc_ranking.png", higher_is_better=True, ylim=(0.0, 1.12))
    _plot_overall_performance_summary(
        comparison,
        ["Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "Sensitivity", "Specificity"],
        "Overall Classification Performance Summary",
        f"{prefix}_overall_performance_summary.png",
        higher_is_better={
            "Accuracy": True,
            "Weighted F1": True,
            "OOF AUC": True,
            "OOF Micro AUC": True,
            "Sensitivity": True,
            "Specificity": True,
        },
    )
    _alias_benchmark_outputs(prefix, [
        "all_models_roc_comparison.png",
        "accuracy_ranking.png",
        "weighted_f1_ranking.png",
        "macro_auc_ranking.png",
        "overall_performance_summary.png",
    ])


def run_regression_benchmark(prefix: str, source_dir: Path = Path("."), *, reference_input=None) -> None:
    evidence, descriptive = _benchmark_comparison_evidence(prefix, source_dir, "regression")
    rows = []
    predictions = []
    for model_dir in _model_directories(source_dir):
        metrics = _read_regression_model(model_dir, prefix, with_reference=True, reference_input=reference_input)
        if metrics is None:
            continue
        rows.append(metrics)
        pred = _read_regression_predictions(model_dir, prefix, metrics["Model"])
        if pred is not None:
            predictions.append(pred)

    comparison = pd.DataFrame(rows)
    if comparison.empty:
        _write_json_outputs(prefix, "regression_best_model_summary.json",
                            {"Task": "regression", "ComparisonScope": "unavailable", "Reason": "No held-out model metrics."})
        return
    scope = _descriptive_benchmark_status(descriptive, rows)
    comparison, fallback = _publish_benchmark_individual(prefix, "regression", comparison, descriptive, scope)
    if (scope in {"legacy_unknown", "incompatible", "individual"}
            or not comparison[_RANK_CRITERIA["regression"][0]].notna().any().any()):
        _write_descriptive_groups(prefix, "regression", descriptive, comparison)
        groups = _write_benchmark_comparison_groups(prefix, "regression", evidence)
        _write_table_outputs(prefix, "regression_model_comparison.csv", comparison.assign(ComparisonScope="Individual OOF"))
        _write_json_outputs(prefix, "regression_best_model_summary.json",
                            {"Task": "regression", "ComparisonScope": "individual", "DesignStatus": scope,
                             "VerifiedComparisonGroups": groups, "Reason": _comparison_unavailable_reason(scope, groups), **fallback})
        return
    comparison = rank_benchmark_evidence(comparison, "regression")
    comparison_out = comparison[["Model", "RMSE", "MAE", "R2"]].copy()
    ranking = comparison_out.copy()
    ranking["Rank"] = np.arange(1, len(ranking) + 1)
    ranking = ranking[["Rank", "Model", "RMSE", "MAE", "R2"]]

    best = ranking.iloc[0].to_dict()
    summary = {
        "Task": "regression",
        "BestModel": best["Model"],
        "SelectionCriterion": "Lowest RMSE; ties broken by highest R2.",
        "Reason": _regression_reason(best),
        "Metrics": _json_metrics(best, ["RMSE", "MAE", "R2"]),
    }

    summary.update(ComparisonScope="Descriptive: own valid OOF per model", PairedComparison=False,
                   VerifiedComparisonGroups=_write_benchmark_comparison_groups(prefix, "regression", evidence), **fallback)
    comparison_out["ComparisonScope"] = ranking["ComparisonScope"] = summary["ComparisonScope"]
    for column in _coverage_and_fold_columns(comparison):
        if column in comparison:
            comparison_out[column] = comparison[column]
            ranking[column] = comparison[column]
    _write_table_outputs(prefix, "regression_model_comparison.csv", comparison_out)
    _write_benchmark_selection(prefix, "regression", ranking, summary, descriptive)
    _plot_prediction_comparison(predictions, "Prediction Scatter Comparison", f"{prefix}_prediction_scatter_comparison.png")
    _plot_ranking(comparison, "RMSE", "RMSE Ranking", f"{prefix}_rmse_ranking.png", higher_is_better=False)
    _plot_ranking(comparison, "MAE", "MAE Ranking", f"{prefix}_mae_ranking.png", higher_is_better=False)
    _plot_ranking(comparison, "R2", "R2 Ranking", f"{prefix}_r2_ranking.png", higher_is_better=True)
    _plot_overall_performance_summary(
        comparison,
        ["RMSE", "MAE", "R2"],
        "Overall Regression Performance Summary",
        f"{prefix}_overall_performance_summary.png",
        higher_is_better={"RMSE": False, "MAE": False, "R2": True},
    )
    _alias_benchmark_outputs(prefix, [
        "prediction_scatter_comparison.png",
        "rmse_ranking.png",
        "mae_ranking.png",
        "r2_ranking.png",
        "overall_performance_summary.png",
    ])


def _model_directories(base: Path) -> list[Path]:
    return sorted([path for path in base.iterdir() if path.is_dir()], key=lambda path: path.name.lower())


def _comparison_unavailable_reason(scope: str, groups: int = 0) -> str:
    if groups:
        return f"No verified global OOF ranking. {groups} verified group comparison(s) are reported separately."
    if scope == "legacy_unknown":
        return "Evaluation-design provenance is missing; only individual OOF metrics are shown."
    return "No verified common OOF comparison; only individual OOF metrics are shown."


def _oof_evaluation_design(manifest, context, class_axis=()):
    """Identify CV by input bytes and paired training/held-out memberships."""
    from core.data_contracts import outer_training_memberships
    coverage = manifest.get("evaluation_coverage")
    scope = _oof_descriptive_scope(manifest, context, class_axis)
    if coverage is None or scope is None:
        return None
    training = outer_training_memberships(coverage, str(context))
    if not training or any(ids is None for ids in training.values()):
        return None
    return *scope, frozenset((frozenset(record["test_sample_ids"]), training[record["fold"]])
                                   for record in coverage["folds"])


def _oof_descriptive_scope(manifest, context, class_axis=()):
    """Match source and outcome definition without asserting matched evaluation folds."""
    source = manifest.get("input")
    if source is None:
        return None
    if not isinstance(source, dict):
        raise ValueError(f"Invalid OOF input provenance in '{context}'.")
    digest = source.get("sha256")
    if digest is None:
        return None
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"Invalid OOF input hash in '{context}'.")
    axis = (tuple(sorted(class_axis)) if manifest.get("task") != "regression"
            else (_regression_target_evidence_dtype(manifest),))
    return digest, axis


def _regression_target_evidence_dtype(manifest):
    dtype = (manifest.get("evaluation_coverage") or {}).get("target_evidence_dtype")
    if dtype is None:
        return "legacy_vae_float32" if _model_identity(manifest.get("model")) == "vaereg" else "float64"
    if dtype != "float64":
        raise ValueError("Unsupported regression OOF target evidence precision.")
    return dtype


def _oof_targets(table, task):
    label = next((name for name in ("Original Label", "Actual Value") if name in table), None)
    if "SampleID" not in table or label is None:
        return None
    targets = table.set_index(table["SampleID"].astype(str))[label].sort_index()
    if task == "classification":
        return targets.astype(str)
    targets = pd.to_numeric(targets, errors="raise")
    if not np.isfinite(targets.to_numpy(dtype=float)).all():
        raise ValueError("OOF cohort targets must be finite.")
    targets.attrs["target_evidence_dtype"] = table.attrs.get("target_evidence_dtype", "float64")
    return targets


def _verify_shared_oof_targets(cohort, reference, task, model):
    shared = reference.index.intersection(cohort.index)
    if task == "regression":
        left, right = cohort.loc[shared], reference.loc[shared]
        if "legacy_vae_float32" in {cohort.attrs.get("target_evidence_dtype"), reference.attrs.get("target_evidence_dtype")}:
            agrees = np.array_equal(left.to_numpy(dtype=np.float32), right.to_numpy(dtype=np.float32))
        else:
            agrees = np.array_equal(left.to_numpy(dtype=float), right.to_numpy(dtype=float))
    else:
        agrees = cohort.loc[shared].eq(reference.loc[shared]).all()
    if not agrees:
        raise ValueError(f"Conflicting OOF cohort targets: {model}.")


def _validate_benchmark_cohorts(prefix: str, source_dir: Path, task: str):
    """Return (scope, sample IDs) after verifying targets and evaluation design."""
    return _benchmark_cohort_scope(_benchmark_cohort_evidence(prefix, source_dir, task))


def _record_source_targets(cohort, metadata, task, model, targets_by_source, context):
    """Verify shared-source truth independently of CV-design availability."""
    source = metadata.get("input")
    if source is None:
        return
    if not isinstance(source, dict):
        raise ValueError(f"Invalid OOF input provenance in '{context}'.")
    if source.get("sha256") is None:
        return
    digest = source["sha256"]
    if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"Invalid OOF input hash in '{context}'.")
    for reference in targets_by_source.setdefault(digest, []):
        _verify_shared_oof_targets(cohort, reference, task, model)
    targets_by_source[digest].append(cohort)


def _benchmark_cohort_evidence(prefix, source_dir, task, *, descriptive=False):
    evidence = []
    targets_by_source = {}
    for directory in _model_directories(source_dir):
        table = _read_pooled_prediction_csv(directory, prefix, task=task)
        if table is None:
            continue
        cohort = _oof_targets(table, task)
        if cohort is None:
            evidence.append((directory, None, None))
            continue
        plan = None
        matching_manifest = False
        for path in directory.glob(f"{prefix}_*_manifest.json"):
            key = path.name.removeprefix(f"{prefix}_").removesuffix("_manifest.json")
            if _model_identity(key) != _model_identity(directory.name):
                continue
            if matching_manifest:
                raise ValueError(f"Ambiguous OOF evaluation provenance for {directory.name}.")
            matching_manifest = True
            metadata = json.loads(path.read_text(encoding="utf-8"))
            _record_source_targets(cohort, metadata, task, directory.name, targets_by_source, path)
            scope = _oof_descriptive_scope if descriptive else _oof_evaluation_design
            plan = scope(metadata, path, (c for c in table if c.startswith("Probability_")))
        evidence.append((directory, cohort, plan))
    return evidence


def _benchmark_cohort_scope(evidence):
    targets = [target for _, target, _ in evidence]
    plans = [design for _, _, design in evidence]
    if len(targets) < 2:
        return "individual", None
    if any(target is None for target in targets) or any(plan is None for plan in plans):
        return "legacy_unknown", None
    if len(set(plans)) != 1:
        return "incompatible", None
    identical = all(target.index.equals(targets[0].index) for target in targets)
    if identical:
        return "identical", None
    common = set.intersection(*(set(target.index) for target in targets))
    if not common:
        return "incompatible", None
    return "common", common


def _write_benchmark_comparison_groups(prefix, task, evidence):
    """Keep verified pooled subgroup rankings separate when there is no global cohort."""
    designs = {}
    for directory, targets, design in evidence:
        if design is not None:
            designs.setdefault(design, {})[directory] = set(targets.index)
    reader = _read_classification_model if task == "classification" else _read_regression_model
    fields = ["OOF AUC", "Weighted F1", "Accuracy", "Model"] if task == "classification" else ["RMSE", "R2", "Model"]
    directions = [False, False, False, True] if task == "classification" else [True, False, True]
    results = []
    for design, tables in sorted(designs.items(), key=lambda item: tuple(sorted(str(path) for path in item[1]))):
        memberships = {frozenset(directory for directory, samples in tables.items() if held_out <= samples)
                       for held_out, _ in design[2]}
        groups = sorted(tuple(sorted(group)) for group in memberships
                        if len(group) >= 2 and not any(group < other for other in memberships))
        for members in groups:
            common = set.intersection(*(tables[directory] for directory in members))
            rows = [reader(directory, prefix, sample_ids=common) for directory in members]
            if any(row is None or row.get("EvaluatedSamples") != len(common) for row in rows):
                raise ValueError("Incomplete verified Benchmark group metrics.")
            comparison = pd.DataFrame(rows).sort_values(fields, ascending=directions)
            if not comparison[fields[:-1]].notna().any().any():
                continue
            comparison.insert(0, "ComparisonGroup", len(results) + 1)
            comparison.insert(1, "WithinGroupRank", np.arange(1, len(comparison) + 1))
            comparison["InputSHA256"] = design[0]
            comparison["ComparisonScope"] = "Verified group common pooled OOF"
            results.append(comparison)
    if results:
        _write_table_outputs(prefix, f"{task}_group_oof_metrics.csv", pd.concat(results, ignore_index=True))
    return len(results)


def _write_descriptive_groups(prefix, task, evidence, comparison):
    """Do not let a separate source or legacy model veto a verified subgroup."""
    groups = {}
    for directory, _, scope in evidence:
        if scope is not None:
            groups.setdefault(scope, []).append(directory.name)
    fields, directions = (["OOF AUC", "Weighted F1", "Accuracy", "Model"], [False, False, False, True]) if task == "classification" else (
        ["RMSE", "R2", "Model"], [True, False, True])
    tables = []
    for (digest, _), members in sorted(groups.items()):
        table = comparison.loc[comparison["Model"].isin(members)].sort_values(fields, ascending=directions)
        if len(table) < 2 or not table[fields[:-1]].notna().any().any():
            continue
        table = table.assign(ComparisonGroup=len(tables) + 1, WithinGroupRank=np.arange(1, len(table) + 1),
                             InputSHA256=digest, ComparisonScope="Descriptive: own valid OOF per model")
        tables.append(table)
    if tables:
        _write_table_outputs(prefix, f"{task}_descriptive_group_metrics.csv", pd.concat(tables, ignore_index=True))


def _benchmark_model_csv(model_dir, prefix, suffix, model):
    stem = f"{prefix}_"
    paths = model_dir.glob(f"{stem}*_{suffix}")
    return _read_first_csv(path for path in paths if model is None or
                           _model_identity(path.name.removeprefix(stem).removesuffix(f"_{suffix}")) == _model_identity(model))


def _read_classification_model(model_dir: Path, prefix: str, *, sample_ids=None, model=None) -> dict[str, Any] | None:
    final_metrics = _benchmark_model_csv(model_dir, prefix, "final_validation_metrics.csv", model)
    predictions = _read_pooled_prediction_csv(model_dir, prefix, task="classification", model=model)
    fold_metrics = _benchmark_model_csv(model_dir, prefix, "outer_fold_metrics.csv", model)
    model = model or model_dir.name
    for table in (final_metrics, fold_metrics):
        if table is not None:
            _validate_evidence_identity(table, model, "classification", str(model_dir))
    row = {
        "Model": model,
        "Accuracy": np.nan,
        "Weighted F1": np.nan,
        "OOF AUC": np.nan,
        "OOF Micro AUC": np.nan,
        **_descriptive_fold_metrics(fold_metrics, {"AUC": ["Macro_AUC", "AUC"], "Weighted F1": ["weighted_F1"]},
                                     use=sample_ids is None),
        "Sensitivity": np.nan,
        "Specificity": np.nan,
    }
    if predictions is not None:
        fold_dtypes = _probability_fold_dtypes(model_dir, prefix, predictions)
        if sample_ids is not None:
            predictions = predictions.loc[predictions["SampleID"].astype(str).isin(sample_ids)]
            if fold_dtypes is not None:
                fold_dtypes = {fold: fold_dtypes[fold] for fold in predictions["Fold"].astype(str).unique()}
        row.update(EvaluatedSamples=len(predictions), EvaluatedFolds=predictions["Fold"].nunique() if "Fold" in predictions else np.nan)
        _fill_classification_from_predictions(row, predictions)
        row["OOF AUC"], row["OOF Micro AUC"] = _oof_auc_from_predictions(predictions, fold_dtypes=fold_dtypes)
    if predictions is None:
        # Compatibility for legacy artifacts that explicitly identify pooled OOF metrics.
        scope = str(final_metrics.iloc[0].get("MetricScope", "")) if final_metrics is not None and not final_metrics.empty else ""
        if scope.strip().casefold() == POOLED_OOF_SCOPE.casefold():
            for name, columns in {
                "OOF AUC": ["OOF_AUC", "Macro_AUC"], "OOF Micro AUC": ["Micro_AUC"],
                "Accuracy": ["Accuracy"], "Weighted F1": ["weighted_F1"],
                "Sensitivity": ["Sensitivity"], "Specificity": ["Specificity"],
            }.items():
                row[name] = _metric_value(final_metrics, columns)
    if not _has_any_metric(row, ["Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC",
                                 "MeanFold AUC", "MeanFold Weighted F1"]):
        return None
    return row


def _read_regression_model(model_dir: Path, prefix: str, *, sample_ids=None, model=None, with_reference=False,
                           reference_input=None) -> dict[str, Any] | None:
    staged = model is not None
    final_metrics = _benchmark_model_csv(model_dir, prefix, "final_validation_metrics.csv", model)
    fold_metrics = _benchmark_model_csv(model_dir, prefix, "outer_fold_metrics.csv", model)
    model = model or model_dir.name
    if final_metrics is not None:
        _validate_evidence_identity(final_metrics, model, "regression", str(model_dir))
    if fold_metrics is not None:
        _validate_evidence_identity(fold_metrics, model, "regression", str(model_dir))
    predictions = _read_regression_predictions(model_dir, prefix, model, sample_ids=sample_ids, staged=staged)
    row = {"Model": model, "RMSE": np.nan, "MAE": np.nan, "R2": np.nan,
           **_descriptive_fold_metrics(fold_metrics, {name: [name] for name in ("RMSE", "MAE", "R2")},
                                       use=sample_ids is None)}
    if predictions is not None:
        from core.sample_feasibility import regression_oof_scores

        y_true = predictions["Original Label"].to_numpy(dtype=float)
        y_pred = predictions["Predicted Label"].to_numpy(dtype=float)
        row.update({
            "EvaluatedSamples": len(predictions),
            "EvaluatedFolds": predictions.attrs.get("evaluated_folds", np.nan),
            **regression_oof_scores(y_true, y_pred),
        })
        if with_reference:
            row.update(_regression_reference_evidence(model_dir, prefix, model, predictions, reference_input))
    else:
        scope = str(final_metrics.iloc[0].get("MetricScope", "")) if final_metrics is not None and not final_metrics.empty else ""
        if scope.strip().casefold() == POOLED_OOF_SCOPE.casefold():
            row.update({
                "RMSE": _metric_value(final_metrics, ["RMSE"]),
                "MAE": _metric_value(final_metrics, ["MAE"]),
                "R2": _metric_value(final_metrics, ["R2", "R²"]),
            })
    if not _has_any_metric(row, ["RMSE", "MAE", "R2", "MeanFold RMSE", "MeanFold MAE", "MeanFold R2"]):
        return None
    return row


def _regression_reference_evidence(directory, prefix, model, predictions, input_path=None):
    from core.data_contracts import file_sha256, model_sample_ids, outer_training_memberships, read_identity_csv

    unavailable = {"ReferenceRMSE": np.nan, "ReferenceMAE": np.nan, "ReferenceEvidenceScope": "",
                   "ReferenceEvidenceSource": "", "ReferenceEvaluatedSamples": np.nan}
    manifests = [path for path in directory.glob(f"{prefix}_*_manifest.json")
                 if _model_identity(path.name.removeprefix(f"{prefix}_").removesuffix("_manifest.json")) == _model_identity(model)]
    if not manifests or not {"SampleID", "Fold"}.issubset(predictions):
        return unavailable
    if len(manifests) != 1:
        raise ValueError(f"Ambiguous regression reference membership for {model}.")
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    coverage = manifest.get("evaluation_coverage")
    if coverage is None:
        return unavailable
    plan = outer_training_memberships(coverage, str(manifests[0]))
    labels = _oof_targets(predictions, "regression")
    available = {fold: training for fold, training in plan.items() if fold in set(predictions["Fold"])}
    if set(available) != set(predictions["Fold"]) or any(membership is None for membership in available.values()):
        return unavailable
    known = labels
    scope = _oof_descriptive_scope(manifest, manifests[0])
    source = "validated_oof_target_observations"
    if input_path is not None and scope is not None:
        path = Path(input_path)
        if file_sha256(path) != scope[0]:
            raise ValueError(f"Wrong input dataset for regression reference evidence: {path}")
        data = read_identity_csv(path, ("SampleID",), usecols=lambda column: column in {"SampleID", "Label"},
                                 float_precision="round_trip")
        if "Label" not in data:
            raise ValueError(f"Missing model target for regression reference evidence: {path}")
        known = pd.Series(pd.to_numeric(data["Label"], errors="raise").to_numpy(dtype=float),
                          index=model_sample_ids(data).to_numpy())
        if not np.isfinite(known.to_numpy()).all() or not set(labels.index).issubset(known.index):
            raise ValueError(f"Invalid target observations for regression reference evidence: {path}")
        _verify_shared_oof_targets(labels, known, "regression", model)
        source = "verified_model_input"
    if any(not training.issubset(known.index) for training in available.values()):
        if source == "verified_model_input":
            raise ValueError(f"Declared training IDs missing from verified regression input for {model}.")
        return unavailable
    from core.sample_feasibility import _needs_exact_reduction, _finite_ratio
    from fractions import Fraction
    from statistics import mean, median

    mean_errors, median_errors = [], []
    used = set(labels.index).union(*available.values())
    observed = known.loc[sorted(used)].to_numpy(dtype=float)
    exact = (_needs_exact_reduction(observed)
             or np.ptp(observed) <= np.sqrt(np.finfo(float).eps) * np.max(np.abs(observed)))
    for fold, held_out in predictions.groupby("Fold", sort=True):
        training = known.loc[sorted(available[fold])].to_numpy(dtype=float)
        truth = held_out["Original Label"].to_numpy(dtype=float)
        if not exact:
            center, middle = mean(training.tolist()), np.median(training)
            deviations, distances = truth - center, np.abs(truth - middle)
            # Even with a wide cohort spread a fold's mean (or midpoint)
            # can round to a held-out label. Subtract before rounding then.
            if np.any(np.abs(deviations) <= abs(np.spacing(center))):
                precise = mean(map(Fraction, training.tolist()))
                deviations = [float(Fraction(value) - precise) for value in truth.tolist()]
            if len(training) % 2 == 0 and np.any(distances <= abs(np.spacing(middle))):
                k = len(training) // 2
                pair = np.partition(training, (k - 1, k))[k - 1:k + 1]
                precise = mean(map(Fraction, pair.tolist()))
                distances = [float(abs(Fraction(value) - precise)) for value in truth.tolist()]
            mean_errors.extend(deviations)
            median_errors.extend(distances)
        else:
            training = [Fraction(x) for x in training.tolist()]
            center, middle = mean(training), median(training)
            for value in truth.tolist():
                mean_errors.append(Fraction(value) - center)
                median_errors.append(abs(Fraction(value) - middle))
    count = len(predictions)
    if exact:
        rmse = _finite_ratio(sum(x * x for x in mean_errors) / count, root=True)
        mae = _finite_ratio(sum(median_errors) / count)
    else:
        rmse = float(np.hypot.reduce(mean_errors) / np.sqrt(count))
        mae = float(np.mean(median_errors))
    return {"ReferenceRMSE": rmse, "ReferenceMAE": mae, "ReferenceEvidenceScope": _REFERENCE_SCOPE,
            "ReferenceEvidenceSource": source, "ReferenceEvaluatedSamples": count}


def _read_first_csv(paths, *, classification_predictions: bool = False) -> pd.DataFrame | None:
    candidates = sorted(set(paths), key=lambda item: str(item))
    if len(candidates) > 1:
        from core.data_contracts import file_sha256
        if len({file_sha256(path) for path in candidates}) != 1:
            raise ValueError("Ambiguous benchmark evidence: " + ", ".join(map(str, candidates)))
    for path in candidates[:1]:
        try:
            from core.data_contracts import read_identity_csv

            keys = ("SampleID", "Original Label", "Predicted Label") if classification_predictions else (
                "SampleID", "InputSHA256", "Prefix", "RunPrefix")
            return read_identity_csv(path, keys, float_precision="round_trip")
        except Exception as exc:
            raise ValueError(f"Cannot read benchmark evidence '{path}': {exc}") from exc
    return None


def _model_identity(value: object) -> str:
    text = str(value).strip().lower()
    # These two writer stems differ by underscore placement, not model family.
    if text == "vaemlp_reg":
        return "mlpinvaereg"
    normalized = re.sub(r"[^a-z0-9]", "", text)
    return {
        "rf": "randomforest", "rfreg": "randomforestreg",
        "xgb": "xgboost", "xgbreg": "xgboostreg",
        "lgbm": "lightgbm", "lgbmreg": "lightgbmreg",
        "lr": "logisticregression", "nn": "neuralnetwork",
        "nnreg": "neuralnetworkreg", "gnb": "gaussiannb",
        "mlpvae": "vaemlp", "mlpinvae": "vaemlp", "mlpvaereg": "mlpinvaereg",
        "vaemlpreg": "vaereg",
    }.get(normalized, normalized)


def _validate_evidence_identity(table: pd.DataFrame, model: str, task: str | None, context: str) -> None:
    for column, expected, normalize in (
        ("Model", model, _model_identity),
        ("Task", task, lambda value: str(value).strip().lower()),
    ):
        if column not in table or expected is None:
            continue
        values = table[column]
        if values.isna().any() or not values.map(normalize).eq(normalize(expected)).all():
            raise ValueError(f"Incompatible {column} identity in benchmark evidence '{context}'.")


def _fold_ids(values: pd.Series, context: str, *, unique: bool = False) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if (
        not np.isfinite(numeric.to_numpy(dtype=float)).all()
        or (numeric < 1).any() or (numeric % 1 != 0).any()
        or (unique and numeric.duplicated().any())
    ):
        raise ValueError(f"Invalid or duplicate fold identifiers in '{context}'.")
    return numeric.astype(int)


def _validate_oof_evidence(
    table: pd.DataFrame, model_dir: Path, prefix: str, model_key: str, task: str | None, *, model: str | None = None,
) -> None:
    context = str(model_dir / f"{prefix}_{model_key}_predictions.csv")
    if _model_identity(model_key) != _model_identity(model or model_dir.name):
        raise ValueError(f"OOF model identity does not match benchmark model directory '{context}'.")
    if table.empty:
        raise ValueError(f"Empty OOF prediction evidence '{context}'.")
    _validate_evidence_identity(table, model_key, task, context)
    if "SampleID" in table:
        ids = table["SampleID"]
        if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.duplicated().any():
            raise ValueError(f"Missing or duplicate SampleID in '{context}'.")
    for column in ("Original Label", "Predicted Label", "Actual Value", "Predicted Value"):
        if column in table and table[column].isna().any():
            raise ValueError(f"Invalid missing {column} sample values in '{context}'.")
    prediction_folds = _fold_ids(table["Fold"], context) if "Fold" in table else None
    for path in sorted(model_dir.glob(f"{prefix}_*_outer_fold_metrics.csv")):
        key = path.name.removeprefix(f"{prefix}_").removesuffix("_outer_fold_metrics.csv")
        if _model_identity(key) != _model_identity(model_key):
            continue
        metrics = _read_first_csv([path])
        _validate_evidence_identity(metrics, model_key, task, str(path))
        metric_folds = _fold_ids(metrics["Fold"], str(path), unique=True) if "Fold" in metrics else None
        if prediction_folds is not None and metric_folds is not None and set(prediction_folds) != set(metric_folds):
            raise ValueError(f"Incomplete OOF fold coverage relative to '{path}'.")
        if "Number_of_Test_Samples" in metrics:
            counts = pd.to_numeric(metrics["Number_of_Test_Samples"], errors="coerce")
            if (
                not np.isfinite(counts.to_numpy(dtype=float)).all()
                or (counts < 0).any() or (counts % 1 != 0).any()
                or counts.sum() != len(table)
            ):
                raise ValueError(f"Inconsistent OOF sample counts relative to '{path}'.")
            if prediction_folds is not None and metric_folds is not None:
                observed = prediction_folds.value_counts()
                if any(observed.get(fold, 0) != count for fold, count in zip(metric_folds, counts)):
                    raise ValueError(f"Inconsistent per-fold OOF sample counts relative to '{path}'.")
    for path in sorted(model_dir.glob(f"{prefix}_*_manifest.json")):
        key = path.name.removeprefix(f"{prefix}_").removesuffix("_manifest.json")
        if _model_identity(key) != _model_identity(model_key):
            continue
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Invalid benchmark provenance manifest '{path}': {exc}") from exc
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid benchmark provenance manifest '{path}': expected an object.")
        for field, expected, normalize in (
            ("model", model_key, _model_identity),
            ("task", task, lambda value: str(value).strip().lower()),
        ):
            if field in manifest and expected is not None and normalize(manifest[field]) != normalize(expected):
                raise ValueError(f"Incompatible {field} identity in benchmark provenance '{path}'.")
        probability = manifest.get("probability_provenance")
        if task == "classification" and isinstance(probability, dict) and probability.get("encoding") == "float64_roundtrip":
            table.attrs["probability_encoding"] = "float64_roundtrip"
        coverage = manifest.get("evaluation_coverage")
        if coverage is not None:
            if task == "regression" and isinstance(coverage, dict):
                table.attrs["target_evidence_dtype"] = _regression_target_evidence_dtype(manifest)
            from core.data_contracts import verify_aggregate_oof_provenance
            from core.workflow_tasks import _validate_evaluation_coverage

            if "Fold" not in table or "SampleID" not in table:
                raise ValueError(f"Invalid OOF coverage metadata in '{path}'.")
            planned_samples, planned_folds = _manifest_fold_plan(coverage, path)
            try:
                verify_aggregate_oof_provenance(coverage, Path(context), staged=model is not None)
                _validate_evaluation_coverage(coverage, planned_samples, table, _fold_ids(table["Fold"], str(path)),
                                              planned_folds, model or model_dir.name, model_dir, prefix, task,
                                              staged=model is not None)
            except RuntimeError as exc:
                raise ValueError(f"Invalid OOF coverage for benchmark '{path}': {exc}") from exc


def _manifest_fold_plan(coverage, path):
    if not isinstance(coverage, dict) or not isinstance(coverage.get("folds"), list):
        raise ValueError(f"Invalid OOF coverage metadata in '{path}'.")
    records = coverage["folds"]
    if any(not isinstance(record, dict) or type(record.get("fold")) is not int
           or not isinstance(record.get("test_sample_ids"), list) for record in records):
        raise ValueError(f"Invalid OOF fold plan in '{path}'.")
    return (pd.Series([sample for record in records for sample in record["test_sample_ids"]], dtype=str),
            {record["fold"] for record in records})


def _benchmark_prediction_paths(model_dir, prefix, model=None):
    paths = sorted(model_dir.glob(f"{prefix}_*_predictions.csv"), key=lambda item: str(item))
    if model is not None:
        paths = [path for path in paths if _model_identity(
            re.sub(r"_(?:fold\d+|full_data)$", "", path.name.removeprefix(f"{prefix}_").removesuffix("_predictions.csv"))
        ) == _model_identity(model)]
    return paths


def _read_pooled_prediction_csv(model_dir: Path, prefix: str, *, task: str | None = None,
                                model: str | None = None) -> pd.DataFrame | None:
    """Read the aggregate OOF artifact, or reconstruct it from all fold artifacts."""
    paths = _benchmark_prediction_paths(model_dir, prefix, model)
    aggregate = [
        path for path in paths
        if re.search(r"_fold\d+_predictions\.csv$", path.name) is None
        and not path.name.endswith("_full_data_predictions.csv")
    ]
    if len(aggregate) > 1:
        raise RuntimeError(
            f"Ambiguous aggregate OOF prediction artifacts for {model_dir.name}: "
            + ", ".join(path.name for path in aggregate)
        )
    if aggregate:
        table = _read_first_csv(aggregate, classification_predictions=task == "classification")
        key = aggregate[0].name.removeprefix(f"{prefix}_").removesuffix("_predictions.csv")
        _validate_oof_evidence(table, model_dir, prefix, key, task, model=model)
        matching_folds = []
        for path in paths:
            match = re.search(r"_fold\d+_predictions\.csv$", path.name)
            if match and _model_identity(path.name[:match.start()].removeprefix(f"{prefix}_")) == _model_identity(key):
                matching_folds.append(path)
        if matching_folds:
            folds, _ = _read_fold_prediction_csvs(matching_folds, prefix, task=task)
            _validate_oof_evidence(folds, model_dir, prefix, key, task, model=model)
            _validate_aggregate_fold_agreement(table, folds, str(aggregate[0]))
        table.attrs["aggregate_path"] = aggregate[0]
        return table
    manifests = [path for path in model_dir.glob(f"{prefix}_*_manifest.json") if _model_identity(
        path.name.removeprefix(f"{prefix}_").removesuffix("_manifest.json")
    ) == _model_identity(model or model_dir.name)]
    if len(manifests) > 1:
        raise ValueError(f"Ambiguous OOF evaluation provenance for {model or model_dir.name}.")
    for path in manifests:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(f"Invalid benchmark provenance manifest '{path}'.")
        coverage = manifest.get("evaluation_coverage")
        if coverage is not None:
            from core.workflow_tasks import _validate_evaluation_coverage

            if (_model_identity(manifest.get("model")) != _model_identity(model or model_dir.name)
                    or (task is not None and manifest.get("task") != task)):
                raise ValueError(f"Incompatible unavailable OOF identity in '{path}'.")
            if (not isinstance(coverage, dict) or coverage.get("status") != "UNAVAILABLE_OOF"
                    or "aggregate_provenance" in coverage
                    or paths and any(not item.name.endswith("_full_data_predictions.csv") for item in paths)):
                raise ValueError(f"Missing or inconsistent aggregate OOF artifact for '{path}'.")
            summaries = [item for item in model_dir.glob(f"{prefix}_*_final_validation_metrics.csv")
                         if _model_identity(item.name.removeprefix(f"{prefix}_").removesuffix("_final_validation_metrics.csv"))
                         == _model_identity(model or model_dir.name)]
            if summaries:
                raise ValueError(f"Unavailable OOF conflicts with held-out summaries: {summaries}.")
            planned_samples, planned_folds = _manifest_fold_plan(coverage, path)
            try:
                _validate_evaluation_coverage(coverage, planned_samples, pd.DataFrame(columns=["SampleID"]),
                                              pd.Series(dtype=int), planned_folds, model or model_dir.name,
                                              model_dir, prefix, task, staged=model is not None)
            except RuntimeError as exc:
                raise ValueError(f"Invalid unavailable OOF coverage in '{path}': {exc}") from exc
            return None
    fold_paths = [path for path in paths if re.search(r"_fold\d+_predictions\.csv$", path.name)]
    table, key = _read_fold_prediction_csvs(fold_paths, prefix, task=task)
    if table is not None:
        _validate_oof_evidence(table, model_dir, prefix, key, task, model=model)
    return table


def _read_fold_prediction_csvs(paths: list[Path], prefix: str, *, task: str | None = None) -> tuple[pd.DataFrame | None, str | None]:
    fold_tables = []
    keys = set()
    seen_folds = set()
    for path in paths:
        match = re.search(r"_fold(\d+)_predictions\.csv$", path.name)
        fold = int(match.group(1))
        key = path.name[:match.start()].removeprefix(f"{prefix}_")
        keys.add(key)
        if fold in seen_folds:
            raise ValueError(f"Duplicate fold prediction evidence '{path}'.")
        seen_folds.add(fold)
        table = _read_first_csv([path], classification_predictions=task == "classification")
        if table.empty:
            raise ValueError(f"Empty fold prediction evidence '{path}'.")
        if "Fold" in table and not _fold_ids(table["Fold"], str(path)).eq(fold).all():
            raise ValueError(f"Fold identity does not match prediction filename '{path}'.")
        table["Fold"] = fold
        fold_tables.append(table)
    if not fold_tables:
        return None, None
    if len({_model_identity(key) for key in keys}) != 1:
        raise ValueError(f"Mixed model identity in fold predictions: {paths}.")
    return pd.concat(fold_tables, ignore_index=True), sorted(keys)[0]


def _validate_aggregate_fold_agreement(aggregate: pd.DataFrame, folds: pd.DataFrame, context: str) -> None:
    if len(aggregate) != len(folds):
        raise ValueError(f"Incomplete supplied fold coverage relative to aggregate '{context}'.")
    if "Fold" in aggregate and set(_fold_ids(aggregate["Fold"], context)) != set(folds["Fold"]):
        raise ValueError(f"Supplied fold identifiers differ from aggregate '{context}'.")
    if ("SampleID" in aggregate) != ("SampleID" in folds):
        raise ValueError(f"Aggregate/fold SampleID columns differ for '{context}'.")
    left, right = aggregate.copy(), folds.copy()
    if "SampleID" in left:
        if set(left["SampleID"]) != set(right["SampleID"]):
            raise ValueError(f"Aggregate/fold SampleID membership differs for '{context}'.")
        left = left.set_index("SampleID").sort_index()
        right = right.set_index("SampleID").sort_index()
    # A legacy aggregate may omit Fold; filenames still establish the fold rows.
    if "Fold" not in left:
        right = right.drop(columns="Fold")
    if set(left.columns) != set(right.columns):
        raise ValueError(f"Aggregate/fold columns differ for '{context}'.")
    columns = sorted(left.columns)
    if "SampleID" not in aggregate:
        order = (["Fold"] if "Fold" in columns else []) + [column for column in columns if column != "Fold"]
        left = left.sort_values(order, kind="stable").reset_index(drop=True)
        right = right.sort_values(order, kind="stable").reset_index(drop=True)
    for column in columns:
        a, b = left[column], right[column]
        if column.startswith("Probability_") and aggregate.attrs.get("probability_encoding") == "float64_roundtrip":
            equal = np.array_equal(a.to_numpy(dtype=float), b.to_numpy(dtype=float))
        elif pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            # Allow float32/float64 CSV round trips without masking material changes.
            equal = np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), rtol=1e-6, atol=1e-8, equal_nan=True)
        elif column == "Model":
            equal = a.map(_model_identity).equals(b.map(_model_identity))
        else:
            equal = a.astype(str).equals(b.astype(str))
        if not equal:
            raise ValueError(f"Aggregate/fold agreement failed for column '{column}' in '{context}'.")


def _metric_value(df: pd.DataFrame | None, names: list[str]) -> float:
    if df is None or df.empty:
        return np.nan
    for name in names:
        if name in df.columns:
            value = _validated_metric_values(df[name], name)
            if not value.empty:
                return float(value.iloc[0])
    if {"Metric", "Score"}.issubset(df.columns):
        lookup = {str(metric).strip().lower(): score for metric, score in zip(df["Metric"], df["Score"])}
        for name in names:
            value = _validated_metric_values(pd.Series([lookup.get(name.lower())]), name)
            if not value.empty:
                return float(value.iloc[0])
    return np.nan


def _metric_mean(df: pd.DataFrame | None, names: list[str]) -> float:
    values = _metric_series(df, names)
    return float(values.mean()) if not values.empty else np.nan


def _descriptive_fold_metrics(table, metrics, *, use):
    from core.sample_feasibility import summarize_fold_metric

    result = {}
    for name, aliases in metrics.items():
        if use:
            mean, sd, count = summarize_fold_metric(_metric_series(table, aliases))
        else:
            mean, sd, count = np.nan, np.nan, np.nan
        result.update({f"MeanFold {name}": mean, f"SDFold {name}": sd, f"ValidFold {name}": count})
    return result


def _metric_series(df: pd.DataFrame | None, names: list[str]) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for name in names:
        if name in df.columns:
            return _validated_metric_values(df[name], name)
    return pd.Series(dtype=float)


def _validated_metric_values(values: pd.Series, name: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="raise").dropna()
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid non-finite benchmark metric '{name}'.")
    return numeric


def _fill_classification_from_predictions(row: dict[str, Any], predictions: pd.DataFrame) -> None:
    if not {"Original Label", "Predicted Label"}.issubset(predictions.columns):
        return
    y_true = predictions["Original Label"].astype(str)
    y_pred = predictions["Predicted Label"].astype(str)
    if y_true.empty:
        return
    sensitivity, specificity = _classification_sensitivity_specificity(predictions)
    row["Accuracy"] = _coalesce(row["Accuracy"], float((y_true == y_pred).mean()))
    from sklearn.metrics import f1_score

    row["Weighted F1"] = _coalesce(row["Weighted F1"], float(f1_score(y_true, y_pred, average="weighted", zero_division=0)))
    row["Sensitivity"] = _coalesce(row.get("Sensitivity", np.nan), sensitivity)
    row["Specificity"] = _coalesce(row.get("Specificity", np.nan), specificity)


def _probability_fold_dtypes(model_dir: Path, prefix: str, predictions: pd.DataFrame) -> dict[str, str] | None:
    from core.data_contracts import file_sha256

    prediction_path = predictions.attrs.get("aggregate_path")
    if prediction_path is None:
        return None
    model_key = prediction_path.name.removeprefix(f"{prefix}_").removesuffix("_predictions.csv")
    manifest_path = model_dir / f"{prefix}_{model_key}_manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid probability provenance manifest '{manifest_path}': {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid probability provenance manifest '{manifest_path}': expected an object.")
    provenance = manifest.get("probability_provenance")
    if provenance is None:
        return None
    columns = [column for column in predictions if str(column).startswith("Probability_")]
    if (
        manifest.get("task") != "classification"
        or manifest.get("model") != model_key
        or not isinstance(provenance, dict)
        or provenance.get("prediction_file") != prediction_path.name
        or provenance.get("sha256") != file_sha256(prediction_path)
        or provenance.get("class_columns") != columns
        or not isinstance(provenance.get("fold_dtypes"), dict)
        or "Fold" not in predictions
        or set(provenance["fold_dtypes"]) != set(predictions["Fold"].astype(str))
        or provenance.get("encoding") not in (None, "float64_roundtrip")
    ):
        raise ValueError(f"Incompatible probability provenance for '{prediction_path}'.")
    predictions.attrs["probability_encoding"] = provenance.get("encoding")
    return provenance["fold_dtypes"]


def _oof_auc_from_predictions(
    predictions: pd.DataFrame, *, fold_dtypes: dict[str, str] | None = None,
) -> tuple[float, float]:
    from core.classification_metrics import aligned_ovr_auc, validate_oof_probabilities
    probability_columns = [column for column in predictions.columns if str(column).startswith("Probability_")]
    if not probability_columns or "Original Label" not in predictions.columns:
        return np.nan, np.nan
    labels = _probability_class_axis(predictions)
    y_text = predictions["Original Label"].astype(str)
    probabilities = predictions[probability_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    checked = validate_oof_probabilities(probabilities, len(labels), "Pooled OOF benchmark",
                                         folds=predictions.get("Fold"), fold_dtypes=fold_dtypes,
                                         encoding=predictions.attrs.get("probability_encoding"))
    if "Predicted Label" in predictions and not predictions["Predicted Label"].astype(str).isin(labels).all():
        raise ValueError("Pooled OOF benchmark contains predicted labels without probability columns.")
    return aligned_ovr_auc(y_text, labels, checked)


def _classification_sensitivity_specificity(predictions: pd.DataFrame) -> tuple[float, float]:
    """Derive display metrics from completed held-out predictions without refitting."""
    if not {"Original Label", "Predicted Label"}.issubset(predictions.columns):
        return np.nan, np.nan
    y_true = predictions["Original Label"].astype(str)
    y_pred = predictions["Predicted Label"].astype(str)
    labels = _probability_class_axis(predictions) or sorted(set(y_true) | set(y_pred))
    if len(labels) < 2:
        return np.nan, np.nan

    return classification_sensitivity_specificity(y_true, y_pred, labels)


def _probability_class_axis(predictions: pd.DataFrame) -> list[str]:
    labels = [str(column).removeprefix("Probability_") for column in predictions
              if str(column).startswith("Probability_")]
    if labels and (len(labels) < 2 or len(set(labels)) != len(labels) or "" in labels):
        raise ValueError("OOF probabilities require at least two distinct nonempty class identities.")
    return labels


def _write_classification_publication_metrics(
    model_dir: Path,
    prefix: str,
    metrics: dict[str, Any],
) -> None:
    """Write one report-facing six-metric artifact from existing evaluation outputs."""
    labels = ["Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "Sensitivity", "Specificity"]
    values = [_finite_float(metrics.get(label, np.nan)) for label in labels]
    if not any(np.isfinite(value) for value in values):
        return
    stem = f"{prefix}_{model_dir.name.lower()}_publication_metrics"
    table = pd.DataFrame(
        [
            {
                "Model": metrics.get("Model", model_dir.name),
                "Accuracy": values[0],
                "weighted_F1": values[1],
                "OOF_AUC": values[2],
                "Macro_AUC": values[2],
                "Micro_AUC": values[3],
                "MetricScope": "Pooled outer-fold out-of-fold predictions",
                "Sensitivity": values[4],
                "Specificity": values[5],
            }
        ]
    )
    columns = ["Accuracy", "weighted_F1", "OOF_AUC", "Micro_AUC", "Sensitivity", "Specificity"]
    title = f"{str(metrics.get('Model', model_dir.name)).replace('_', ' ').title()} Pooled Held-out Evaluation"
    write_metric_figure_bundle(table, model_dir / f"{stem}.csv", model_dir / f"{stem}.png",
                               lambda data, path: plot_metric_bars(labels, data.iloc[0][columns], title,
                                                                  path, ylim=(0.0, 1.12)))


def _read_model_roc(model_dir: Path, prefix: str, model: str) -> list[dict[str, Any]]:
    paths = sorted(model_dir.glob(f"{prefix}_*_roc_data.npy"))
    if not paths:
        for declaration in model_dir.glob(f"{prefix}_*_roc_curve.figure-formats.json"):
            key = declaration.name.removeprefix(f"{prefix}_").removesuffix("_roc_curve.figure-formats.json")
            if _model_identity(key) == _model_identity(model) and "roc_source" in json.loads(declaration.read_text(encoding="utf-8")):
                raise ValueError(f"Missing coordinates for declared ROC figure: {declaration}")
        return []
    if len(paths) != 1:
        raise ValueError(f"Ambiguous ROC evidence for {model}: {paths}.")
    path = paths[0]
    key = path.name.removeprefix(f"{prefix}_").removesuffix("_roc_data.npy")
    if _model_identity(key) != _model_identity(model):
        raise ValueError(f"Wrong model identity in ROC artifact '{path}'.")
    return _read_roc_artifact(path, model, verify_binding=True)


def _read_roc_artifact(path: Path, model: str, *, legacy=False, verify_binding=False) -> list[dict[str, Any]]:
    from core.classification_metrics import ROC_CURVE_CONTRACT, macro_roc_coordinates, read_roc_payload
    from sklearn.metrics import auc

    data = read_roc_payload(path)
    fpr, tpr, aucs = data["fpr"], data["tpr"], data["roc_auc"]
    if legacy and not any(isinstance(field, dict) for field in (fpr, tpr, aucs)):
        fpr, tpr, aucs = {0: fpr}, {0: tpr}, {0: aucs}
    if not all(isinstance(field, dict) for field in (fpr, tpr, aucs)):
        raise ValueError(f"Invalid ROC evidence schema in '{path}'.")
    class_count = data.get("class_count")
    identity = data.get("identity")
    if identity is not None:
        from core.classification_metrics import validate_roc_identity

        validate_roc_identity(identity, path.name, class_count=class_count)
        if _model_identity(identity["model"]) != _model_identity(model):
            raise ValueError(f"Wrong ROC model identity in '{path}'.")
    if verify_binding:
        from core.classification_metrics import verify_roc_figure_binding

        figure = path.with_name(path.name.removesuffix("_roc_data.npy") + "_roc_curve.png")
        verify_roc_figure_binding(figure, expected_identity=identity)
    contract = data.get("curve_contract")
    if contract is not None and (contract != ROC_CURVE_CONTRACT or class_count is None):
        raise ValueError(f"Unsupported ROC curve provenance in '{path}'.")
    if class_count is not None and (type(class_count) is not int or class_count < 2):
        raise ValueError(f"Invalid ROC class axis in '{path}'.")
    if class_count is not None and (
        (class_count == 2 and set(fpr) != {1})
        or any(key not in ("macro", "micro") and (type(key) is not int or not 0 <= key < class_count) for key in fpr)
    ):
        raise ValueError(f"Invalid ROC class curve identities in '{path}'.")
    # Old classical writers duplicated the binary AUC or stored an undefined
    # multiclass macro scalar without curve coordinates. Neither is a curve.
    if class_count is None and set(fpr) == set(tpr):
        if set(fpr) == {1} and set(aucs) == {1, "macro", "micro"}:
            if _finite_float(aucs[1]) == _finite_float(aucs["macro"]) == _finite_float(aucs["micro"]):
                aucs = {1: aucs[1]}
        elif "micro" in fpr and "macro" not in fpr and set(aucs) == set(fpr) | {"macro"}:
            if isinstance(aucs["macro"], (float, np.floating)) and np.isnan(aucs["macro"]):
                aucs = {key: value for key, value in aucs.items() if key != "macro"}
    if set(fpr) != set(tpr) or set(fpr) != set(aucs):
        raise ValueError(f"Inconsistent ROC curve identities in '{path}'.")
    if not fpr:
        return []
    checked = {}
    for key in fpr:
        x, y = np.asarray(fpr[key], dtype=float), np.asarray(tpr[key], dtype=float)
        value = _finite_float(aucs[key])
        if (x.ndim != 1 or x.shape != y.shape or len(x) < 2 or not 0 <= value <= 1
                or any(not np.isfinite(v).all() or ((v < 0) | (v > 1)).any() or (np.diff(v) < 0).any()
                       for v in (x, y))):
            raise ValueError(f"Invalid ROC curve {key!r} in '{path}'.")
        checked[key] = x, y, value
    class_keys = sorted(key for key in checked if type(key) is int)
    if contract and class_count > 2:
        if "micro" not in checked:
            raise ValueError(f"Multiclass ROC lacks its micro curve in '{path}'.")
        if ("macro" in checked) != (class_keys == list(range(class_count))):
            raise ValueError(f"Macro ROC does not match the available class evidence in '{path}'.")
    for key, (x, y, value) in checked.items():
        if contract and any(axis[0] != 0 or axis[-1] != 1 for axis in (x, y)):
            raise ValueError(f"Invalid ROC endpoints for {key!r} in '{path}'.")
        if np.isclose(auc(x, y), value, rtol=0, atol=1e-12):
            continue
        if contract is None and key == "macro" and len(class_keys) >= 3 and (
            class_keys == list(range(class_count or len(class_keys)))
            and all(np.isclose(auc(*checked[i][:2]), checked[i][2], rtol=0, atol=1e-12) for i in class_keys)
        ):
            corrected = macro_roc_coordinates([checked[i][0] for i in class_keys], [checked[i][1] for i in class_keys])
            if np.isclose(auc(*corrected), value, rtol=0, atol=1e-12):
                checked[key] = (*corrected, value)
                continue
        raise ValueError(f"ROC curve area disagrees with stored AUC for {key!r} in '{path}'.")
    if contract and "macro" in checked and not np.isclose(
        checked["macro"][2], np.mean([checked[i][2] for i in class_keys]), rtol=0, atol=1e-12,
    ):
        raise ValueError(f"Macro ROC disagrees with the mean class AUC in '{path}'.")
    return _benchmark_roc_curves(model, checked, class_count, legacy=legacy)


def _benchmark_roc_curves(model, checked, class_count, *, legacy=False):
    """Select Benchmark series and labels from scientifically validated coordinates."""
    averaged = [key for key in ("macro", "micro") if key in checked]
    if not legacy and not averaged and (len(checked) != 1 or (class_count is not None and class_count != 2)):
        # Multiple class-specific curves do not establish a pooled ROC curve.
        return []
    curves = []
    for key in averaged or list(checked):
        x, y, value = checked[key]
        scope = key if averaged else "class" if legacy and (len(checked) > 1 or (class_count or 0) > 2) else "binary"
        label = f"{model} {key.title()}" if averaged else f"{model} Class {key}" if scope == "class" else model
        curves.append({"fpr": x, "tpr": y, "auc": value, "label": label, "model": model, "roc_type": scope})
    return curves


def _read_regression_predictions(model_dir: Path, prefix: str, model: str, *, sample_ids=None, staged=False) -> pd.DataFrame | None:
    predictions = _read_pooled_prediction_csv(model_dir, prefix, task="regression", model=model if staged else None)
    if predictions is None:
        return None
    true_col = "Original Label" if "Original Label" in predictions.columns else "Actual Value" if "Actual Value" in predictions.columns else None
    pred_col = "Predicted Label" if "Predicted Label" in predictions.columns else "Predicted Value" if "Predicted Value" in predictions.columns else None
    if true_col is None or pred_col is None:
        raise ValueError(f"Invalid regression prediction columns in '{model_dir}'.")
    if sample_ids is not None:
        predictions = predictions.loc[predictions["SampleID"].astype(str).isin(sample_ids)]
    out = predictions[[true_col, pred_col]].copy()
    out.columns = ["Original Label", "Predicted Label"]
    out["Model"] = model
    for column in ("SampleID", "Fold"):
        if column in predictions:
            out[column] = predictions[column]
    out.attrs.update(predictions.attrs)
    out.attrs["evaluated_folds"] = predictions["Fold"].nunique() if "Fold" in predictions else np.nan
    out["Original Label"] = pd.to_numeric(out["Original Label"], errors="coerce")
    out["Predicted Label"] = pd.to_numeric(out["Predicted Label"], errors="coerce")
    if not np.isfinite(out[["Original Label", "Predicted Label"]].to_numpy(dtype=float)).all():
        raise ValueError(f"Regression predictions in '{model_dir}' must contain finite numeric values for every sample.")
    return out if not out.empty else None


def _plot_all_model_roc(curves: list[dict[str, Any]], title: str, output: str) -> None:
    if not curves:
        return
    configure_publication_plots()
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    dense_legend = len(curves) > 10
    fig, ax = plt.subplots(figsize=(11.2, max(6.5, .25 * len(curves) + 1.2)) if dense_legend else (6.6, 5.4))
    models = list(dict.fromkeys(str(curve.get("model", curve["label"])) for curve in curves))
    palette = (
        list(PUBLICATION_COLORS)
        if len(models) <= len(PUBLICATION_COLORS)
        else [mpl.colormaps["tab20"].resampled(len(models))(index) for index in range(len(models))]
    )
    model_colors = {model: palette[index] for index, model in enumerate(models)}
    for curve in curves:
        label = str(curve["label"])
        auc_value = curve.get("auc")
        if np.isfinite(_finite_float(auc_value)):
            label = f"{label} (AUC = {_finite_float(auc_value):.2f})"
        model = str(curve.get("model", curve["label"]))
        roc_type = str(curve.get("roc_type", "binary")).lower()
        linestyle = "--" if roc_type == "macro" else ":" if roc_type == "micro" else "-"
        linewidth = 2.2 if roc_type in {"macro", "micro"} else 1.8
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            label=label,
            color=model_colors[model],
            linestyle=linestyle,
            linewidth=linewidth,
        )
    ax.plot([0, 1], [0, 1], color="#6B7280", linestyle="--", linewidth=1.0)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    if dense_legend:
        ax.legend(frameon=False, fontsize=9.2, loc="center left", bbox_to_anchor=(1.04, 0.5),
                  labelspacing=.53, handlelength=2.8, handletextpad=.8)
    else:
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    style_publication_axis(ax, grid_axis=None)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_ranking(df: pd.DataFrame, metric: str, title: str, output: str, *, higher_is_better: bool, ylim: tuple[float, float] | None = None) -> None:
    values = pd.to_numeric(df[metric], errors="coerce")
    plot_df = df.assign(_metric=values).dropna(subset=["_metric"]).sort_values("_metric", ascending=not higher_is_better)
    if plot_df.empty:
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    fig_width = max(6.4, 0.55 * len(plot_df) + 3.0)
    fig, ax = plt.subplots(figsize=(fig_width, 4.6))
    scale = _display_scale(plot_df["_metric"])
    bars = ax.bar(plot_df["Model"], plot_df["_metric"] / scale, color=[PUBLICATION_COLORS[i % len(PUBLICATION_COLORS)] for i in range(len(plot_df))], width=0.68)
    ax.set_ylabel(metric if scale == 1 else f"{metric} (units of {scale:.0e})")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=30)
    style_publication_axis(ax)
    if ylim is not None:
        ax.set_ylim(*ylim)
    add_bar_value_labels(ax, bars, plot_df["_metric"] / scale, adjust_limits=ylim is None)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _plot_overall_performance_summary(
    df: pd.DataFrame,
    metrics: list[str],
    title: str,
    output: str,
    *,
    higher_is_better: dict[str, bool],
) -> None:
    configure_publication_plots()
    import matplotlib.pyplot as plt

    panel_count = len(metrics)
    if panel_count == 6:
        nrows, ncols = 2, 3
    elif panel_count == 4:
        nrows, ncols = 2, 2
    else:
        nrows, ncols = 1, panel_count
    fig, axes = plt.subplots(nrows, ncols, figsize=(12.0, 7.6 if nrows == 2 else 4.4))
    axes_array = np.asarray(axes).reshape(-1)
    for index, metric in enumerate(metrics):
        ax = axes_array[index]
        values = pd.to_numeric(df.get(metric), errors="coerce")
        plot_df = df.assign(_metric=values).dropna(subset=["_metric"])
        plot_df = plot_df.sort_values("_metric", ascending=not higher_is_better.get(metric, True))
        if plot_df.empty:
            ax.axis("off")
            continue
        scale = _display_scale(plot_df["_metric"])
        bars = ax.bar(
            plot_df["Model"],
            plot_df["_metric"] / scale,
            color=PUBLICATION_COLORS[index % len(PUBLICATION_COLORS)],
            width=0.68,
        )
        ax.set_title(metric)
        ax.set_ylabel(metric if scale == 1 else f"{metric} (units of {scale:.0e})")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        if metric in {"Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC", "Sensitivity", "Specificity"}:
            ax.set_ylim(0.0, 1.12)
            add_bar_value_labels(ax, bars, plot_df["_metric"], adjust_limits=False)
        else:
            add_bar_value_labels(ax, bars, plot_df["_metric"] / scale)
        style_publication_axis(ax)
    for ax in axes_array[panel_count:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output)
    plt.close(fig)


def _plot_prediction_comparison(predictions: list[pd.DataFrame], title: str, output: str) -> None:
    if not predictions:
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 5.3))
    scale = _display_scale(*(df[col] for df in predictions for col in ("Original Label", "Predicted Label")))
    all_values = []
    for index, df in enumerate(predictions):
        all_values.extend(df["Original Label"].tolist())
        all_values.extend(df["Predicted Label"].tolist())
        ax.scatter(
            df["Original Label"] / scale,
            df["Predicted Label"] / scale,
            label=str(df["Model"].iloc[0]),
            s=28,
            alpha=0.72,
            color=PUBLICATION_COLORS[index % len(PUBLICATION_COLORS)],
        )
    finite = np.asarray([value for value in all_values if np.isfinite(value)], dtype=float) / scale
    if finite.size:
        lo, hi = float(np.min(finite)), float(np.max(finite))
        padding = (hi - lo) * 0.05 if hi > lo else 1.0
        ax.plot([lo - padding, hi + padding], [lo - padding, hi + padding], color="#4B5563", linestyle="--", linewidth=1.1)
        ax.set_xlim(lo - padding, hi + padding)
        ax.set_ylim(lo - padding, hi + padding)
    unit = "" if scale == 1 else f" (units of {scale:.0e})"
    ax.set_xlabel("Observed" + unit)
    ax.set_ylabel("Predicted" + unit)
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, loc="best")
    style_publication_axis(ax)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def _write_table_outputs(prefix: str, filename: str, df: pd.DataFrame) -> None:
    prefixed = f"{prefix}_{filename}"
    df.to_csv(prefixed, index=False)
    write_artifact_alias(prefixed, filename)


def _write_json_outputs(prefix: str, filename: str, payload: dict[str, Any]) -> None:
    prefixed = f"{prefix}_{filename}"
    Path(prefixed).write_text(json.dumps(_json_clean({**payload, "RunPrefix": Path(prefix).name}), indent=2), encoding="utf-8")
    write_artifact_alias(prefixed, filename)


def _alias_benchmark_outputs(prefix: str, suffixes: list[str]) -> None:
    for suffix in suffixes:
        source = Path(f"{prefix}_{suffix}")
        write_artifact_alias(source, suffix)


def _classification_reason(best: dict[str, Any]) -> str:
    if not np.isfinite(_finite_float(best.get("OOF AUC"))):
        return f"{best['Model']} ranked first using the available held-out classification metrics."
    return (
        f"{best['Model']} had the strongest benchmark rank using pooled OOF AUC, Weighted F1, "
        f"and Accuracy from completed prediction outputs."
    )


def _regression_reason(best: dict[str, Any]) -> str:
    if not np.isfinite(_finite_float(best.get("RMSE"))):
        return f"{best['Model']} ranked first using available held-out R2; RMSE was unavailable."
    return f"{best['Model']} had the lowest RMSE among completed prediction outputs, with R2 used for tie-breaking."


def _has_any_metric(row: dict[str, Any], names: list[str]) -> bool:
    return any(np.isfinite(_finite_float(row.get(name, np.nan))) for name in names)


def _coalesce(*values) -> float:
    for value in values:
        number = _finite_float(value)
        if np.isfinite(number):
            return number
    return np.nan


def _finite_float(value) -> float:
    try:
        number = float(value)
        return number if math.isfinite(number) else np.nan
    except Exception:
        return np.nan


def _json_metrics(row: dict[str, Any], names: list[str]) -> dict[str, float | None]:
    return {name: _json_clean(_finite_float(row.get(name, np.nan))) for name in names}


def _json_clean(value):
    if isinstance(value, dict):
        return {key: _json_clean(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_json_clean(val) for val in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return _json_clean(value.item())
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BiomarkerML overall model benchmark outputs.")
    add_common_cli_arguments(parser, require_input=True, input_help="Localized classification or regression model-output directory with model subdirectories.")
    parser.add_argument("--dataset", help="Original model-input CSV, verified by hash, for regression fold-local reference errors.")
    parser.add_argument("--task", required=True, choices=["classification", "regression"])
    args = parser.parse_args()
    args.isolate_inputs = True
    run_overall_benchmark_task(args)


def _coverage_and_fold_columns(table):
    return (name for name in table if name.startswith(("Evaluated", "MeanFold", "SDFold", "Valid")))


def _descriptive_benchmark_status(evidence, rows):
    if len(rows) < 2:
        return "individual"
    scopes = {scope for _, _, scope in evidence}
    if None in scopes or len(evidence) != len(rows):
        return "legacy_unknown"
    return "descriptive" if len(scopes) == 1 else "incompatible"


def _benchmark_comparison_evidence(prefix, source_dir, task):
    return (_benchmark_cohort_evidence(prefix, source_dir, task),
            _benchmark_cohort_evidence(prefix, source_dir, task, descriptive=True))


if __name__ == "__main__":
    main()
