import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd

from engines.regression.protein_regression import train_regression_model
from core.data_contracts import evaluation_coverage
from core.sample_feasibility import MODEL_FIT_STATES, summarize_fold_metric
from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    PLOT_FORMATS,
    _display_scale,
    commit_figure_files,
    configure_publication_plots,
    set_global_seed,
    task_run_context,
    resolve_model_feature_selection,
    write_metric_figure_bundle,
)

MODEL_ALIASES = {
    "NN_reg": "Neural_Network_reg",
    "Neural_Network_reg": "Neural_Network_reg",
    "RF_reg": "Random_Forest_reg",
    "Random_Forest_reg": "Random_Forest_reg",
    "SVM_reg": "SVM_reg",
    "XGB_reg": "XGBoost_reg",
    "XGBoost_reg": "XGBoost_reg",
    "PLS_reg": "PLS_reg",
    "KNN_reg": "KNN_reg",
    "LGBM_reg": "LightGBM_reg",
    "LightGBM_reg": "LightGBM_reg",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Run BiomarkerML regression models.")
    parser.add_argument("--input", "-i", "--csv", dest="csv", required=True)
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("-m", "--models", nargs="+", required=True, choices=sorted(MODEL_ALIASES))
    parser.add_argument("-f", "--feature_selection", default="no", help="yes/no automatic protein feature selection")
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    return parser.parse_args()


def combine_summary(prefix: str, models: list[str]) -> None:
    if not models or len(set(models)) != len(models):
        raise ValueError("Regression summary requires distinct model identities.")
    rows = []
    for model in models:
        path = Path(f"{prefix}_{model}_outer_fold_metrics.csv")
        manifest_path = Path(f"{prefix}_{model}_manifest.json")
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
        if metadata.get("model") != model or metadata.get("task") != "regression":
            raise ValueError(f"Wrong regression model/task in '{manifest_path}'.")
        coverage = metadata["evaluation_coverage"]
        folds = coverage["folds"]
        if (coverage["status"] != evaluation_coverage(folds)["status"]
                or len({record["fold"] for record in folds}) != len(folds)
                or any(record["status"] not in MODEL_FIT_STATES for record in folds)):
            raise ValueError(f"Invalid regression fold coverage in '{manifest_path}'.")
        if coverage["status"] == "UNAVAILABLE_OOF":
            if path.exists():
                raise ValueError(f"Unexpected stale fold metrics for unavailable model {model}: '{path}'.")
            continue
        df = pd.read_csv(path, float_precision="round_trip")
        expected = {record["fold"] for record in coverage["folds"] if record["status"] == "available"}
        metrics = ("MSE", "MAE", "RMSE", "R2")
        if (not {"Model", "Fold", *metrics}.issubset(df) or not df["Model"].eq(model).all()
                or set(df["Fold"]) != expected or df["Fold"].duplicated().any()):
            raise ValueError(f"Invalid outer-fold summary evidence for {model}: '{path}'.")
        row = {"Model": model, "MetricScope": "Individual outer-fold means", "EvaluatedFolds": len(df)}
        for metric in metrics:
            mean, _, count = summarize_fold_metric(pd.to_numeric(df[metric], errors="raise"))
            row.update({metric: mean, f"Valid{metric}Folds": count})
        rows.append(row)
    csv = Path(f"{prefix}_models_summary.csv")
    png = Path(f"{prefix}_models_summary_bar_chart.png")
    summary = pd.DataFrame(rows)
    if summary.empty or not summary[["RMSE", "MAE"]].notna().any().any():
        stale = tuple(png.with_suffix(f".{ext}") for ext in (*PLOT_FORMATS, "figure-formats.json"))
        if summary.empty:
            commit_figure_files({}, remove=(csv, *stale))
        else:
            with tempfile.TemporaryDirectory(dir=csv.parent) as stage:
                staged = Path(stage) / csv.name
                summary.to_csv(staged, index=False)
                commit_figure_files({csv: staged}, remove=stale)
        return
    write_metric_figure_bundle(summary, csv, png, _plot_summary)


def _plot_summary(summary, output):
    configure_publication_plots()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8))
    try:
        scale = _display_scale(summary["RMSE"], summary["MAE"])
        for metric, offset, color in (("RMSE", -.125, "#4C78A8"), ("MAE", .125, "#F58518")):
            values = summary[metric].dropna()
            ax.bar(values.index + offset, values / scale, width=.25, color=color, label=metric)
            for index in summary.index[summary[metric].isna()]:
                ax.text(index + offset, 0, "NA", ha="center", va="bottom")
        ax.set_xticks(summary.index, summary["Model"], rotation=30)
        ax.set_ylabel("Error" if scale == 1 else f"Error (units of {scale:.0e})")
        ax.set_title("Individual Regression Outer-Fold Means")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(output)
    finally:
        plt.close(fig)


def main():
    configure_publication_plots()
    args = parse_args()
    set_global_seed(args.seed)
    prefix = args.prefix or Path(args.csv).stem
    resolved_models = [MODEL_ALIASES[m] for m in args.models]
    with task_run_context(args.outdir, "regression"):
        for model in resolved_models:
            feature_selection = resolve_model_feature_selection(args.feature_selection, model, "regression")
            train_regression_model(args.csv, prefix, model, feature_selection)
        combine_summary(prefix, resolved_models)


if __name__ == "__main__":
    main()
