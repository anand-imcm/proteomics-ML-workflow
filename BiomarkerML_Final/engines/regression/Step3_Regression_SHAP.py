from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline

HERE = Path(__file__).resolve().parent
SCRIPT_ROOT = HERE.parents[0]
for path in (HERE, SCRIPT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    assert_protein_level_features,
    build_output_prefix,
    configure_publication_plots,
    estimator_importance_with_source,
    format_effect_value,
    finalize_shap_table,
    meaningful_display_mask,
    prediction_input_with_feature_names,
    reload_neural_bundle,
    validate_reload_input,
    validate_explanation_feature_axis,
    selected_feature_names_from_pipeline,
    set_global_seed,
    stage_task_inputs,
    task_output_dir,
    task_run_context,
)
from engines.ppi.protein_network import publication_annotation_run, publication_gene_symbol_map, write_shap_annotation_evidence
from core.runtime_warnings import log_shap_diagnostic, shap_model_diagnostics
from core.shap_plotting import _regression_distribution_positions

configure_publication_plots()

MODEL_ALIASES = {
    "NN_reg": "Neural_Network_reg",
    "RF_reg": "Random_Forest_reg",
    "SVM_reg": "SVM_reg",
    "XGB_reg": "XGBoost_reg",
    "PLS_reg": "PLS_reg",
    "KNN_reg": "KNN_reg",
    "LGBM_reg": "LightGBM_reg",
    "VAE_reg": "VAE_MLP_reg",
    "MLPVAE_reg": "MLP_in_VAE_reg",
}
TREE_MODELS = {"Random_Forest_reg", "XGBoost_reg", "LightGBM_reg"}

# Independently calibrated bounded permutation-SHAP policy for regression VAE models.
REGRESSION_VAE_SHAP_EXPLANATION_COHORT_SIZE = 100
REGRESSION_VAE_SHAP_DEFAULT_BACKGROUND_SIZE = 50
REGRESSION_VAE_SHAP_PERMUTATION_CYCLES = 5
REGRESSION_MLPVAE_SHAP_PERMUTATION_CYCLES = 3
REGRESSION_VAE_SHAP_DEFAULT_BATCH_SIZE = 64


def _resolve_model_name(name: str) -> str:
    for alias, value in MODEL_ALIASES.items():
        if name.casefold() == alias.casefold() or name.casefold() == value.casefold():
            return value
    return name


def _prepare_features(model: Pipeline, X: pd.DataFrame):
    if not isinstance(model, Pipeline):
        names = list(X.columns)
        assert_protein_level_features(names, "Regression SHAP")
        validate_explanation_feature_axis(X, names, model, "Regression SHAP")
        return prediction_input_with_feature_names(X, names, model), names, model, "original_proteins"
    preprocessor = model.named_steps.get("preprocessor")
    names = list(map(str, preprocessor.get_feature_names_out())) if preprocessor is not None else selected_feature_names_from_pipeline(model, list(X.columns))
    current: Any = X
    for _, step in model.steps[:-1]:
        current = step.transform(current)
        if isinstance(current, pd.DataFrame) and not current.index.equals(X.index):
            raise ValueError("Regression SHAP preprocessing changed development sample order.")
    matrix = np.asarray(current)
    assert_protein_level_features(names, "Regression SHAP")
    source = "selected_biomarkers_and_covariates" if preprocessor is not None else ("selected_proteins" if "feature_selection" in model.named_steps else "original_proteins")
    final_estimator = model.steps[-1][1]
    validate_explanation_feature_axis(current, names, final_estimator, "Regression SHAP")
    return prediction_input_with_feature_names(matrix, names, final_estimator), names, final_estimator, source


def _save_official_shap_plots(
    prefix: str,
    model_name: str,
    values,
    X_sample: np.ndarray,
    feature_names: list[str],
    display_names: dict[str, str],
    *,
    plot_seed: int = DEFAULT_RANDOM_STATE,
    explainer_evidence=None,
    sample_evidence=None,
    feature_roles=None,
) -> None:
    from core.shap_plotting import publish_official_shap_plots, publish_shap_cohort_without_figure, shap_display_mask

    array = _regression_shap_matrix(values, len(feature_names))
    scope = {"task": "regression", "class": None, "scope": "scalar_prediction",
             "prefix": Path(prefix).name, "model": model_name,
             "output": "regression_prediction_conditional_latent" if model_name == "VAE_MLP_reg" else "regression_prediction",
             **({"latent_seed": DEFAULT_RANDOM_STATE} if model_name == "VAE_MLP_reg" else {})}
    keep = shap_display_mask(np.mean(np.abs(array), axis=0), feature_names, feature_roles)
    if feature_roles is not None:
        scope["display_features"] = "biomarkers_only"
    if not keep.any():
        publish_shap_cohort_without_figure(f"{prefix}_{model_name}", scope, ([array], X_sample, feature_names),
                                           explainer_evidence=explainer_evidence, sample_evidence=sample_evidence)
        return
    proteins = np.asarray(feature_names)[keep]
    labels = [display_names.get(str(protein), str(protein)) for protein in proteins]
    filtered_values = array[:, keep]
    features = pd.DataFrame(np.asarray(X_sample)[:, keep], columns=labels)
    publish_official_shap_plots(
        f"{prefix}_{model_name}", filtered_values, filtered_values, features, proteins, labels, plot_seed,
        output_scope=scope,
        explanation_cohort=([array], X_sample, feature_names),
        explainer_evidence=explainer_evidence,
        sample_evidence=sample_evidence,
    )


def _take_row_positions(values, positions):
    """Select positional rows without treating DataFrame positions as column labels."""
    return values.iloc[positions] if isinstance(values, pd.DataFrame) else values[positions]


def _configured_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)
    return value if value > 0 else int(default)


def _regression_vae_shap_configuration(n_samples: int, n_features: int, model_name: str) -> dict[str, int]:
    cycles = (
        REGRESSION_MLPVAE_SHAP_PERMUTATION_CYCLES
        if model_name == "MLP_in_VAE_reg"
        else REGRESSION_VAE_SHAP_PERMUTATION_CYCLES
    )
    return {
        "explanation_size": min(REGRESSION_VAE_SHAP_EXPLANATION_COHORT_SIZE, n_samples),
        "background_size": min(
            _configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE", REGRESSION_VAE_SHAP_DEFAULT_BACKGROUND_SIZE),
            n_samples,
        ),
        "permutation_cycles": cycles,
        "max_evals": cycles * (2 * n_features + 1),
        "batch_size": _configured_positive_int("BIOMARKERML_BATCH_SIZE", REGRESSION_VAE_SHAP_DEFAULT_BATCH_SIZE),
    }


def _regression_shap_matrix(values, n_features: int) -> np.ndarray:
    array = np.asarray(values.values if hasattr(values, "values") else values, dtype=float)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2 or array.shape[1] != n_features or not array.shape[0] or not np.isfinite(array).all():
        raise ValueError("Invalid scalar-regression SHAP attribution shape or values.")
    return array


def _compute_regression_vae_permutation_shap(
    final_estimator,
    X_model,
    y,
    model_name: str,
    configuration: dict[str, int] | None = None,
):
    """Compute genuine bounded permutation SHAP for scalar VAE-family regression."""
    import shap
    from core.shap_plotting import (
        fixed_latent_shap_prediction, shap_explainer_evidence, verify_shap_additivity, verify_shap_sample_axis,
    )

    n_samples, n_features = X_model.shape
    config = dict(
        _regression_vae_shap_configuration(n_samples, n_features, model_name)
        if configuration is None
        else configuration
    )
    rng = np.random.RandomState(DEFAULT_RANDOM_STATE)
    sample_positions = _regression_distribution_positions(y, n_samples, config["explanation_size"], rng)
    background_positions = _regression_distribution_positions(y, n_samples, config["background_size"], rng)
    sample = _take_row_positions(X_model, sample_positions)
    background = _take_row_positions(X_model, background_positions)
    stats = {
        "sample_positions": sample_positions,
        "explanation_size": int(len(sample_positions)),
        "background_size": int(len(background_positions)),
        "n_features": int(n_features),
        "permutation_cycles": int(config["permutation_cycles"]),
        "max_evals": int(config["max_evals"]),
        "batch_size": int(config["batch_size"]),
        "callback_invocations": 0,
        "prediction_rows": 0,
    }

    def _vae_predict(values):
        matrix = np.asarray(values)
        stats["callback_invocations"] += 1
        stats["prediction_rows"] += int(matrix.shape[0])
        predictions = np.asarray(
            fixed_latent_shap_prediction(final_estimator, matrix, seed=DEFAULT_RANDOM_STATE, classification=False)
            if model_name == "VAE_MLP_reg" else final_estimator.predict(matrix, inference_batch_size=stats["batch_size"])
        )
        if predictions.ndim == 2 and predictions.shape[1] == 1:
            predictions = predictions[:, 0]
        if predictions.ndim != 1 or predictions.shape[0] != matrix.shape[0]:
            raise ValueError("VAE regression SHAP requires one prediction per input row.")
        if model_name == "VAE_MLP_reg" and not np.isfinite(predictions).all():
            from core.sample_feasibility import RegressionLossOutOfRange

            raise RegressionLossOutOfRange("Non-finite conditional VAE regression SHAP predictions.")
        return predictions

    explainer = shap.PermutationExplainer(_vae_predict, background, seed=DEFAULT_RANDOM_STATE)
    explanation = explainer(
        sample,
        max_evals=stats["max_evals"],
        batch_size=stats["batch_size"],
        silent=True,
    )
    verify_shap_sample_axis(explanation, sample)
    values = _regression_shap_matrix(explanation, n_features)
    output = _vae_predict(sample)
    verify_shap_additivity([values], explanation.base_values, output, sample_bases=True, context=model_name)
    stats["explainer_evidence"] = shap_explainer_evidence(explainer, "permutation", explanation.base_values,
                                                        output, sample_bases=True, requested_background=background,
                                                        background_positions=background_positions)
    return values, sample, background, stats, explanation


def _compute_importance(model_name: str, final_estimator, X_model: np.ndarray, y=None, *, trace=None, fitted_frame=None,
                        sampling_seed=DEFAULT_RANDOM_STATE, explainer_seed=DEFAULT_RANDOM_STATE):
    from core.shap_plotting import call_shap_permutation, shap_explainer_evidence, verify_shap_additivity, verify_shap_sample_axis
    from core.shap_plotting import record_shap_sampling, representative_shap_positions

    n_features = X_model.shape[1]
    fitted_frame = X_model if fitted_frame is None else fitted_frame
    if len(fitted_frame) != len(X_model):
        raise ValueError("SHAP fitted and transformed sample axes differ.")
    bases = output = explainer_evidence = None
    background = background_positions = None
    sample_bases = False
    try:
        import shap
        if model_name in {"VAE_MLP_reg", "MLP_in_VAE_reg"}:
            values, sample, _, stats, _ = _compute_regression_vae_permutation_shap(
                final_estimator, X_model, y, model_name
            )
            explainer_evidence = stats["explainer_evidence"]
            sample_positions = stats["sample_positions"]
            log_shap_diagnostic(
                "explainer=permutation Regression VAE-family SHAP: cohort={}, background={}, features={}, cycles={}, max_evals={}, callback_rows={}.".format(
                    stats["explanation_size"],
                    stats["background_size"],
                    stats["n_features"],
                    stats["permutation_cycles"],
                    stats["max_evals"],
                    stats["prediction_rows"],
                )
            )
            details, _ = explainer_evidence
            log_shap_diagnostic(f"verified VAE-family masker background_actual={details.get('background_rows', 'not_recorded')} "
                                f"background_limit={details.get('background_max_samples', 'not_recorded')} "
                                f"batch_size={stats.get('batch_size')} callback_invocations={stats.get('callback_invocations')}")
        else:
            rng = np.random.RandomState(sampling_seed)
            sample_positions = representative_shap_positions(fitted_frame, y, 120, _regression_distribution_positions, rng)
            sample = _take_row_positions(X_model, sample_positions)
            background_limit = None
            if model_name in TREE_MODELS:
                kind = "tree_path_dependent"
                explainer = shap.TreeExplainer(final_estimator, model_output="raw")
                values = explainer.shap_values(sample)
                bases, output = explainer.expected_value, final_estimator.predict(sample)
            else:
                kind = "permutation"
                background_limit = 30
                background_positions = representative_shap_positions(fitted_frame, y, background_limit,
                                                                      _regression_distribution_positions, rng)
                background = _take_row_positions(X_model, background_positions)
                names = list(sample.columns) if isinstance(sample, pd.DataFrame) else None

                def predict(values):
                    prepared = prediction_input_with_feature_names(values, names, final_estimator) if names is not None else values
                    return final_estimator.predict(prepared)

                explainer = shap.PermutationExplainer(predict, background, seed=explainer_seed)
                max_evals = max(2 * n_features + 1, 20)
                log_shap_diagnostic(f"explainer=permutation cohort={len(sample)} background={len(background)} "
                                    f"features={n_features} max_evals={max_evals}")
                explanation = call_shap_permutation(explainer, sample, max_evals=max_evals)
                verify_shap_sample_axis(explanation, sample)
                values, bases, output = explanation.values, explanation.base_values, predict(sample)
                sample_bases = True
    except (ImportError, NotImplementedError) as exc:
        print(f"SHAP explainer fallback for {model_name}: {exc}")
        print(f"Official SHAP plots skipped for {model_name}; estimator importance will be used for publication plots.")
        importance, source_type = estimator_importance_with_source(final_estimator, n_features)
        return np.abs(importance), source_type, None, None
    matrix = _regression_shap_matrix(values, n_features)
    if len(matrix) != len(sample):
        raise ValueError("Regression SHAP sample axis disagrees with the explanation cohort.")
    if output is not None:
        verify_shap_additivity([matrix], bases, output, sample_bases=sample_bases, context=model_name)
        explainer_evidence = shap_explainer_evidence(explainer, kind, bases, output, sample_bases=sample_bases,
                                                    requested_background=background, background_positions=background_positions)
        record_shap_sampling(explainer_evidence, sample_positions, y,
                             policy="target-quantile-v1" if y is not None else "uniform-no-target-v1",
                             sample_limit=120, background_limit=background_limit, seed=sampling_seed)
        details, _ = explainer_evidence
        if kind == "permutation":
            details["explainer_seed"] = explainer_seed
        log_shap_diagnostic(f"verified explainer={kind} cohort={len(sample)} features={n_features} "
                            f"background_actual={details.get('background_rows', 'fitted_tree_paths')} "
                            f"background_limit={details.get('background_max_samples', 'not_applicable')}")
    if trace is not None:
        if output is None and y is not None:
            record_shap_sampling(explainer_evidence, sample_positions, y, policy="vae-target-quantile-v1",
                                 sample_limit=REGRESSION_VAE_SHAP_EXPLANATION_COHORT_SIZE,
                                 background_limit=_configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE",
                                                                           REGRESSION_VAE_SHAP_DEFAULT_BACKGROUND_SIZE),
                                 seed=DEFAULT_RANDOM_STATE)
        if output is None:
            explainer_evidence[0]["explainer_seed"] = DEFAULT_RANDOM_STATE
        trace["explainer_evidence"] = explainer_evidence
        trace["sample_positions"] = sample_positions
    return np.mean(np.abs(matrix), axis=0), "shap", values, sample


def _plot_bar(
    prefix: str,
    model_name: str,
    shap_df: pd.DataFrame,
    top_n: int,
    display_names: dict[str, str],
) -> None:
    from core.shap_plotting import record_independent_shap_bar

    value_column = "ImportanceValue" if "ImportanceValue" in shap_df.columns else "MeanAbsSHAP"
    true_shap = bool(shap_df.get("IsTrueSHAP", pd.Series(False, index=shap_df.index)).fillna(False).all())
    plot_df = shap_df.loc[meaningful_display_mask(shap_df[value_column])].head(top_n).copy().iloc[::-1]
    if plot_df.empty:
        return
    plot_df["DisplayFeature"] = plot_df["Feature"].astype(str).map(
        lambda feature: display_names.get(feature, feature)
    )
    fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.28 * len(plot_df))))
    bars = ax.barh(plot_df["DisplayFeature"], plot_df[value_column], color="#4C78A8")
    ax.set_xlabel("Mean absolute SHAP" if true_shap else "Model-specific importance")
    ax.set_ylabel("")
    ax.set_title(f"{model_name.replace('_', ' ').title()} {'SHAP' if true_shap else 'Feature Importance'}")
    if len(plot_df) <= 30:
        max_value = float(plot_df[value_column].max()) if not plot_df.empty else 0.0
        offset = max(max_value * 0.01, 1e-9)
        for bar in bars:
            value = bar.get_width()
            ax.text(value + offset, bar.get_y() + bar.get_height() / 2, format_effect_value(value), va="center", fontsize=9)
        ax.set_xlim(0, max_value * 1.15 if max_value > 0 else 1.0)
    plt.tight_layout()
    figure = f"{prefix}_{model_name}_shap_bar.png"
    plt.savefig(figure)
    plt.close(fig)
    record_independent_shap_bar(figure, plot_df, value_column, top_n)


def _plot_dot(prefix: str, model_name: str, shap_df: pd.DataFrame, top_n: int) -> None:
    plot_df = shap_df.head(top_n).copy()
    value_column = "ImportanceValue" if "ImportanceValue" in plot_df.columns else "MeanAbsSHAP"
    true_shap = bool(plot_df.get("IsTrueSHAP", pd.Series(False, index=plot_df.index)).fillna(False).all())
    fig, ax = plt.subplots(figsize=(8.0, max(4.0, 0.28 * len(plot_df))))
    ax.scatter(plot_df[value_column], np.arange(len(plot_df)), s=38, color="#4C78A8")
    ax.set_yticks(np.arange(len(plot_df)), plot_df["Feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute SHAP" if true_shap else "Model-specific importance")
    ax.set_title(f"{model_name.replace('_', ' ').title()} {'SHAP' if true_shap else 'Importance'} Summary")
    plt.tight_layout()
    plt.savefig(f"{prefix}_{model_name}_shap_summary_dot.png")
    plt.close(fig)


def _load_vae_regression_artifact(output_prefix: str, model_name: str):
    from core.data_contracts import read_fitted_sample_identity, require_declared_fitted_evidence, verify_fitted_artifacts
    from core.publication_utils import load_neural_joblib, validate_neural_inference

    if model_name == "MLP_in_VAE_reg":
        artifact_path = f"{output_prefix}_MLP_in_VAE_reg_final_artifact.pkl"
        model_path = f"{output_prefix}_MLP_in_VAE_reg_best_model.pkl"
        manifest = f"{output_prefix}_{model_name}_manifest.json"
        if require_declared_fitted_evidence(manifest, "regression", model_name, (artifact_path,),
                                            optional=(model_path,)):
            return None
        if not os.path.exists(artifact_path):
            if os.path.lexists(artifact_path) or os.path.lexists(model_path):
                raise ValueError("MLPVAE regression artifact lacks the fitted preprocessing and development rows required for SHAP.")
            return None
        verify_fitted_artifacts(manifest, "regression", model_name, [artifact_path],
                                declared_companions=(model_path,))
        artifact = load_neural_joblib(artifact_path)
        model, X_model, targets = reload_neural_bundle(artifact, "MLPVAE regression", regression=True)
        return model, X_model, targets, list(X_model.columns)
    if model_name != "VAE_MLP_reg":
        return None
    model_path = f"{output_prefix}_vae_reg_model.pkl"
    scaler_path = f"{output_prefix}_vae_reg_scaler.pkl"
    data_path = f"{output_prefix}_vae_reg_data.pkl"
    bundle_path = f"{output_prefix}_VAE_MLP_reg_final_artifact.pkl"
    manifest = f"{output_prefix}_vae_reg_manifest.json"
    if require_declared_fitted_evidence(manifest, "regression", model_name, (model_path, scaler_path, data_path),
                                        optional=(bundle_path,)):
        return None
    present = [os.path.isfile(path) for path in (model_path, scaler_path, data_path)]
    if not any(present):
        if any(os.path.lexists(path) for path in (model_path, scaler_path, data_path, bundle_path)):
            raise ValueError("VAE regression artifact lacks paired fitted data required for SHAP.")
        return None
    if not all(present):
        raise ValueError("Incomplete paired VAE regression model, preprocessing or data artifact.")
    verify_fitted_artifacts(manifest, "regression", model_name, [model_path, scaler_path, data_path])
    model = load_neural_joblib(model_path)
    scaler = joblib.load(scaler_path)
    data = joblib.load(data_path)
    if not isinstance(data, (tuple, list)) or len(data) < 2:
        raise ValueError(f"Invalid paired VAE regression data artifact: {data_path}")
    X_raw = data[0]
    y = np.asarray(data[1])
    validate_reload_input(X_raw, y, scaler, data_path, regression=True)
    transformed = scaler.transform(X_raw)
    if isinstance(transformed, pd.DataFrame):
        if isinstance(X_raw, pd.DataFrame) and not transformed.index.equals(X_raw.index):
            raise ValueError(f"VAE regression preprocessing changed sample order: {data_path}")
        X_model = transformed
        feature_names = list(map(str, X_model.columns))
    else:
        if hasattr(scaler, "get_feature_names_out"):
            feature_names = list(map(str, scaler.get_feature_names_out()))
        elif len(data) >= 3:
            feature_names = list(data[2])
        else:
            raise ValueError(f"VAE regression artifact lacks feature identities: {data_path}")
        X_model = pd.DataFrame(transformed, columns=feature_names,
                               index=X_raw.index if isinstance(X_raw, pd.DataFrame) else None)
    assert_protein_level_features(feature_names, "VAE regression artifact")
    if len(data) >= 3 and list(map(str, data[2])) != list(map(str, feature_names)):
        raise ValueError(f"VAE regression paired feature order mismatch: {data_path}")
    validate_reload_input(X_model, y, model, data_path, regression=True)
    validate_neural_inference(model, model_name)
    X_model.attrs["biomarkerml_feature_roles"] = dict(getattr(scaler, "feature_roles_out_", {}))
    sample_identity = read_fitted_sample_identity(X_raw)
    if sample_identity is not None:
        X_model.attrs["biomarkerml_fitted_samples"] = sample_identity
    return model, X_model, y, feature_names


def _publication_display_map(
    table: pd.DataFrame,
    num_features: int,
    *,
    species: int,
    offline: bool,
    evidence: dict | None = None,
    prefix: str | None = None,
) -> dict[str, str]:
    candidates = (
        table.loc[meaningful_display_mask(table["ImportanceValue"] if "ImportanceValue" in table.columns else table["MeanAbsSHAP"])]
        .head(max(20, int(num_features)))["Feature"]
        .astype(str)
        .tolist()
    )
    if "FeatureRole" in table:
        biomarkers = set(table.loc[table["FeatureRole"].eq("BIOMARKER"), "Feature"].astype(str))
        candidates = [feature for feature in candidates if feature in biomarkers]
    annotations = None
    if prefix and Path.cwd().name == "regression_shap":
        from engines.report.publication_export import _localized_annotation_evidence

        annotations = _localized_annotation_evidence(Path.cwd().parent, prefix, species)
    return publication_gene_symbol_map(candidates, species=species, offline=offline, evidence=evidence,
                                       annotations=annotations)


def calculate_shap_values(
    model_name: str,
    num_features: int,
    output_prefix: str,
    *,
    species: int = 9606,
    offline: bool = False,
    plot_seed: int = DEFAULT_RANDOM_STATE,
    task_seed: int = DEFAULT_RANDOM_STATE,
) -> None:
    model_name = _resolve_model_name(model_name)
    from core.shap_plotting import shap_sample_evidence

    trace = {}
    if model_name in {"VAE_MLP_reg", "MLP_in_VAE_reg"}:
        artifact = _load_vae_regression_artifact(output_prefix, model_name)
        if artifact is None:
            print(f"Skipping {model_name}: missing regression VAE artifacts.")
            return
        final_estimator, X_model, y, feature_names = artifact
        source = "original_proteins"
        importance, importance_source, raw_values, shap_sample = _compute_importance(
            model_name, final_estimator, X_model, y=y, trace=trace,
        )
        if importance_source == "shap":
            trace["sample_evidence"] = shap_sample_evidence(X_model, trace["sample_positions"])
        _publish_regression_result(
            output_prefix, model_name, num_features, feature_names, source,
            importance, importance_source, raw_values, shap_sample,
            X_model.attrs.get("biomarkerml_feature_roles", {}), trace,
            species=species, offline=offline, plot_seed=plot_seed,
        )
        return
    model_path = f"{output_prefix}_{model_name}_best_model.pkl"
    x_path = f"{output_prefix}_{model_name}_X.npy"
    feature_path = f"{output_prefix}_{model_name}_feature_names.npy"
    data_path = f"{output_prefix}_{model_name}_data.pkl"
    from core.data_contracts import require_declared_fitted_evidence, verify_fitted_artifacts

    manifest = f"{output_prefix}_{model_name}_manifest.json"
    if require_declared_fitted_evidence(manifest, "regression", model_name, (model_path,), optional=(data_path,)):
        print(f"Skipping {model_name}: no fitted regression artifacts.")
        return
    has_model, has_data, has_x, has_features = map(os.path.isfile, (model_path, data_path, x_path, feature_path))
    if not has_model:
        require_declared_fitted_evidence(manifest, "regression", model_name, (model_path, data_path))
        if not any((has_data, has_x, has_features)):
            print(f"Skipping {model_name}: no fitted regression artifacts.")
            return
    if not has_model or not (has_data or (has_x and has_features)):
        raise ValueError(f"{model_name}: incomplete paired regression SHAP artifacts.")
    verify_fitted_artifacts(manifest, "regression", model_name,
                            [model_path, data_path] if has_data else [model_path, x_path, feature_path])
    model = joblib.load(model_path)
    if os.path.exists(data_path):
        data = joblib.load(data_path)
        if not isinstance(data, (tuple, list)) or len(data) not in {2, 3}:
            raise ValueError(f"Invalid paired regression SHAP data artifact: {data_path}")
        X, y = data[:2]
        roles = data[2] if len(data) == 3 else None
        if not isinstance(X, pd.DataFrame):
            raw_names = getattr(model, "feature_names_in_", None)
            if raw_names is None:
                raise ValueError(f"Regression SHAP artifact lacks raw feature identities: {data_path}")
            X = pd.DataFrame(X, columns=raw_names)
        validate_reload_input(X, y, model, data_path, regression=True)
    else:
        features = np.load(feature_path, allow_pickle=True).astype(str)
        X = pd.DataFrame(np.load(x_path, allow_pickle=True), columns=features)
        roles = None
        y = None  # A legacy raw array is not bound to OOF target order.
    X_model, feature_names, final_estimator, source = _prepare_features(model, X)
    importance, importance_source, raw_values, shap_sample = _compute_importance(
        model_name, final_estimator, X_model, y=y, trace=trace, fitted_frame=X,
        sampling_seed=task_seed, explainer_seed=task_seed,
    )
    if importance_source == "shap":
        trace["sample_evidence"] = shap_sample_evidence(X, trace["sample_positions"])
    preprocessor = model.named_steps.get("preprocessor") if isinstance(model, Pipeline) else None
    _publish_regression_result(
        output_prefix, model_name, num_features, feature_names, source,
        importance, importance_source, raw_values, shap_sample,
        preprocessor.feature_roles_out_ if preprocessor is not None else X.attrs.get("biomarkerml_feature_roles", {}), trace,
        species=species, offline=offline, plot_seed=plot_seed,
    )


def _publish_regression_result(
    output_prefix, model_name, num_features, feature_names, source, importance, importance_source,
    raw_values, shap_sample, role_map, trace, *, species, offline, plot_seed,
):
    from core.shap_plotting import shap_artifact_transaction

    is_true_shap = str(importance_source).casefold() == "shap"
    values = np.asarray(importance, dtype=float)
    df = pd.DataFrame({
        "Feature": feature_names,
        "ImportanceValue": values,
        "ImportanceType": "SHAP" if is_true_shap else str(importance_source),
        "IsTrueSHAP": is_true_shap,
        "AttributionScale": ("regression_prediction_conditional_latent" if model_name == "VAE_MLP_reg"
                             else "regression_prediction") if is_true_shap else "",
        "MeanAbsSHAP": values if is_true_shap else np.nan,
        "Model": model_name,
        "Task": "regression",
        "FeatureSource": source,
        "Fold": "Full",
        "ClassName": "Global",
        "Importance_Source": importance_source,
    }).sort_values("ImportanceValue", ascending=False).reset_index(drop=True)
    df["FeatureRole"] = df["Feature"].map(role_map).fillna("BIOMARKER")
    df.insert(df.columns.get_loc("Importance_Source"), "IsProteinLevel", df["FeatureRole"].eq("BIOMARKER"))
    top = df.loc[df["FeatureRole"] == "BIOMARKER"].head(min(num_features, len(df))).copy()
    top.insert(1, "Rank", np.arange(1, len(top) + 1))
    with shap_artifact_transaction(output_prefix, model_name) as staged_prefix:
        df.to_csv(f"{staged_prefix}_{model_name}_shap_values.csv", index=False)
        top.to_csv(f"{staged_prefix}_{model_name}_top_shap_biomarkers.csv", index=False)
        annotation_evidence = {}
        display_names = _publication_display_map(
            df, num_features, species=species, offline=offline, evidence=annotation_evidence, prefix=output_prefix,
        )
        write_shap_annotation_evidence(staged_prefix, model_name, annotation_evidence)
        if importance_source == "shap":
            _save_official_shap_plots(staged_prefix, model_name, raw_values, shap_sample, feature_names, display_names,
                                      plot_seed=plot_seed, explainer_evidence=trace["explainer_evidence"],
                                      sample_evidence=trace["sample_evidence"],
                                      feature_roles=df.set_index("Feature")["FeatureRole"].to_dict())
        _plot_bar(staged_prefix, model_name, df, num_features, display_names)
        _plot_dot(staged_prefix, model_name, df, num_features)
    print(f"Finished SHAP for {model_name}")
    log_shap_diagnostic(f"published model_key={model_name} importance_source={importance_source}")


def main():
    from core.publication_utils import NeuralArtifactDeviceUnavailable
    from core.sample_feasibility import RegressionLossOutOfRange
    from core.workflow_tasks import _record_unavailable_shap_model

    parser = argparse.ArgumentParser(description="Protein-level SHAP analysis for BiomarkerML regression models.")
    parser.add_argument("--input", default=None, help="Task input directory containing fitted model artifacts.")
    parser.add_argument("--p", "-p", default=None, dest="prefix")
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--m", "-m", nargs="+", required=True, dest="models")
    parser.add_argument("--f", "-f", type=int, default=20, dest="num_features")
    parser.add_argument("--species", type=int, default=9606)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prefix = build_output_prefix(args.input, args.prefix)
    set_global_seed(args.seed)
    outdir = task_output_dir(args.outdir, "regression_shap")
    stage_task_inputs(args.input, outdir, prefix)
    with task_run_context(args.outdir, "regression_shap"), publication_annotation_run(outdir, prefix):
        for index, model_name in enumerate(args.models, start=1):
            print(f"SHAP model: {model_name} ({index}/{len(args.models)})")
            try:
                with shap_model_diagnostics(outdir, prefix, "regression", model_name):
                    calculate_shap_values(model_name, args.num_features, prefix, species=args.species,
                                          offline=args.offline, plot_seed=args.seed, task_seed=args.seed)
            except NeuralArtifactDeviceUnavailable as exc:
                _record_unavailable_shap_model(outdir, prefix, model_name, _resolve_model_name(model_name), exc,
                                               reason="fitted device unavailable", task="regression",
                                               task_seed=args.seed, top_n=args.num_features)
            except RegressionLossOutOfRange as exc:
                _record_unavailable_shap_model(outdir, prefix, model_name, _resolve_model_name(model_name), exc,
                                               reason="numerically unavailable")
        from engines.reliability.biomarker_reliability import run_publication_biomarker_analysis
        run_publication_biomarker_analysis(prefix, task="regression")


if __name__ == "__main__":
    main()
