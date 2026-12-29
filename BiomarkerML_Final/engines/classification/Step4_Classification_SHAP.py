from __future__ import annotations

import argparse
import os
import re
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
    plot_average_shap_per_class,
    selected_feature_names_from_pipeline,
    set_global_seed,
    stage_task_inputs,
    task_output_dir,
    task_run_context,
)
from core.runtime_warnings import log_shap_diagnostic, shap_library_notice, shap_model_diagnostics
from core.shap_plotting import _representative_row_positions
from engines.ppi.protein_network import publication_annotation_run, publication_gene_symbol_map, write_shap_annotation_evidence

configure_publication_plots()

MODEL_ALIASES = {
    "KNN": "knn",
    "RF": "random_forest",
    "NN": "neural_network",
    "SVM": "svm",
    "XGB": "xgboost",
    "PLSDA": "plsda",
    "VAE": "vae",
    "LGBM": "lightgbm",
    "LR": "logistic_regression",
    "MLPVAE": "vaemlp",
    "GNB": "gaussiannb",
}
TREE_MODELS = {"random_forest", "xgboost", "lightgbm"}
LINEAR_MODELS = {"logistic_regression"}


def _classification_shap_scale(model_name):
    if model_name in {"xgboost", "lightgbm"}:
        return "classification_raw_margin"
    if model_name in LINEAR_MODELS:
        return "classification_decision_logit"
    if model_name == "vae":
        return "classification_probability_conditional_latent"
    return "classification_probability"

# Bounded, calibrated permutation-SHAP policy for costly Torch VAE classifiers.
VAE_SHAP_EXPLANATION_COHORT_SIZE = 100
VAE_SHAP_DEFAULT_BACKGROUND_SIZE = 50
VAE_SHAP_PERMUTATION_CYCLES = 5
MLPVAE_SHAP_PERMUTATION_CYCLES = 3
VAE_SHAP_DEFAULT_BATCH_SIZE = 64


def _resolve_model_name(name: str) -> str:
    for alias, value in MODEL_ALIASES.items():
        if name.casefold() == alias.casefold() or name.casefold() == value.casefold():
            return value
    return name


def _load_artifact(prefix: str, model_name: str):
    from core.data_contracts import read_fitted_sample_identity, require_declared_fitted_evidence, verify_fitted_artifacts
    from core.publication_utils import load_neural_joblib, validate_neural_inference

    manifest = f"{prefix}_{model_name}_manifest.json"
    model_path = f"{prefix}_{model_name}_model.pkl"
    data_path = f"{prefix}_{model_name}_data.pkl"
    scaler_path = f"{prefix}_{model_name}_scaler.pkl"
    is_neural = model_name in {"vae", "vaemlp"}
    bundle = f"{prefix}_{model_name}_final_artifact.pkl"
    if require_declared_fitted_evidence(manifest, "classification", model_name, (),
                                        optional=(model_path, data_path, scaler_path, bundle)):
        return None
    if model_name == "vaemlp":
        final_path = bundle
        declared = None
        metadata = None
        if os.path.isfile(manifest):
            import json

            metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
            verify_fitted_artifacts(manifest, "classification", model_name, [], metadata=metadata)
            if "artifacts" in metadata:
                declared = Path(final_path).name in metadata["artifacts"]
        if declared or (declared is None and os.path.isfile(final_path)):
            if not os.path.isfile(final_path):
                raise ValueError(f"Missing declared MLPVAE final artifact: {final_path}")
            verify_fitted_artifacts(manifest, "classification", model_name, [final_path], metadata=metadata,
                                    declared_companions=(model_path, data_path, scaler_path))
            artifact = load_neural_joblib(final_path)
            model, transformed, targets = reload_neural_bundle(artifact, "MLPVAE classification")
            _class_names(artifact["label_encoder"], model, len(np.unique(targets)))
            return model, transformed, targets, artifact["label_encoder"]
    has_model, has_data = os.path.isfile(model_path), os.path.isfile(data_path)
    if not has_model and not has_data:
        require_declared_fitted_evidence(manifest, "classification", model_name, (model_path, data_path))
        if is_neural and (os.path.lexists(scaler_path) or os.path.lexists(bundle)):
            raise ValueError(f"{model_name}: existing neural artifact lacks the paired fitted model and development rows.")
        print(f"Skipping {model_name}: missing model or data artifact.")
        return None
    if not has_model or not has_data:
        raise ValueError(f"Missing paired classification SHAP artifact: {data_path if has_model else model_path}")
    if is_neural and not os.path.isfile(scaler_path):
        raise ValueError(f"Missing fitted neural preprocessing artifact: {scaler_path}")
    paths = [model_path, data_path] + ([scaler_path] if os.path.isfile(scaler_path) else [])
    verify_fitted_artifacts(manifest, "classification", model_name, paths)
    model = load_neural_joblib(model_path) if is_neural else joblib.load(model_path)
    data = joblib.load(data_path)
    if not isinstance(data, (tuple, list)) or len(data) < 2:
        raise ValueError(f"Invalid paired classification data artifact: {data_path}")
    X = data[0]
    y = np.asarray(data[1])
    encoder = data[2] if len(data) >= 3 else None
    feature_names = data[3] if len(data) >= 4 else None
    scaler = joblib.load(scaler_path) if os.path.isfile(scaler_path) else None
    if scaler is not None and isinstance(model, Pipeline):
        raise ValueError(f"Refusing to apply external preprocessing to a fitted classification pipeline: {scaler_path}")
    if np.asarray(X).ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError(f"Classification artifact sample/target axis mismatch: {data_path}")
    if not isinstance(X, pd.DataFrame):
        raw_names = getattr(scaler if scaler is not None else model, "feature_names_in_", None)
        if raw_names is None and scaler is None:
            raw_names = feature_names
        if raw_names is None:
            raise ValueError(f"Classification artifact lacks feature identities: {data_path}")
        names = [str(name) for name in raw_names]
        X = pd.DataFrame(np.asarray(X), columns=names)
    validate_reload_input(X, y, scaler if scaler is not None else model, data_path)
    if scaler is not None:
        raw_index = X.index
        sample_identity = read_fitted_sample_identity(X)
        transformed = scaler.transform(X)
        if isinstance(transformed, pd.DataFrame):
            if not transformed.index.equals(raw_index):
                raise ValueError(f"Neural preprocessing changed sample order: {data_path}")
            X = transformed
        else:
            if hasattr(scaler, "get_feature_names_out"):
                names = list(scaler.get_feature_names_out())
            elif feature_names is not None:
                names = list(map(str, feature_names))
            else:
                raise ValueError(f"Neural preprocessing lacks output feature identities: {scaler_path}")
            X = pd.DataFrame(transformed, columns=names, index=raw_index)
        if is_neural and feature_names is not None and list(map(str, X.columns)) != list(map(str, feature_names)):
            raise ValueError(f"Neural preprocessing feature order conflicts with paired artifact: {data_path}")
        validate_reload_input(X, y, model, data_path)
        X.attrs["biomarkerml_feature_roles"] = dict(getattr(scaler, "feature_roles_out_", {}))
        if sample_identity is not None:
            X.attrs["biomarkerml_fitted_samples"] = sample_identity
    if is_neural:
        validate_neural_inference(model, model_name)
        _class_names(encoder, model, len(np.unique(y)))
    return model, X, y, encoder


def _prepare_features(model: Pipeline, X: pd.DataFrame):
    if not isinstance(model, Pipeline):
        names = list(X.columns)
        assert_protein_level_features(names, "Classification SHAP")
        validate_explanation_feature_axis(X, names, model, "Classification SHAP")
        return prediction_input_with_feature_names(X, names, model), names, model, "original_proteins"
    preprocessor = model.named_steps.get("preprocessor")
    names = list(map(str, preprocessor.get_feature_names_out())) if preprocessor is not None else selected_feature_names_from_pipeline(model, list(X.columns))
    current: Any = X
    for _, step in model.steps[:-1]:
        current = step.transform(current)
        if isinstance(current, pd.DataFrame) and not current.index.equals(X.index):
            raise ValueError("Classification SHAP preprocessing changed development sample order.")
    matrix = np.asarray(current)
    assert_protein_level_features(names, "Classification SHAP")
    source = "selected_biomarkers_and_covariates" if preprocessor is not None else ("selected_proteins" if "feature_selection" in model.named_steps else "original_proteins")
    final_estimator = model.steps[-1][1]
    validate_explanation_feature_axis(current, names, final_estimator, "Classification SHAP")
    return prediction_input_with_feature_names(matrix, names, final_estimator), names, final_estimator, source


def _class_names(encoder, final_estimator, n_classes: int) -> list[str]:
    if encoder is not None and hasattr(encoder, "classes_"):
        fitted = getattr(final_estimator, "classes_", None)
        if len(encoder.classes_) != n_classes or pd.Index(encoder.classes_).has_duplicates:
            raise ValueError("Classification artifact encoder class identity mismatch.")
        if fitted is None or not (np.array_equal(fitted, np.arange(n_classes)) or np.array_equal(fitted, encoder.classes_)):
            raise ValueError("Classification artifact fitted classes do not match its label encoder.")
        return [str(x) for x in encoder.classes_]
    fitted = getattr(final_estimator, "classes_", None)
    if fitted is not None:
        if len(fitted) != n_classes or pd.Index(fitted).has_duplicates:
            raise ValueError("Classification artifact fitted class identity mismatch.")
        return [str(x) for x in final_estimator.classes_]
    raise ValueError("Classification artifact lacks class identities; cannot label SHAP output.")


def _class_attribution_arrays(values, n_features: int, class_names: list[str], *,
                              layout=None, output_classes=None, feature_names=None):
    if len(class_names) < 2 or len(set(class_names)) != len(class_names) or any(not name for name in class_names):
        raise ValueError("Classification SHAP requires distinct class identities.")
    declared_features = getattr(values, "feature_names", None)
    if feature_names is not None and declared_features is not None and list(declared_features) != list(feature_names):
        raise ValueError("Classification SHAP feature identities disagree with the explanation cohort.")
    if layout not in (None, "features_classes", "classes_features"):
        raise ValueError("Unsupported classification SHAP array layout.")
    values = values.values if hasattr(values, "values") else values
    if isinstance(values, list):
        arrays = [np.asarray(value, dtype=float) for value in values]
    else:
        matrix = np.asarray(values, dtype=float)
        if matrix.ndim == 2:
            arrays = [matrix]
        elif matrix.ndim == 3:
            output_widths = {1, 2} if len(class_names) == 2 else {len(class_names)}
            feature_first = matrix.shape[1] == n_features and matrix.shape[2] in output_widths
            class_first = matrix.shape[2] == n_features and matrix.shape[1] in output_widths
            if layout is None and feature_first and class_first:
                raise ValueError("Ambiguous classification SHAP axes require an explicit producer layout.")
            if feature_first and layout in (None, "features_classes"):
                arrays = [matrix[:, :, i] for i in range(matrix.shape[2])]
            elif class_first and layout in (None, "classes_features"):
                arrays = [matrix[:, i, :] for i in range(matrix.shape[1])]
            else:
                raise ValueError("Classification SHAP shape does not match its declared output layout.")
        else:
            raise ValueError("Unexpected classification SHAP array shape.")
    if ((len(arrays) != len(class_names) and (len(arrays), len(class_names)) != (1, 2))
            or not arrays or any(array.ndim != 2 or array.shape[1] != n_features
                                 or array.shape != arrays[0].shape or not array.shape[0]
                                 or not np.isfinite(array).all() for array in arrays)):
        raise ValueError("Classification SHAP attribution has an invalid sample, feature or class axis.")
    if output_classes is not None:
        identities = list(output_classes)
        expected = list(class_names) if len(arrays) > 1 else list(class_names[-1:])
        if len(identities) != len(expected) or set(identities) != set(expected):
            raise ValueError("Classification SHAP class identities disagree with the fitted output axis.")
        arrays = [arrays[identities.index(label)] for label in expected]
    return arrays


def _mean_abs_from_shap_values(values, n_features: int, class_names: list[str], *, n_samples: int | None = None):
    arrays = _class_attribution_arrays(values, n_features, class_names)
    if n_samples is not None and len(arrays[0]) != n_samples:
        raise ValueError("Classification SHAP sample axis disagrees with the explanation cohort.")
    means = np.mean(np.abs(np.stack(arrays)), axis=1)
    if len(arrays) == 1:
        return {"Mean SHAP Value for Global": means[0]}, means[0]
    return dict(zip((f"Mean SHAP Value for {label}" for label in class_names), means)), means.mean(axis=0)


def _summary_plot_values(values, n_features: int):
    values = values.values if hasattr(values, "values") else values
    if isinstance(values, list):
        arrays = [np.asarray(v) for v in values]
        if not arrays or any(v.ndim != 2 or v.shape[1] != n_features or v.shape != arrays[0].shape for v in arrays):
            raise ValueError("Invalid classification SHAP figure axes.")
        return arrays
    arr = np.asarray(values)
    if arr.ndim != 2 or arr.shape[1] != n_features:
        raise ValueError("Classification SHAP figure arrays require known class and feature axes.")
    return arr


def _signed_class_arrays_from_shap_values(values, n_features: int, class_names: list[str], *,
                                          complementary_probability=False) -> list[tuple[str, np.ndarray]]:
    arrays = _class_attribution_arrays(values, n_features, class_names)
    if len(arrays) == 1 and len(class_names) == 2:
        if not complementary_probability:
            return [(class_names[1], arrays[0])]
        arrays = [-arrays[0], arrays[0]]
    return list(zip(class_names, arrays))


def _lightgbm_shap_raw_outputs(output, aligned, class_names):
    """Pair documented binary raw margins with the outputs actually returned by TreeSHAP."""
    raw = np.asarray(output)
    if len(class_names) == len(aligned) == 2 and raw.shape == (len(aligned[0]),):
        return np.column_stack((-raw, raw))
    return raw


def _save_official_shap_plots(
    prefix: str,
    model_name: str,
    values,
    X_sample: np.ndarray,
    feature_names: list[str],
    display_names: dict[str, str],
    *,
    plot_seed: int = DEFAULT_RANDOM_STATE,
    class_names: list[str] | None = None,
    explainer_evidence=None,
    sample_evidence=None,
    feature_roles=None,
) -> None:
    from core.shap_plotting import publish_official_shap_plots, publish_shap_cohort_without_figure, shap_display_mask

    if class_names is not None:
        aligned = _class_attribution_arrays(values, len(feature_names), class_names)
        plot_values = aligned if len(aligned) > 1 else aligned[0]
    else:
        plot_values = _summary_plot_values(values, len(feature_names))
    arrays = plot_values if isinstance(plot_values, list) else [np.asarray(plot_values)]
    scope = None if not class_names else {
        "task": "classification", "class": class_names[-1], "scope": "one_class",
        "prefix": Path(prefix).name, "model": model_name, "class_axis": list(class_names),
        "output": _classification_shap_scale(model_name),
        **({"latent_seed": DEFAULT_RANDOM_STATE} if model_name == "vae" else {}),
    }
    mean_abs = np.mean(np.stack([np.mean(np.abs(array), axis=0) for array in arrays]), axis=0)
    keep = shap_display_mask(mean_abs, feature_names, feature_roles)
    if scope is not None and feature_roles is not None:
        scope["display_features"] = "biomarkers_only"
    if not keep.any():
        if scope is not None:
            publish_shap_cohort_without_figure(f"{prefix}_{model_name}", scope, (arrays, X_sample, feature_names),
                                               explainer_evidence=explainer_evidence, sample_evidence=sample_evidence)
        return
    proteins = np.asarray(feature_names)[keep]
    labels = [display_names.get(str(protein), str(protein)) for protein in proteins]
    filtered_values = [array[:, keep] for array in arrays]
    features = pd.DataFrame(np.asarray(X_sample)[:, keep], columns=labels)
    bars = filtered_values if isinstance(plot_values, list) else filtered_values[0]
    publish_official_shap_plots(f"{prefix}_{model_name}", filtered_values[-1], bars, features, proteins, labels, plot_seed,
                               output_scope=scope,
                               explanation_cohort=(arrays, X_sample, feature_names) if scope else None,
                               explainer_evidence=explainer_evidence, sample_evidence=sample_evidence)


def _take_row_positions(values, positions):
    """Select positional rows without treating DataFrame positions as column labels."""
    return values.iloc[positions] if isinstance(values, pd.DataFrame) else values[positions]


def _configured_positive_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)
    return value if value > 0 else int(default)


def _vae_shap_configuration(n_samples: int, n_features: int, model_name: str = "vae") -> dict[str, int]:
    background_size = min(
        _configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE", VAE_SHAP_DEFAULT_BACKGROUND_SIZE),
        n_samples,
    )
    explanation_size = min(VAE_SHAP_EXPLANATION_COHORT_SIZE, n_samples)
    cycles = MLPVAE_SHAP_PERMUTATION_CYCLES if model_name == "vaemlp" else VAE_SHAP_PERMUTATION_CYCLES
    return {
        "explanation_size": explanation_size,
        "background_size": background_size,
        "permutation_cycles": cycles,
        "max_evals": cycles * (2 * n_features + 1),
        "batch_size": _configured_positive_int("BIOMARKERML_BATCH_SIZE", VAE_SHAP_DEFAULT_BATCH_SIZE),
    }


def _compute_vae_permutation_shap(
    final_estimator,
    X_model,
    y,
    configuration: dict[str, int] | None = None,
    *,
    model_name: str = "vae",
):
    """Compute genuine bounded permutation SHAP for the fitted VAE-family predictor."""
    import shap
    from core.shap_plotting import (
        fixed_latent_shap_prediction, shap_explainer_evidence, verify_shap_additivity, verify_shap_sample_axis,
    )

    n_samples, n_features = X_model.shape
    config = dict(_vae_shap_configuration(n_samples, n_features, model_name) if configuration is None else configuration)
    rng = np.random.RandomState(DEFAULT_RANDOM_STATE)
    sample_positions = _representative_row_positions(y, n_samples, config["explanation_size"], rng)
    background_positions = _representative_row_positions(y, n_samples, config["background_size"], rng)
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

    def _vae_predict_proba(values):
        # SHAP keeps DataFrame metadata; the Torch wrapper consumes its numerical matrix.
        matrix = np.asarray(values)
        stats["callback_invocations"] += 1
        stats["prediction_rows"] += int(matrix.shape[0])
        if model_name == "vae":
            return fixed_latent_shap_prediction(final_estimator, matrix, seed=DEFAULT_RANDOM_STATE, classification=True)
        return final_estimator.predict_proba(
            matrix,
            inference_batch_size=stats["batch_size"] if model_name == "vaemlp" else None,
        )

    explainer = shap.PermutationExplainer(
        _vae_predict_proba,
        background,
        seed=DEFAULT_RANDOM_STATE,
    )
    explanation = explainer(
        sample,
        max_evals=stats["max_evals"],
        batch_size=stats["batch_size"],
        silent=True,
    )
    verify_shap_sample_axis(explanation, sample)
    outputs = _vae_predict_proba(sample)
    values = np.asarray(explanation.values)
    if values.shape != (len(sample), n_features, outputs.shape[1]):
        raise ValueError("Neural classification SHAP output axes disagree with predict_proba.")
    verify_shap_additivity(list(np.moveaxis(values, -1, 0)), explanation.base_values, outputs,
                           sample_bases=True, context=model_name)
    stats["explainer_evidence"] = shap_explainer_evidence(explainer, "permutation", explanation.base_values,
                                                        outputs, sample_bases=True, requested_background=background,
                                                        background_positions=background_positions)
    return explanation.values, sample, background, stats, explanation


def _compute_importance(model_name: str, final_estimator, X_model: np.ndarray, class_names: list[str], y=None, *,
                        trace=None, fitted_frame=None, sampling_seed=DEFAULT_RANDOM_STATE,
                        explainer_seed=DEFAULT_RANDOM_STATE):
    from core.shap_plotting import call_shap_permutation, shap_explainer_evidence, verify_shap_additivity, verify_shap_sample_axis
    from core.shap_plotting import record_shap_sampling, representative_shap_positions, verified_binary_log_odds

    n_features = X_model.shape[1]
    fitted_frame = X_model if fitted_frame is None else fitted_frame
    if len(fitted_frame) != len(X_model):
        raise ValueError("SHAP fitted and transformed sample axes differ.")
    bases = output = explainer_evidence = None
    background = background_positions = None
    sample_bases = False
    try:
        import shap

        if model_name in {"vae", "vaemlp"}:
            values, sample, _, stats, _ = _compute_vae_permutation_shap(final_estimator, X_model, y, model_name=model_name)
            explainer_evidence = stats["explainer_evidence"]
            sample_positions = stats["sample_positions"]
            log_shap_diagnostic(
                "explainer=permutation VAE-family SHAP: cohort={}, background={}, features={}, cycles={}, max_evals={}, callback_rows={}.".format(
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
            sample_positions = representative_shap_positions(fitted_frame, y, 120, _representative_row_positions, rng)
            sample = _take_row_positions(X_model, sample_positions)
            background_limit = None
            if model_name in TREE_MODELS:
                kind = "tree_path_dependent"
                explainer = shap.TreeExplainer(final_estimator, model_output="raw")
                if model_name == "lightgbm" and len(class_names) == 2:
                    with shap_library_notice("binary_lightgbm"):
                        values = explainer.shap_values(sample)
                else:
                    values = explainer.shap_values(sample)
                bases = explainer.expected_value
                if model_name == "random_forest":
                    output = final_estimator.predict_proba(sample)
                elif model_name == "xgboost":
                    output = final_estimator.predict(sample, output_margin=True)
                else:
                    output = final_estimator.predict(sample, raw_score=True)
            elif model_name in LINEAR_MODELS:
                kind = "linear"
                background_limit = 100
                background_positions = representative_shap_positions(fitted_frame, y, background_limit,
                                                                      _representative_row_positions, rng)
                background = _take_row_positions(X_model, background_positions)
                # Avoid float32 rounding in the masker's feature means and
                # subtraction when the fitted decision function uses float64.
                masker = shap.maskers.Independent(background.astype(np.float64, copy=False), max_samples=background_limit)
                explainer = shap.LinearExplainer(final_estimator, masker)
                values = explainer.shap_values(sample.astype(np.float64, copy=False))
                bases, output = explainer.expected_value, final_estimator.decision_function(sample)
            else:
                kind = "permutation"
                background_limit = 30
                background_positions = representative_shap_positions(fitted_frame, y, background_limit,
                                                                      _representative_row_positions, rng)
                background = _take_row_positions(X_model, background_positions)
                names = list(sample.columns) if isinstance(sample, pd.DataFrame) else None

                def predict_proba(values):
                    prepared = prediction_input_with_feature_names(values, names, final_estimator) if names is not None else values
                    return final_estimator.predict_proba(prepared)

                explainer = shap.PermutationExplainer(predict_proba, background, seed=explainer_seed)
                max_evals = max(2 * n_features + 1, 20)
                log_shap_diagnostic(f"explainer=permutation cohort={len(sample)} background={len(background)} "
                                    f"features={n_features} max_evals={max_evals}")
                values = call_shap_permutation(explainer, sample, max_evals=max_evals)
                verify_shap_sample_axis(values, sample)
                bases, output = values.base_values, predict_proba(sample)
                sample_bases = True
    except (ImportError, NotImplementedError) as exc:
        print(f"SHAP explainer fallback for {model_name}: {exc}")
        print(f"Official SHAP plots skipped for {model_name}; estimator importance will be used for publication bar plots.")
        importance, source_type = estimator_importance_with_source(final_estimator, n_features)
        importance = np.abs(importance)
        return {"Model-specific importance": importance}, importance, source_type, None, None
    # Modern SHAP producer arrays use samples/features/outputs; pre-0.45
    # tree explainers returned one sample/feature matrix per output.
    feature_names = list(sample.columns) if isinstance(sample, pd.DataFrame) else None
    aligned = _class_attribution_arrays(values, n_features, class_names, layout="features_classes",
                                        feature_names=feature_names)
    if output is not None:
        if model_name == "lightgbm":
            output = _lightgbm_shap_raw_outputs(output, aligned, class_names)
        verify_shap_additivity(aligned, bases, output, sample_bases=sample_bases, context=model_name)
        explainer_evidence = shap_explainer_evidence(explainer, kind, bases, output, sample_bases=sample_bases,
                                                    requested_background=background, background_positions=background_positions)
        details, evidence_arrays = explainer_evidence
        if y is not None:
            record_shap_sampling(explainer_evidence, sample_positions, y, policy="class-proportional-v1",
                                 sample_limit=120, background_limit=background_limit, seed=sampling_seed,
                                 classes=getattr(final_estimator, "classes_", np.unique(y)))
        decision = verified_binary_log_odds(final_estimator, sample, output, len(aligned))
        if decision is not None:
            details["binary_log_odds"], evidence_arrays["positive_class_probability"] = decision
        if kind == "permutation":
            details["explainer_seed"] = explainer_seed
        log_shap_diagnostic(f"verified explainer={kind} cohort={len(sample)} features={n_features} "
                            f"background_requested={len(background) if background is not None else 'fitted_tree_paths'} "
                            f"background_actual={details.get('background_rows', 'not_recorded')} "
                            f"background_limit={details.get('background_max_samples', 'not_applicable')}")
    if trace is not None:
        if output is None and y is not None:
            record_shap_sampling(explainer_evidence, sample_positions, y, policy="vae-class-proportional-v1",
                                 sample_limit=VAE_SHAP_EXPLANATION_COHORT_SIZE,
                                 background_limit=_configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE",
                                                                           VAE_SHAP_DEFAULT_BACKGROUND_SIZE), seed=DEFAULT_RANDOM_STATE,
                                 classes=getattr(final_estimator, "classes_", np.unique(y)))
        if output is None:
            explainer_evidence[0]["explainer_seed"] = DEFAULT_RANDOM_STATE
        trace["explainer_evidence"] = explainer_evidence
        trace["sample_positions"] = sample_positions
    class_means, global_mean = _mean_abs_from_shap_values(aligned, n_features, class_names, n_samples=len(sample))
    return class_means, global_mean, "shap", aligned, sample


def _write_shap_outputs(prefix: str, model_name: str, feature_names: list[str], class_means: dict[str, np.ndarray], global_mean: np.ndarray, source: str, importance_source: str, top_n: int, feature_roles: dict[str, str] | None = None) -> pd.DataFrame:
    assert_protein_level_features(feature_names, f"{model_name} SHAP")
    is_true_shap = str(importance_source).casefold() == "shap"
    values = np.asarray(global_mean, dtype=float)
    df = pd.DataFrame({
        "Feature": feature_names,
        "ImportanceValue": values,
        "ImportanceType": "SHAP" if is_true_shap else str(importance_source),
        "IsTrueSHAP": is_true_shap,
        "AttributionScale": _classification_shap_scale(model_name) if is_true_shap else "",
        "MeanAbsSHAP": values if is_true_shap else np.nan,
        "Model": model_name,
        "Task": "classification",
        "FeatureSource": source,
        "Fold": "Full",
        "ClassName": "Global",
        "Importance_Source": importance_source,
    }).sort_values("ImportanceValue", ascending=False).reset_index(drop=True)
    df["FeatureRole"] = df["Feature"].map(feature_roles or {}).fillna("BIOMARKER")
    df.insert(df.columns.get_loc("Importance_Source"), "IsProteinLevel", df["FeatureRole"].eq("BIOMARKER"))
    df.to_csv(f"{prefix}_{model_name}_shap_values.csv", index=False)
    top = df.loc[df["FeatureRole"] == "BIOMARKER"].head(min(top_n, len(df))).copy()
    top.insert(1, "Rank", np.arange(1, len(top) + 1))
    top.to_csv(f"{prefix}_{model_name}_top_shap_biomarkers.csv", index=False)
    return df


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


def _plot_radar(prefix: str, model_name: str, shap_df: pd.DataFrame, top_n: int) -> None:
    plot_df = shap_df.head(min(top_n, 12)).copy()
    if plot_df.empty:
        return
    labels = plot_df["Feature"].astype(str).tolist()
    value_column = "ImportanceValue" if "ImportanceValue" in plot_df.columns else "MeanAbsSHAP"
    true_shap = bool(plot_df.get("IsTrueSHAP", pd.Series(False, index=plot_df.index)).fillna(False).all())
    values = plot_df[value_column].to_numpy(dtype=float)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values = np.concatenate([values, values[:1]])
    angles = angles + angles[:1]
    fig, ax = plt.subplots(figsize=(7.0, 6.2), subplot_kw={"polar": True})
    ax.plot(angles, values, lw=2, color="#4C78A8")
    ax.fill(angles, values, color="#4C78A8", alpha=0.22)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(f"{model_name.replace('_', ' ').title()} {'SHAP' if true_shap else 'Importance'} Radar")
    plt.tight_layout()
    plt.savefig(f"{prefix}_{model_name}_shap_radar.png")
    plt.close(fig)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("_")
    return cleaned or "class"


def _class_figure_keys(class_names: list[str]) -> dict[str, str]:
    keys = {label: _safe_name(label) for label in class_names}
    if len(set(key.casefold() for key in keys.values())) != len(keys):
        return {label: f"class_{index + 1}" for index, label in enumerate(class_names)}
    return keys


def _direction(value: float) -> str:
    if value > 1e-12:
        return "Positive"
    if value < -1e-12:
        return "Negative"
    return "Neutral"


def _global_shap_rank_lookup(prefix: str, model_name: str) -> dict[str, dict[str, float]]:
    path = Path(f"{prefix}_{model_name}_shap_values.csv")
    if not path.exists():
        return {}
    from core.data_contracts import read_protein_evidence

    df = read_protein_evidence(path)
    if not {"Feature", "MeanAbsSHAP"}.issubset(df):
        raise ValueError(f"Missing global SHAP rank evidence: {path}")
    assert_protein_level_features(df["Feature"].tolist(), "Global SHAP rank")
    global_df = df[["Feature", "MeanAbsSHAP"]].copy()
    global_df["Feature"] = global_df["Feature"].astype(str)
    global_df["GlobalRank"] = np.arange(1, len(global_df) + 1)
    global_df = global_df.rename(columns={"MeanAbsSHAP": "GlobalMeanAbsSHAP"})
    return global_df.set_index("Feature")[["GlobalRank", "GlobalMeanAbsSHAP"]].to_dict("index")


def _write_per_class_shap_outputs(
    prefix: str,
    model_name: str,
    feature_names: list[str],
    class_names: list[str],
    raw_values,
    source: str,
    importance_source: str,
    top_n: int,
    display_names: dict[str, str],
    *,
    confirmed_gene_symbols: set[str] | None = None,
    gene_symbols: dict[str, str] | None = None,
    species: int = 9606,
    feature_roles: dict[str, str] | None = None,
) -> None:
    class_arrays = _signed_class_arrays_from_shap_values(raw_values, len(feature_names), class_names)
    if not class_arrays:
        print(f"Per-class SHAP skipped for {model_name}: class-specific SHAP values were unavailable.")
        return

    global_lookup = _global_shap_rank_lookup(prefix, model_name)
    rows = []
    for class_name, values in class_arrays:
        mean_shap = np.mean(values, axis=0)
        mean_abs = np.mean(np.abs(values), axis=0)
        order = np.argsort(-mean_abs)
        ranks = np.empty(len(order), dtype=int)
        ranks[order] = np.arange(1, len(order) + 1)
        for feature, signed_value, abs_value, rank in zip(feature_names, mean_shap, mean_abs, ranks):
            global_info = global_lookup.get(str(feature), {})
            rows.append(
                {
                    "Feature": feature,
                    "GlobalRank": global_info.get("GlobalRank", pd.NA),
                    "GlobalMeanAbsSHAP": global_info.get("GlobalMeanAbsSHAP", np.nan),
                    "ClassName": class_name,
                    "RankWithinClass": int(rank),
                    "MeanSHAP": float(signed_value),
                    "MeanAbsSHAP": float(abs_value),
                    "Direction": _direction(float(signed_value)),
                    "ImportanceSource": importance_source,
                    "FeatureSource": source,
                    "AttributionScale": _classification_shap_scale(model_name),
                }
            )
    columns = [
        "Feature",
        "GlobalRank",
        "GlobalMeanAbsSHAP",
        "ClassName",
        "RankWithinClass",
        "MeanSHAP",
        "MeanAbsSHAP",
        "Direction",
        "ImportanceSource",
        "FeatureSource",
        "AttributionScale",
    ]
    df = pd.DataFrame(rows)[columns]
    if feature_roles is not None:
        df["FeatureRole"] = df["Feature"].map(feature_roles).fillna("BIOMARKER")
    df = df.sort_values(["ClassName", "RankWithinClass"]).reset_index(drop=True)
    figure_keys = _class_figure_keys(class_names)
    df["ClassFigureKey"] = df["ClassName"].map(figure_keys)
    df["DisplayFeature"] = df["Feature"].astype(str).map(
        lambda feature: display_names.get(feature, feature)
    )
    mapped = df["Feature"].astype(str).isin(confirmed_gene_symbols or set())
    df["GeneSymbol"] = (df["Feature"].map(gene_symbols).fillna("") if gene_symbols is not None
                        else df["DisplayFeature"].where(mapped, ""))
    df["GeneSymbolSpecies"] = pd.Series(species, index=df.index, dtype="Int64").where(mapped)
    df.to_csv(f"{prefix}_{model_name}_per_class_shap.csv", index=False)

    for class_name, _ in class_arrays:
        class_df = df[df["ClassName"] == class_name].sort_values("RankWithinClass")
        plot_average_shap_per_class(
            class_df,
            class_name,
            f"{prefix}_{model_name}_per_class_shap_{figure_keys[class_name]}.png",
            top_n=top_n,
        )


def _publication_display_map(
    shap_df: pd.DataFrame,
    feature_names: list[str],
    class_names: list[str],
    raw_values,
    top_n: int,
    *,
    species: int,
    offline: bool,
    evidence: dict | None = None,
    prefix: str | None = None,
) -> dict[str, str]:
    biomarkers = (set(shap_df.loc[shap_df["FeatureRole"].eq("BIOMARKER"), "Feature"].astype(str))
                  if "FeatureRole" in shap_df else set(map(str, feature_names)))
    candidates = (
        shap_df.loc[meaningful_display_mask(shap_df["ImportanceValue"] if "ImportanceValue" in shap_df.columns else shap_df["MeanAbsSHAP"])]
        .head(max(20, int(top_n)))["Feature"]
        .astype(str)
        .tolist()
    )
    if raw_values is not None:
        for _, values in _signed_class_arrays_from_shap_values(raw_values, len(feature_names), class_names):
            mean_abs = np.mean(np.abs(values), axis=0)
            valid = np.flatnonzero(meaningful_display_mask(mean_abs))
            ranked = valid[np.argsort(-mean_abs[valid])[: max(20, int(top_n))]]
            candidates.extend(str(feature_names[index]) for index in ranked)
    candidates = [feature for feature in candidates if feature in biomarkers]
    annotations = None
    if prefix and Path.cwd().name == "classification_shap":
        from engines.report.publication_export import _localized_annotation_evidence

        annotations = _localized_annotation_evidence(Path.cwd().parent, prefix, species)
    return publication_gene_symbol_map(
        candidates,
        species=species,
        offline=offline,
        annotations=annotations,
        evidence=evidence,
    )


def process_model(
    prefix: str,
    model_name: str,
    top_n: int,
    *,
    species: int = 9606,
    offline: bool = False,
    plot_seed: int = DEFAULT_RANDOM_STATE,
    task_seed: int = DEFAULT_RANDOM_STATE,
) -> None:
    model_name = _resolve_model_name(model_name)
    artifact = _load_artifact(prefix, model_name)
    if artifact is None:
        return
    model, X, y, encoder = artifact
    X_model, feature_names, final_estimator, source = _prepare_features(model, X)
    class_names = _class_names(encoder, final_estimator, len(np.unique(y)))
    if not np.isin(y, final_estimator.classes_).all():
        raise ValueError(f"{model_name}: paired training labels do not match the fitted class axis.")
    trace = {}
    class_means, global_mean, importance_source, raw_values, shap_sample = _compute_importance(
        model_name, final_estimator, X_model, class_names, y=y, trace=trace, fitted_frame=X,
        sampling_seed=task_seed, explainer_seed=task_seed,
    )
    preprocessor = model.named_steps.get("preprocessor") if isinstance(model, Pipeline) else None
    feature_roles = preprocessor.feature_roles_out_ if preprocessor is not None else X.attrs.get("biomarkerml_feature_roles")
    from core.shap_plotting import shap_artifact_transaction, shap_sample_evidence

    if importance_source == "shap":
        trace["sample_evidence"] = shap_sample_evidence(X, trace["sample_positions"])

    with shap_artifact_transaction(prefix, model_name) as staged_prefix:
        _publish_classification_result(
            prefix, staged_prefix, model_name, feature_names, class_names, class_means, global_mean,
            raw_values, shap_sample, source, importance_source, feature_roles, top_n, species, offline,
            plot_seed, trace,
        )
    print(f"Finished SHAP for {model_name}")
    log_shap_diagnostic(f"published model_key={model_name} importance_source={importance_source}")


def _publish_classification_result(
    prefix, staged_prefix, model_name, feature_names, class_names, class_means, global_mean, raw_values,
    shap_sample, source, importance_source, feature_roles, top_n, species, offline, plot_seed, trace,
):
    shap_df = _write_shap_outputs(staged_prefix, model_name, feature_names, class_means, global_mean,
                                  source, importance_source, top_n, feature_roles)
    annotation_evidence = {}
    display_names = _publication_display_map(
        shap_df,
        feature_names,
        class_names,
        raw_values,
        top_n,
        species=species,
        offline=offline,
        evidence=annotation_evidence,
        prefix=prefix,
    )
    write_shap_annotation_evidence(staged_prefix, model_name, annotation_evidence)
    if importance_source == "shap":
        confirmed = annotation_evidence.get("annotation_table")
        _write_per_class_shap_outputs(
            staged_prefix,
            model_name,
            feature_names,
            class_names,
            raw_values,
            source,
            importance_source,
            top_n,
            display_names,
            confirmed_gene_symbols=set(annotation_evidence.get("mapped_identifiers", [])),
            gene_symbols=confirmed.set_index("Protein")["GeneSymbol"].to_dict() if confirmed is not None else None,
            species=species,
            feature_roles=feature_roles,
        )
        _save_official_shap_plots(staged_prefix, model_name, raw_values, shap_sample, feature_names, display_names,
                                  plot_seed=plot_seed, class_names=class_names, explainer_evidence=trace["explainer_evidence"],
                                  sample_evidence=trace["sample_evidence"],
                                  feature_roles=shap_df.set_index("Feature")["FeatureRole"].to_dict())
    _plot_bar(staged_prefix, model_name, shap_df, top_n, display_names)
    _plot_radar(staged_prefix, model_name, shap_df, top_n)


def main():
    from core.publication_utils import NeuralArtifactDeviceUnavailable
    from core.workflow_tasks import _record_unavailable_shap_model

    parser = argparse.ArgumentParser(description="Protein-level SHAP analysis for BiomarkerML classification models.")
    parser.add_argument("-m", "--models", nargs="+", required=True)
    parser.add_argument("--input", default=None, help="Task input directory containing fitted model artifacts.")
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("-f", "--num_features", type=int, default=20)
    parser.add_argument("--species", type=int, default=9606)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prefix = build_output_prefix(args.input, args.prefix)
    set_global_seed(args.seed)
    outdir = task_output_dir(args.outdir, "classification_shap")
    stage_task_inputs(args.input, outdir, prefix)
    with task_run_context(args.outdir, "classification_shap"), publication_annotation_run(outdir, prefix):
        for index, model in enumerate(args.models, start=1):
            print(f"SHAP model: {model} ({index}/{len(args.models)})")
            try:
                with shap_model_diagnostics(outdir, prefix, "classification", model):
                    process_model(prefix, model, args.num_features, species=args.species, offline=args.offline,
                                  plot_seed=args.seed, task_seed=args.seed)
            except NeuralArtifactDeviceUnavailable as exc:
                _record_unavailable_shap_model(outdir, prefix, model, _resolve_model_name(model), exc,
                                               reason="fitted device unavailable", task="classification",
                                               task_seed=args.seed, top_n=args.num_features)
        from engines.reliability.biomarker_reliability import run_publication_biomarker_analysis
        run_publication_biomarker_analysis(prefix, task="classification")


if __name__ == "__main__":
    main()
