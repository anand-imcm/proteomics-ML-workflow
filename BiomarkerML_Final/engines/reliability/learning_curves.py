from __future__ import annotations

import argparse
import glob
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.metrics import accuracy_score, check_scoring, log_loss
from sklearn.model_selection import KFold, StratifiedKFold, learning_curve, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from core.classification_metrics import validate_class_probabilities
from core.data_contracts import raw_role_preprocessor
from core.preprocessing_cache import scoped_preprocessing
from core.sample_feasibility import (
    RegressionLossOutOfRange,
    SampleAwareCalibratedClassifierCV,
    StructuralInfeasibility,
    classification_validation_split,
    clone_for_mlp_epochs,
    regression_oof_scores,
    summarize_fold_metric,
)

from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    build_output_prefix,
    configure_publication_plots,
    plot_learning_progression,
    plot_training_size_curve,
    prediction_input_with_feature_names,
    set_global_seed,
    stage_task_inputs,
    task_output_dir,
    task_run_context,
    write_learning_progression,
    write_training_history,
    validate_reload_input,
)

configure_publication_plots()


CLASSIFICATION_MODEL_FILES = {
    "random_forest": "random_forest",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "svm": "svm",
    "logistic_regression": "logistic_regression",
    "knn": "knn",
    "neural_network": "neural_network",
    "plsda": "plsda",
    "gaussiannb": "gaussiannb",
}

NATIVE_NEURAL_DIAGNOSTICS = {
    "classification": {"vae": "vae", "vaemlp": "vaemlp", "mlpvae": "vaemlp", "mlp_in_vae": "vaemlp"},
    "regression": {"vae_reg": "vae_reg", "vae_mlp_reg": "vae_reg",
                   "vaemlp_reg": "vaemlp_reg", "mlpvae_reg": "vaemlp_reg", "mlp_in_vae_reg": "vaemlp_reg"},
}


def _native_neural_diagnostic_tables(prefix, key):
    """Reuse produced phase/size evidence without loading or refitting a neural estimator."""
    stem = f"{prefix}_{key}"
    outputs = {}
    for name in ("learning", "training_size"):
        table_path = Path(f"{stem}_{name}_curve.csv")
        status_path = Path(f"{stem}_{'learning_curve' if name == 'learning' else name}_status.csv")
        if status_path.is_file():
            status = pd.read_csv(status_path, keep_default_na=False)
            if len(status) != 1 or not {"Status", "Reason"}.issubset(status):
                raise ValueError(f"Invalid native neural diagnostic status: {status_path}")
            tag = status["Status"].iat[0]
            if tag in {"structurally_unavailable", "unavailable"}:
                if table_path.exists() or not status["Reason"].iat[0].strip():
                    raise ValueError(f"Unavailable native neural diagnostic conflicts with its evidence: {status_path}")
                continue
            if tag not in {"available", "single_point"} or not table_path.is_file():
                raise ValueError(f"Missing or invalid declared native neural diagnostic: {status_path}")
        if not table_path.is_file():
            continue
        table = pd.read_csv(table_path, float_precision="round_trip")
        required = (["ProgressionStep", "ProgressionValue", "ProgressionLabel", "DiagnosticType",
                     "TrainingLoss", "ValidationLoss"] if name == "learning"
                    else ["TrainingFraction", "TrainingSamples", "TrainingScore", "ValidationScore", "Metric"])
        if table.empty or not set(required).issubset(table):
            raise ValueError(f"Invalid native neural diagnostic schema: {table_path}")
        numeric = (["ProgressionStep", "ProgressionValue", "TrainingLoss", "ValidationLoss"] if name == "learning"
                   else ["TrainingFraction", "TrainingSamples", "TrainingScore", "ValidationScore"])
        values = table[numeric].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
        if (np.isinf(values).any() or not np.isfinite(values[:, :2]).all()
                or (name == "learning" and not np.isfinite(values).all())):
            raise ValueError(f"Invalid native neural diagnostic values: {table_path}")
        if name == "training_size" and (
            np.any((values[:, 0] <= 0) | (values[:, 0] > 1) | (values[:, 1] < 1))
            or not np.equal(values[:, 1], np.floor(values[:, 1])).all() or table["Metric"].nunique(dropna=False) != 1
            or table["Metric"].isna().any()
        ):
            raise ValueError(f"Invalid native neural training-size scope: {table_path}")
        if name == "learning" and "Phase" in table:
            identity = ["Phase", "PhaseEpoch", *(["Fold"] if "Fold" in table else [])]
            if not set(identity).issubset(table) or table[identity].isna().any().any():
                raise ValueError(f"Invalid neural diagnostic phase identities: {table_path}")
            if table.duplicated(identity).any():
                if "Fold" in table:
                    raise ValueError(f"Duplicate neural diagnostic fold/phase identities: {table_path}")
                continue  # Historical concatenation does not identify individual trajectories.
        elif name == "learning" and table["ProgressionStep"].duplicated().any():
            raise ValueError(f"Duplicate native neural progression steps: {table_path}")
        outputs[name] = table.assign(Model=key)
    return outputs


def _validate_training_data(X, y, context: str):
    if X is None:
        raise ValueError(f"{context}: X_train is required for the training-size diagnostic.")
    if y is None:
        raise ValueError(f"{context}: y_train is required for the training-size diagnostic.")

    X_use = X if isinstance(X, pd.DataFrame) else np.asarray(X)
    y_use = np.asarray(y)
    if getattr(X_use, "ndim", None) != 2:
        raise ValueError(f"{context}: X_train must be a two-dimensional feature matrix.")
    if y_use.ndim == 2 and y_use.shape[1] == 1:
        y_use = y_use.reshape(-1)
    if y_use.ndim != 1:
        raise ValueError(f"{context}: y_train must be a one-dimensional target vector.")
    if X_use.shape[0] != y_use.shape[0]:
        raise ValueError(
            f"{context}: X_train and y_train contain different sample counts "
            f"({X_use.shape[0]} and {y_use.shape[0]})."
        )
    if X_use.shape[0] == 0:
        raise ValueError(f"{context}: training data cannot be empty.")
    return X_use, y_use


def _load_classification_artifact(prefix: str, model: str):
    from core.data_contracts import require_declared_fitted_evidence, verify_fitted_artifacts

    manifest = f"{prefix}_{model}_manifest.json"
    model_path = f"{prefix}_{model}_model.pkl"
    data_path = f"{prefix}_{model}_data.pkl"
    if require_declared_fitted_evidence(manifest, "classification", model, (model_path, data_path)):
        return None
    has_model, has_data = os.path.isfile(model_path), os.path.isfile(data_path)
    if not has_model and not has_data:
        return None
    if not has_model or not has_data:
        missing = data_path if has_model else model_path
        raise ValueError(f"Missing paired classification training artifact: {missing}")
    verify_fitted_artifacts(manifest, "classification", model, [model_path, data_path])
    data = joblib.load(data_path)
    if not isinstance(data, tuple) or len(data) < 2:
        raise ValueError(f"Invalid paired classification training artifact: {data_path}")
    X_use, y_use = _validate_training_data(data[0], data[1], f"{model} classification artifact")
    estimator = joblib.load(model_path)
    validate_reload_input(X_use, y_use, estimator, data_path)
    from engines.classification.Step4_Classification_SHAP import _class_names

    fitted = getattr(estimator, "classes_", None)
    _class_names(data[2] if len(data) >= 3 else None, estimator, len(np.unique(y_use)))
    if not np.isin(y_use, fitted).all():
        raise ValueError(f"{model}: paired training labels do not match the fitted class axis: {data_path}")
    return estimator, X_use, y_use


def _load_regression_artifact(prefix: str, model: str):
    from core.data_contracts import read_identity_csv, require_declared_fitted_evidence, verify_fitted_artifacts

    manifest = f"{prefix}_{model}_manifest.json"
    model_path = f"{prefix}_{model}_best_model.pkl"
    data_path = f"{prefix}_{model}_data.pkl"
    if require_declared_fitted_evidence(manifest, "regression", model, (model_path,), optional=(data_path,)):
        return None
    if os.path.exists(model_path) and os.path.exists(data_path):
        verify_fitted_artifacts(manifest, "regression", model, [model_path, data_path])
        data = joblib.load(data_path)
        if not isinstance(data, tuple) or len(data) < 2:
            raise ValueError(f"Invalid paired regression training artifact: {data_path}")
        X_use, y_use = _validate_training_data(data[0], data[1], f"{model} regression artifact")
        estimator = joblib.load(model_path)
        validate_reload_input(X_use, y_use, estimator, data_path, regression=True)
        return estimator, X_use, y_use
    x_path = f"{prefix}_{model}_X.npy"
    feature_path = f"{prefix}_{model}_feature_names.npy"
    present = [os.path.isfile(p) for p in (model_path, x_path, feature_path, data_path)]
    if not present[0]:
        require_declared_fitted_evidence(manifest, "regression", model, (model_path, data_path))
        if not any(present):
            return None
    if present[-1] or not all(present[:3]):
        raise ValueError(f"{model}: incomplete paired regression training artifacts.")
    transformed_path = f"{prefix}_{model}_transformed_features.csv"
    if not os.path.exists(transformed_path):
        raise ValueError(f"{model}: legacy training targets cannot be aligned; "
                         "the OOF y_true array is not in training-row order.")
    verify_fitted_artifacts(manifest, "regression", model, [model_path, x_path, feature_path, transformed_path])
    estimator = joblib.load(model_path)
    X = np.load(x_path, allow_pickle=True)  # Historical raw arrays may include categorical covariates.
    features = np.load(feature_path, allow_pickle=True)
    X_df = pd.DataFrame(X, columns=features.astype(str))
    table = read_identity_csv(transformed_path, (), float_precision="round_trip")
    if "Label" not in table:
        raise ValueError(f"{model}: missing historical training target in '{transformed_path}'.")
    y = table.pop("Label").to_numpy()
    X_use, y_use = _validate_training_data(X_df, y, f"{model} regression artifact")
    validate_reload_input(X_use, y_use, estimator, transformed_path, regression=True)
    from engines.regression.Step3_Regression_SHAP import _prepare_features

    fitted_values, fitted_names, _, _ = _prepare_features(estimator, X_use)
    fitted_values = np.asarray(fitted_values, dtype=float)
    stored_values = table.to_numpy(dtype=float)
    if (fitted_names != table.columns.tolist() or fitted_values.shape != stored_values.shape
            or not np.isfinite(fitted_values).all() or not np.isfinite(stored_values).all()
            or not np.allclose(fitted_values, stored_values, rtol=1e-12, atol=1e-12)
            or table.duplicated().any()):
        raise ValueError(f"{model}: legacy training targets cannot be uniquely aligned to fitted rows in '{transformed_path}'.")
    return estimator, X_use, y_use


class _UnavailableMSE(RegressionLossOutOfRange):
    """Finite observations, but no float64 representation for their MSE."""


def _diagnostic_mse(y, predictions):
    predicted = np.asarray(predictions)
    if predicted.ndim == 2 and predicted.shape[1] == 1:
        predicted = predicted[:, 0]
    value = regression_oof_scores(y, predicted, include_mse=True)["MSE"]
    if np.isnan(value):
        raise _UnavailableMSE("Diagnostic MSE is outside float64 range.")
    return value


def _negative_regression_mse(model, X, y):
    return -_diagnostic_mse(y, model.predict(_prediction_input_for_estimator(model, X)))


def _compute_curve(estimator, X, y, task: str):
    if estimator is None:
        raise ValueError("Training-size diagnostic: estimator is required.")
    X, y = _validate_training_data(X, y, "Training-size diagnostic")
    preprocessor = raw_role_preprocessor(estimator)
    if preprocessor is not None:
        preprocessor._validate_frame(X, fitting=False)
    if len(y) < 2:
        raise StructuralInfeasibility("Training-size diagnostic requires at least two samples for cross-validation.")
    scoring_errors = []
    partial = False
    if task == "classification":
        _, class_counts = np.unique(y, return_counts=True)
        if len(class_counts) < 2 or class_counts.min() < 2:
            raise StructuralInfeasibility("Training-size diagnostic requires at least two observations per class.")
        cv_splits = min(5, int(class_counts.min()))
        X, y = _interleave_classification_rows(X, y)
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
        if hasattr(estimator, "predict_proba"):
            def checked_log_loss(model, X_fold, y_fold):
                try:
                    return _negative_classification_log_loss(model, X_fold, y_fold)
                except ValueError as exc:
                    scoring_errors.append(exc)
                    return float("nan")

            scoring = checked_log_loss
        else:
            scoring = "accuracy"
        try:
            sizes = _classification_train_sizes(cv, X, y, estimator)
        except StructuralInfeasibility:
            partial = True
            sizes = np.linspace(0.3, 1.0, 5)
    else:
        cv = KFold(n_splits=min(5, len(y)), shuffle=True, random_state=DEFAULT_RANDOM_STATE)
        scoring = _negative_regression_mse
        sizes = np.linspace(0.3, 1.0, 5)
        final_estimator = _final_pipeline_estimator(estimator)
        minimum = max(1, int(getattr(final_estimator, "n_neighbors", 1)))
        if isinstance(final_estimator, PLSRegression):
            minimum = max(minimum, int(final_estimator.n_components))
        maximum = min(len(train) for train, _ in cv.split(X, y))
        partial = minimum > maximum
        if not partial and int(sizes[0] * maximum) < minimum:
            sizes = np.unique(np.rint(np.linspace(minimum, maximum, 5)).astype(int))
    splits = list(cv.split(X, y))
    if partial or isinstance(_final_pipeline_estimator(estimator), PLSRegression):
        return _partial_training_size_curve(estimator, X, y, task, splits, sizes, scoring)
    try:
        with warnings.catch_warnings():
            train_sizes, train_scores, valid_scores = learning_curve(
                _clone_for_curve(estimator),
                X,
                y,
                train_sizes=sizes,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                shuffle=task != "classification",
                random_state=DEFAULT_RANDOM_STATE,
                error_score="raise",
            )
    except (StructuralInfeasibility, RegressionLossOutOfRange):
        if scoring_errors:
            raise RuntimeError(f"Training-size diagnostic scoring failed: {scoring_errors[0]}") from scoring_errors[0]
        return _partial_training_size_curve(estimator, X, y, task, splits, sizes, scoring)
    except Exception as exc:
        raise RuntimeError(f"Training-size diagnostic fitting failed: {exc}") from exc
    if scoring_errors:
        raise RuntimeError(f"Training-size diagnostic scoring failed: {scoring_errors[0]}") from scoring_errors[0]
    if not np.isfinite(train_scores).all() or not np.isfinite(valid_scores).all():
        raise RuntimeError("Training-size diagnostic contains incomplete or non-finite fold scores.")
    if task == "regression":
        train_loss = [-summarize_fold_metric(row)[0] for row in train_scores]
        valid_loss = [-summarize_fold_metric(row)[0] for row in valid_scores]
    elif scoring != "accuracy":
        train_loss = -np.mean(train_scores, axis=1)
        valid_loss = -np.mean(valid_scores, axis=1)
    else:
        train_loss = 1 - np.mean(train_scores, axis=1)
        valid_loss = 1 - np.mean(valid_scores, axis=1)
    return pd.DataFrame({"Training_Size": train_sizes, "Training_Score_Loss": train_loss,
                         "Validation_Score_Loss": valid_loss, "Valid_Fold_Count": len(splits),
                         "Requested_Fold_Count": len(splits),
                         "Valid_Fold_IDs": ";".join(map(str, range(1, len(splits) + 1)))})


def _partial_training_size_curve(estimator, X, y, task, splits, sizes, scoring):
    scorer = check_scoring(estimator, scoring=_negative_classification_log_loss
                           if task == "classification" and callable(scoring) else scoring)
    rng = np.random.RandomState(DEFAULT_RANDOM_STATE)
    if task == "regression":
        splits = [(rng.permutation(train), valid) for train, valid in splits]
    maximum = max(len(train) for train, _ in splits)
    if np.asarray(sizes).dtype.kind == "f":
        sizes = np.unique(np.maximum(1, (np.asarray(sizes) * maximum).astype(int)))
    classes = np.unique(y)
    terminal = _final_pipeline_estimator(estimator)
    rows = []
    range_error = None

    def subset(indices):
        return X.iloc[indices] if hasattr(X, "iloc") else X[indices]

    for size in sizes:
        train_scores, valid_scores, folds = [], [], []
        for fold, (train, valid) in enumerate(splits, 1):
            if len(train) < size or getattr(terminal, "n_neighbors", 1) > size:
                continue
            chosen = train[:size]
            X_fit, y_fit = subset(chosen), y[chosen]
            if task == "classification":
                _, counts = np.unique(y_fit, return_counts=True)
                minimum = 1
                if isinstance(terminal, SampleAwareCalibratedClassifierCV):
                    minimum = 2
                elif isinstance(terminal, CalibratedClassifierCV) and (terminal.cv is None or isinstance(terminal.cv, int)):
                    minimum = terminal.cv if terminal.cv is not None else 5
                if len(counts) != len(classes) or counts.min() < minimum:
                    continue
            model = _clone_for_curve(estimator)
            try:
                if isinstance(terminal, PLSRegression):
                    width = (clone(model[:-1]).fit_transform(X_fit, y_fit).shape[1]
                             if isinstance(model, Pipeline) and len(model.steps) > 1 else X_fit.shape[1])
                    if size < 2 or terminal.n_components > min(size, width):
                        continue
                model.fit(X_fit, y_fit)
            except RegressionLossOutOfRange as exc:
                range_error = exc
                continue
            except StructuralInfeasibility:
                continue
            try:
                train_score = float(scorer(model, X_fit, y_fit))
                valid_score = float(scorer(model, subset(valid), y[valid]))
            except _UnavailableMSE as exc:
                range_error = exc
                continue
            if not np.isfinite([train_score, valid_score]).all():
                raise RuntimeError(f"Training-size diagnostic contains non-finite scores at size {size}, fold {fold}.")
            train_scores.append(train_score)
            valid_scores.append(valid_score)
            folds.append(fold)
        if folds:
            offset = 1 if scoring == "accuracy" else 0
            rows.append({"Training_Size": int(size), "Training_Score_Loss": offset - summarize_fold_metric(train_scores)[0],
                         "Validation_Score_Loss": offset - summarize_fold_metric(valid_scores)[0],
                         "Valid_Fold_Count": len(folds), "Requested_Fold_Count": len(splits),
                         "Valid_Fold_IDs": ";".join(map(str, folds))})
    if not rows:
        if range_error is not None:
            raise range_error
        raise StructuralInfeasibility("No training-size point has a feasible diagnostic fold.")
    return pd.DataFrame(rows)


def _interleave_classification_rows(X, y):
    class_indices = [list(np.flatnonzero(y == label)) for label in np.unique(y)]
    order = []
    while any(class_indices):
        for indices in class_indices:
            if indices:
                order.append(indices.pop(0))
    if hasattr(X, "iloc"):
        X = X.iloc[order].reset_index(drop=True)
    else:
        X = np.asarray(X)[order]
    return X, np.asarray(y)[order]


def _classification_train_sizes(cv, X, y, estimator, points: int = 5) -> np.ndarray:
    classes = np.unique(y)
    split_train_indices = [train_idx for train_idx, _ in cv.split(X, y)]
    maximum = min(len(indices) for indices in split_train_indices)
    final_estimator = _final_pipeline_estimator(estimator)
    minimum = max(len(classes), int(getattr(final_estimator, "n_neighbors", 1)))
    calibration_folds = 1
    if isinstance(final_estimator, CalibratedClassifierCV):
        if final_estimator.cv is None:
            calibration_folds = 5
        elif isinstance(final_estimator.cv, int):
            calibration_folds = final_estimator.cv
    if isinstance(final_estimator, SampleAwareCalibratedClassifierCV):
        available = [min(np.unique(y[indices], return_counts=True)[1]) for indices in split_train_indices]
        if min(available) < calibration_folds:
            calibration_folds = 2
    for indices in split_train_indices:
        for size in range(len(classes), len(indices) + 1):
            _, counts = np.unique(y[indices[:size]], return_counts=True)
            if len(counts) == len(classes) and (counts >= calibration_folds).all():
                minimum = max(minimum, size)
                break
        else:
            raise StructuralInfeasibility(
                "Training-size diagnostic cannot construct a training subset with "
                f"at least {calibration_folds} observations per class."
            )
    if minimum > maximum:
        raise StructuralInfeasibility(
            f"Training-size diagnostic requires {minimum} training samples, but a fold has at most {maximum}."
        )
    sizes = np.unique(np.rint(np.linspace(minimum, maximum, points)).astype(int))
    if len(sizes) < points and maximum - minimum + 1 >= points:
        sizes = np.arange(maximum - points + 1, maximum + 1, dtype=int)
    return sizes


def _clone_for_curve(estimator):
    from core.sample_feasibility import ValidationIsolatedPipeline

    diagnostic_estimator = clone(estimator)
    if isinstance(diagnostic_estimator, ValidationIsolatedPipeline):
        return diagnostic_estimator
    if isinstance(diagnostic_estimator, Pipeline):
        final_name, final_estimator = diagnostic_estimator.steps[-1]
        if isinstance(final_estimator, (MLPClassifier, MLPRegressor)):
            diagnostic_estimator.set_params(**{f"{final_name}__early_stopping": False})
    elif isinstance(diagnostic_estimator, (MLPClassifier, MLPRegressor)):
        diagnostic_estimator.set_params(early_stopping=False)
    return diagnostic_estimator


def _plot_training_size_curve(df: pd.DataFrame, title: str, out: str) -> None:
    metric = df["Metric"].iloc[0] if "Metric" in df and "TrainingFraction" in df else "Cross-validation loss"
    plot_training_size_curve(df, title, metric, out)


def _training_size_curve_or_unavailable(estimator, X, y, task, prefix, model):
    try:
        return _compute_curve(estimator, X, y, task)
    except (StructuralInfeasibility, RegressionLossOutOfRange) as exc:
        stale = [Path(f"{prefix}_{model}_training_size_curve.{suffix}")
                 for suffix in ("csv", "png", "pdf", "tiff", "figure-formats.json")]
        stale = [path for path in stale if path.exists() or path.is_symlink()]
        if stale:
            raise RuntimeError(f"Cannot mark diagnostic unavailable while stale artifacts exist: {stale}") from exc
        status = "unavailable" if isinstance(exc, RegressionLossOutOfRange) else "structurally_unavailable"
        pd.DataFrame([{"Status": status, "Reason": str(exc)}]).to_csv(
            f"{prefix}_{model}_training_size_status.csv", index=False
        )
        warnings.warn(f"{model}: {exc}", UserWarning)
        return None


def _take_rows(X, indices):
    if hasattr(X, "iloc"):
        return X.iloc[indices]
    return np.asarray(X)[indices]


def _safe_stratify(y: np.ndarray):
    values, counts = np.unique(y, return_counts=True)
    return y if len(values) > 1 and np.min(counts) >= 2 else None


def _split_for_epoch_history(X, y, task: str):
    if len(y) < 2:
        return None
    if task == "classification":
        try:
            train_idx, valid_idx, _, _ = classification_validation_split(
                np.arange(len(y)), y, random_state=DEFAULT_RANDOM_STATE, test_fraction=0.25
            )
        except StructuralInfeasibility:
            return None
        return _take_rows(X, train_idx), _take_rows(X, valid_idx), y[train_idx], y[valid_idx]
    train_idx, valid_idx = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=DEFAULT_RANDOM_STATE)
    return _take_rows(X, train_idx), _take_rows(X, valid_idx), y[train_idx], y[valid_idx]


def _final_pipeline_estimator(estimator):
    if isinstance(estimator, Pipeline):
        if not estimator.steps:
            raise ValueError("Training-size diagnostic received an empty pipeline.")
        return estimator.steps[-1][1]
    return estimator


def _fit_preprocessing(estimator, X_train, X_valid, y_train):
    if not isinstance(estimator, Pipeline):
        return np.asarray(X_train), np.asarray(X_valid), estimator
    if len(estimator.steps) == 1:
        return np.asarray(X_train), np.asarray(X_valid), estimator.steps[-1][1]
    preprocessing = Pipeline([(name, clone(step)) for name, step in estimator.steps[:-1]])
    X_train_t = preprocessing.fit_transform(X_train, y_train)
    X_valid_t = preprocessing.transform(X_valid)
    return X_train_t, X_valid_t, estimator.steps[-1][1]


def _compute_mlp_epoch_history(estimator, X, y, task: str, max_epochs: int = 80) -> list[dict]:
    final_estimator = _final_pipeline_estimator(estimator)
    if task == "classification" and not isinstance(final_estimator, MLPClassifier):
        return []
    if task == "regression" and not isinstance(final_estimator, MLPRegressor):
        return []
    if final_estimator.solver not in {"adam", "sgd"}:
        return []

    split = _split_for_epoch_history(X, np.asarray(y), task)
    if split is None:
        return []
    X_train, X_valid, y_train, y_valid = split
    X_train_t, X_valid_t, final_estimator = _fit_preprocessing(estimator, X_train, X_valid, y_train)

    epochs = min(max_epochs, final_estimator.max_iter)
    if epochs < 1:
        raise ValueError("MLP epoch diagnostic requires a positive epoch budget.")
    model = clone_for_mlp_epochs(final_estimator, epochs)
    rows: list[dict] = []
    classes = np.unique(y_train) if task == "classification" else None
    fit_params = {"classes": classes} if classes is not None else {}

    # A diagnostic budget is not a convergence test. Each call advances one
    # epoch on the same weights and optimizer without running a new full fit.
    for epoch in range(1, epochs + 1):
        model.partial_fit(X_train_t, y_train, **fit_params)
        if classes is not None:
            if not np.array_equal(model.classes_, classes):
                raise ValueError(f"MLP epoch {epoch}: fitted classes differ from the diagnostic class axis.")
            train_raw = np.asarray(model.predict_proba(X_train_t))
            valid_raw = np.asarray(model.predict_proba(X_valid_t))
            try:
                train_probabilities = _probabilities_for_log_loss(train_raw, classes, source_dtype=train_raw.dtype)
                valid_probabilities = _probabilities_for_log_loss(valid_raw, classes, source_dtype=valid_raw.dtype)
            except ValueError as exc:
                raise ValueError(f"MLP epoch {epoch} probability validation: {exc}") from exc
            train_loss = log_loss(y_train, train_probabilities, labels=classes)
            valid_loss = log_loss(y_valid, valid_probabilities, labels=classes)
        else:
            try:
                train_loss = _diagnostic_mse(y_train, model.predict(X_train_t))
                valid_loss = _diagnostic_mse(y_valid, model.predict(X_valid_t))
            except _UnavailableMSE:
                if epoch == epochs and not rows:
                    raise
                continue
        rows.append(
            {
                "Epoch": epoch,
                "TrainingLoss": float(train_loss),
                "ValidationLoss": float(valid_loss),
                "LearningRate": float(getattr(model, "learning_rate_init", np.nan)),
                "EarlyStoppingTriggered": False,
                "BestEpoch": np.nan,
            }
        )
    if rows:
        best_epoch = min(rows, key=lambda row: row["ValidationLoss"])["Epoch"]
        for row in rows:
            row["BestEpoch"] = best_epoch
    return rows


def _write_epoch_history_if_supported(estimator, X, y, task: str, prefix: str, model: str) -> pd.DataFrame:
    rows = _compute_mlp_epoch_history(estimator, X, y, task)
    if rows:
        write_training_history(rows, prefix, model)
        learning = pd.DataFrame(rows).rename(columns={"Epoch": "ProgressionStep"})
        learning["ProgressionValue"] = learning["ProgressionStep"]
        learning["ProgressionLabel"] = "Epoch"
        learning["DiagnosticType"] = "Epoch-wise optimization"
        return learning[
            [
                "ProgressionStep",
                "ProgressionValue",
                "TrainingLoss",
                "ValidationLoss",
                "ProgressionLabel",
                "DiagnosticType",
            ]
        ]
    return pd.DataFrame()


def _progression_parameter(estimator, X_train, y_train=None) -> tuple[str, list[float | int], str] | None:
    final_estimator = _final_pipeline_estimator(estimator)
    parameter_prefix = ""
    if isinstance(estimator, Pipeline):
        parameter_prefix = f"{estimator.steps[-1][0]}__"

    # Calibrated SVC keeps the validated SVM hyperparameters on its base estimator.
    calibration_estimator = getattr(final_estimator, "estimator", None)
    if calibration_estimator is not None and hasattr(calibration_estimator, "C"):
        final_estimator = calibration_estimator
        parameter_prefix += "estimator__"

    if hasattr(final_estimator, "n_estimators"):
        selected = max(5, int(getattr(final_estimator, "n_estimators", 100) or 100))
        values = np.unique(np.rint(np.linspace(max(2, selected // 5), selected, 5)).astype(int)).tolist()
        return parameter_prefix + "n_estimators", values, "Number of estimators"
    if hasattr(final_estimator, "n_neighbors"):
        selected = max(1, int(getattr(final_estimator, "n_neighbors", 5) or 5))
        maximum = max(1, min(len(X_train) - 1, max(9, selected * 2 - 1)))
        values = np.unique(np.rint(np.linspace(1, maximum, 5)).astype(int)).tolist()
        return parameter_prefix + "n_neighbors", values, "Number of neighbors"
    if hasattr(final_estimator, "C"):
        selected = max(float(getattr(final_estimator, "C", 1.0) or 1.0), 1e-12)
        values = (selected * np.logspace(-1, 1, 5)).tolist()
        return parameter_prefix + "C", values, "Regularization parameter C"
    if hasattr(final_estimator, "var_smoothing"):
        selected = max(float(getattr(final_estimator, "var_smoothing", 1e-9) or 1e-9), 1e-15)
        values = (selected * np.logspace(-2, 2, 5)).tolist()
        return parameter_prefix + "var_smoothing", values, "Variance smoothing"
    if hasattr(final_estimator, "n_components"):
        selected = max(1, int(getattr(final_estimator, "n_components", 2) or 2))
        width = np.asarray(X_train).shape[1]
        if isinstance(estimator, Pipeline) and len(estimator.steps) > 1 and y_train is not None:
            width = clone(estimator[:-1]).fit_transform(X_train, y_train).shape[1]
        maximum = min(width, len(X_train) - 1, max(5, selected * 2))
        if maximum < 1:
            raise StructuralInfeasibility("No feasible PLS dimension for the diagnostic training subset.")
        values = np.unique(np.rint(np.linspace(1, maximum, min(5, maximum))).astype(int)).tolist()
        return parameter_prefix + "n_components", values, "Number of components"
    return None


def _prediction_input_for_estimator(model, X):
    preprocessor = raw_role_preprocessor(model)
    if preprocessor is not None:
        # Only the raw named boundary permits reordering; encoded/selected columns
        # belong to the terminal estimator, not to this scoring input.
        return preprocessor._validate_frame(X, fitting=False)
    if isinstance(X, pd.DataFrame):
        names = X.columns.astype(str).tolist()
    else:
        fitted_names = getattr(model, "feature_name_", None)
        if fitted_names is None:
            fitted_names = getattr(model, "feature_names_in_", None)
        names = (
            list(fitted_names)
            if fitted_names is not None
            else [f"Feature_{i+1}" for i in range(np.asarray(X).shape[1])]
        )
    return prediction_input_with_feature_names(X, names, model)


def _classification_loss(model, X, y) -> float:
    X_predict = _prediction_input_for_estimator(model, X)
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(X_predict))
        labels = getattr(model, "classes_", None)
        if labels is None:
            raise ValueError("Classification log-loss requires fitted class ordering.")
        metric_probabilities = _probabilities_for_log_loss(probabilities, labels, source_dtype=probabilities.dtype)
        # Exact index lookup preserves fitted ordering without inferring a
        # Categorical dtype from potentially incompatible held-out labels.
        encoded = pd.Index(labels).get_indexer(y)
        if (encoded < 0).any():
            raise ValueError("Classification log-loss labels do not match the fitted class axis.")
        return float(log_loss(encoded, metric_probabilities, labels=np.arange(len(labels))))
    return float(1.0 - accuracy_score(y, model.predict(X_predict)))


def _negative_classification_log_loss(model, X, y) -> float:
    return -_classification_loss(model, X, y)


def _probabilities_for_log_loss(probabilities, labels, *, source_dtype=None):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) < 2 or pd.Index(labels).has_duplicates or pd.isna(labels).any():
        raise ValueError("Classification log-loss requires distinct fitted class labels.")
    source = np.asarray(probabilities)
    values = np.asarray(source, dtype=float)
    if values.ndim == 1:
        if len(labels) != 2:
            raise ValueError("Multiclass log-loss requires a two-dimensional probability matrix.")
        if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
            raise ValueError("Binary log-loss received values outside the probability range [0, 1].")
        return values
    if values.ndim != 2:
        raise ValueError("Classification log-loss requires one- or two-dimensional probabilities.")
    if values.shape[1] != len(labels):
        raise ValueError(
            "Classification log-loss received a probability array whose class axis "
            "does not match the fitted class labels."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError("Classification log-loss received non-finite probability values.")
    if len(labels) == 2:
        validate_class_probabilities(
            source, 2, "Binary log-loss",
            source_dtype=source.dtype if source.dtype == np.float32 and source_dtype is not None
            and np.dtype(source_dtype) == np.dtype(np.float32) else None,
        )
        positive = values[:, 1]
        if np.any((positive < 0.0) | (positive > 1.0)):
            raise ValueError("Binary log-loss received positive-class values outside [0, 1].")
        return positive
    if source.dtype == np.float32 and source_dtype is not None and np.dtype(source_dtype) == np.dtype(np.float32):
        validate_class_probabilities(source, len(labels), "Multiclass log-loss", source_dtype=source.dtype)
        return source
    return validate_class_probabilities(values, len(labels), "Multiclass log-loss")


def _compute_learning_progression(estimator, X, y, task: str) -> pd.DataFrame:
    """Compute a model-complexity validation curve from real deterministic refits."""
    X, y = _validate_training_data(X, y, "Learning curve")
    preprocessor = raw_role_preprocessor(estimator)
    if preprocessor is not None:
        preprocessor._validate_frame(X, fitting=False)
    split = _split_for_epoch_history(X, y, task)
    if split is None:
        return pd.DataFrame()
    X_train, X_valid, y_train, y_valid = split
    progression = _progression_parameter(estimator, X_train, y_train)
    if progression is None:
        return pd.DataFrame()
    parameter, values, label = progression

    rows = []
    with warnings.catch_warnings():
        for step, value in enumerate(values, start=1):
            model = clone(estimator)
            model.set_params(**{parameter: value})
            model.fit(X_train, y_train)
            if task == "classification":
                training_loss = _classification_loss(model, X_train, y_train)
                validation_loss = _classification_loss(model, X_valid, y_valid)
            else:
                try:
                    training_loss = _diagnostic_mse(y_train, model.predict(_prediction_input_for_estimator(model, X_train)))
                    validation_loss = _diagnostic_mse(y_valid, model.predict(_prediction_input_for_estimator(model, X_valid)))
                except _UnavailableMSE:
                    if step == len(values) and not rows:
                        raise
                    continue
            if not np.isfinite([training_loss, validation_loss]).all():
                raise ValueError("Learning progression contains non-finite loss.")
            rows.append(
                {
                    "ProgressionStep": float(value),
                    "ProgressionValue": float(value),
                    "TrainingLoss": training_loss,
                    "ValidationLoss": validation_loss,
                    "ProgressionLabel": label,
                    "DiagnosticType": "Refit-based model-complexity validation",
                    "Sequence": step,
                }
            )
    return pd.DataFrame(rows)


def _learning_curve_or_unavailable(estimator, X, y, task, prefix, model):
    def record_unavailable(status, reason):
        stale = [Path(f"{prefix}_{model}_{kind}.{suffix}")
                 for kind in ("learning_curve", "training_history")
                 for suffix in ("csv", "png", "pdf", "tiff", "figure-formats.json")]
        stale = [path for path in stale if path.exists() or path.is_symlink()]
        if stale:
            raise RuntimeError(f"Cannot mark diagnostic unavailable while stale artifacts exist: {stale}")
        pd.DataFrame([{"Status": status, "Reason": reason}]).to_csv(
            f"{prefix}_{model}_learning_curve_status.csv", index=False
        )

    try:
        learning = _write_epoch_history_if_supported(estimator, X, y, task, prefix, model)
        if learning.empty:
            learning = _compute_learning_progression(estimator, X, y, task)
            if not learning.empty:
                write_learning_progression(learning, prefix, model)
        if not learning.empty:
            pd.DataFrame([{"Status": "available", "Reason": ""}]).to_csv(
                f"{prefix}_{model}_learning_curve_status.csv", index=False
            )
        else:
            record_unavailable("unavailable", "No feasible or supported learning progression.")
        return learning
    except (StructuralInfeasibility, RegressionLossOutOfRange) as exc:
        record_unavailable("unavailable" if isinstance(exc, RegressionLossOutOfRange) else "structurally_unavailable", str(exc))
        warnings.warn(f"{model} learning progression: {exc}", UserWarning)
        return pd.DataFrame()


@scoped_preprocessing("Model diagnostics")
def generate_learning_curves(
    prefix: str,
    task: str = "classification",
    models: list[str] | None = None,
    *,
    estimator=None,
    X_train=None,
    y_train=None,
) -> pd.DataFrame:
    """Write model diagnostics, adding run-level outputs only in artifact-reload mode."""
    direct_values = (estimator, X_train, y_train)
    direct_artifact = any(value is not None for value in direct_values)
    if direct_artifact and not all(value is not None for value in direct_values):
        raise ValueError("Training-size diagnostic requires estimator, X_train, and y_train together.")

    if task not in {"classification", "regression"}:
        raise ValueError(f"Unsupported learning-curve task: {task}")
    if models is not None and not models:
        if direct_artifact:
            raise ValueError("Direct training data requires exactly one diagnostic model.")
        return pd.DataFrame()

    rows = []
    learning_rows = []
    native = NATIVE_NEURAL_DIAGNOSTICS[task]
    if models is None:
        classical = list(CLASSIFICATION_MODEL_FILES) if task == "classification" else [
            Path(path).name.removeprefix(f"{Path(prefix).name}_").removesuffix("_best_model.pkl")
            for path in glob.glob(f"{prefix}_*_best_model.pkl")
        ]
        candidate_models = [model for model in classical if model.casefold() not in native]
        if not direct_artifact:
            candidate_models.extend(dict.fromkeys(native.values()))
    else:
        candidate_models = models
    if not direct_artifact:
        native_keys = [native[model.casefold()] for model in candidate_models if model.casefold() in native]
        if len(set(native_keys)) != len(native_keys):
            raise ValueError("Duplicate native neural diagnostic model identity.")
        for key in native_keys:
            existing = _native_neural_diagnostic_tables(prefix, key)
            if "training_size" in existing:
                rows.append(existing["training_size"])
            if "learning" in existing:
                learning_rows.append(existing["learning"])
        candidate_models = [model for model in candidate_models if model.casefold() not in native]
    if task == "classification":
        if direct_artifact and len(candidate_models) != 1:
            raise ValueError("Direct training data can be used with exactly one classification model.")
        for model in candidate_models:
            artifact = (estimator, *_validate_training_data(X_train, y_train, model)) if direct_artifact else _load_classification_artifact(prefix, model)
            if artifact is None:
                continue
            estimator, X, y = artifact
            curve = _training_size_curve_or_unavailable(estimator, X, y, task, prefix, model)
            if curve is not None:
                curve["Model"] = model
                curve.to_csv(f"{prefix}_{model}_training_size_curve.csv", index=False)
                _plot_training_size_curve(curve, f"{model.replace('_', ' ').title()} Training Size Diagnostic", f"{prefix}_{model}_training_size_curve.png")
                status = "single_point" if len(curve) == 1 else "available"
                pd.DataFrame([{"Status": status, "Reason": ""}]).to_csv(f"{prefix}_{model}_training_size_status.csv", index=False)
                rows.append(curve)
            learning = _learning_curve_or_unavailable(estimator, X, y, task, prefix, model)
            if not learning.empty:
                learning["Model"] = model
                learning_rows.append(learning)
    else:
        if direct_artifact and len(candidate_models) != 1:
            raise ValueError("Direct training data can be used with exactly one regression model.")
        for model in candidate_models:
            artifact = (estimator, *_validate_training_data(X_train, y_train, model)) if direct_artifact else _load_regression_artifact(prefix, model)
            if artifact is None:
                continue
            estimator, X, y = artifact
            curve = _training_size_curve_or_unavailable(estimator, X, y, task, prefix, model)
            if curve is not None:
                curve["Model"] = model
                curve.to_csv(f"{prefix}_{model}_training_size_curve.csv", index=False)
                _plot_training_size_curve(curve, f"{model.replace('_', ' ').title()} Training Size Diagnostic", f"{prefix}_{model}_training_size_curve.png")
                status = "single_point" if len(curve) == 1 else "available"
                pd.DataFrame([{"Status": status, "Reason": ""}]).to_csv(f"{prefix}_{model}_training_size_status.csv", index=False)
                rows.append(curve)
            learning = _learning_curve_or_unavailable(estimator, X, y, task, prefix, model)
            if not learning.empty:
                learning["Model"] = model
                learning_rows.append(learning)

    combined = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if direct_artifact:
        # The enclosing model task owns only its model-specific artifacts.
        return combined

    for kind, results in (("training_size", rows), ("learning", learning_rows)):
        stale = []
        if not results:
            stale.append(Path(f"{prefix}_{kind}_curves.csv"))
        if len(results) != 1:
            stale.extend(Path(f"{prefix}_{kind}_curve.{ext}") for ext in ("png", "pdf", "tiff", "figure-formats.json"))
        stale = [path for path in stale if path.exists() or path.is_symlink()]
        if stale:
            raise RuntimeError(f"Cannot publish diagnostic aggregates while stale aggregate artifacts exist: {stale}")

    if rows:
        combined.to_csv(f"{prefix}_training_size_curves.csv", index=False)
        if len(rows) == 1:
            _plot_training_size_curve(combined, "Training Size Diagnostic", f"{prefix}_training_size_curve.png")
    if learning_rows:
        learning_combined = pd.concat(learning_rows, ignore_index=True)
        learning_combined.to_csv(f"{prefix}_learning_curves.csv", index=False)
        # Refit complexity and training epochs are not a shared progression axis.
        if len(learning_rows) == 1:
            plot_learning_progression(learning_combined, "Learning Curve", f"{prefix}_learning_curve.png")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication training-size validation curves from saved BiomarkerML model artifacts.")
    parser.add_argument("--input", default=None, help="Task input directory containing fitted model artifacts.")
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("--outdir", default=".", help="Base output directory.")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency.")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("-t", "--task", default="classification", choices=["classification", "regression"])
    parser.add_argument("-m", "--models", nargs="*", default=None)
    args = parser.parse_args()
    prefix = build_output_prefix(args.input, args.prefix)
    set_global_seed(args.seed)
    task_dir = "classification" if args.task == "classification" else "regression"
    outdir = task_output_dir(args.outdir, task_dir)
    stage_task_inputs(args.input, outdir, prefix)
    with task_run_context(args.outdir, task_dir):
        generate_learning_curves(prefix, args.task, args.models)


if __name__ == "__main__":
    main()
