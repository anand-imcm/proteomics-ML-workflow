from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from core.sample_feasibility import (ValidationIsolatedPipeline, SampleAwareCalibratedClassifierCV, StructuralInfeasibility,
                                     calibration_fold_count, minimum_training_feature_count, summarize_fold_metric)
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from core.sample_feasibility import SampleAwareMLPClassifier, mlp_validation_fraction
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

SCRIPT_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.data_contracts import (
    FeatureRoles,
    RoleAwarePreprocessor,
    feasible_preprocessing_splits,
    file_sha256,
    record_fold_artifacts,
    optional_fold_biomarkers,
    evaluation_coverage,
    modeling_frame,
    preserve_dataframe_output,
    resolve_feature_roles,
    selector_for_method,
    write_missingness_qc,
    imputation_fallback_reasons,
    write_reproducibility_manifest,
)
from core.preprocessing_cache import scoped_preprocessing
from core.classification_metrics import classification_sensitivity_specificity
from core.adaptive_optuna import (
    reject_legacy_n_trials,
    run_adaptive_study,
    tolerance_for_objective,
)
from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    BorutaProteinSelector,
    assert_protein_level_features,
    configure_publication_plots,
    estimator_importance,
    export_outer_fold_biomarkers,
    MLP_HIDDEN_LAYER_ARCHITECTURES,
    decode_mlp_hidden_layer_sizes,
    make_elasticnet_logistic_regression,
    make_elasticnet_selector,
    plot_classification_nested_cv,
    plot_confusion_matrix,
    plot_metric_bars,
    plot_roc_curves,
    resolve_model_feature_selection,
    robust_minmax,
    selected_feature_names_from_pipeline,
    set_global_seed,
    task_run_context,
    write_metric_figure_bundle,
)

configure_publication_plots()

RANDOM_STATE = DEFAULT_RANDOM_STATE


@dataclass(frozen=True)
class ClassificationSpec:
    public_name: str
    model_key: str
    final_step: str = "classifier"


class _SampleAwareGaussianNB(GaussianNB):
    def fit(self, X, y, sample_weight=None):
        result = super().fit(X, y, sample_weight=sample_weight)
        if not np.isfinite(self.var_).all():
            raise ValueError("Gaussian NB fitted non-finite feature variances.")
        if (self.var_ <= 0).any():
            if self.epsilon_ == 0 and (np.asarray(X) == np.asarray(X)[0]).all():
                raise StructuralInfeasibility("Gaussian NB needs training feature variation for variance smoothing.")
            raise ValueError("Gaussian NB fitted a nonpositive feature variance.")
        return result


class PLSDAClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or X.shape[1] == 0:
            raise ValueError("PLS-DA requires aligned features and one-dimensional labels.")
        self.classes_ = np.unique(y)
        if self.classes_.size < 2:
            raise StructuralInfeasibility("PLS-DA requires training samples from at least two classes.")
        max_components = max(1, min(X.shape[1], X.shape[0] - 1, len(self.classes_) if len(self.classes_) > 2 else 2))
        self.n_components_ = int(max(1, min(self.n_components, max_components)))
        self.pls_ = PLSRegression(n_components=self.n_components_)
        y_bin = label_binarize(y, classes=self.classes_)
        if y_bin.ndim == 1 or y_bin.shape[1] == 1:
            y_bin = np.column_stack([1 - y_bin.ravel(), y_bin.ravel()])
        self.pls_.fit(X, y_bin)
        return self

    def _raw_scores(self, X):
        scores = np.asarray(self.pls_.predict(np.asarray(X)))
        if scores.ndim == 1:
            scores = scores.reshape(-1, 1)
        if scores.shape[1] == 1:
            scores = np.column_stack([1 - scores.ravel(), scores.ravel()])
        return scores

    def predict_proba(self, X):
        scores = self._raw_scores(X)
        if scores.ndim != 2 or scores.shape[1] != len(self.classes_) or not np.isfinite(scores).all():
            raise ValueError("PLS-DA produced invalid scores for the fitted class axis.")
        scores = scores - scores.max(axis=1, keepdims=True)
        exp = np.exp(scores)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


MODEL_SPECS = {
    "random_forest": ClassificationSpec("Random Forest", "random_forest"),
    "xgboost": ClassificationSpec("XGBoost", "xgboost"),
    "lightgbm": ClassificationSpec("LightGBM", "lightgbm"),
    "svm": ClassificationSpec("Support Vector Machine", "svm"),
    "logistic_regression": ClassificationSpec("Logistic Regression", "logistic_regression"),
    "knn": ClassificationSpec("K-Nearest Neighbors", "knn"),
    "neural_network": ClassificationSpec("Neural Network", "neural_network"),
    "gaussiannb": ClassificationSpec("Gaussian Naive Bayes", "gaussiannb"),
    "plsda": ClassificationSpec("PLS-DA", "plsda"),
}


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def load_classification_data(
    csv_path: str,
    covariates: list[str] | None = None,
    categorical_covariates: list[str] | None = None,
    *,
    return_roles: bool = False,
):
    from core.classification_metrics import encode_class_labels
    from core.data_contracts import model_sample_ids, read_identity_csv

    df = read_identity_csv(csv_path, ("SampleID", "Label"))
    if "Label" not in df.columns:
        raise ValueError("Input CSV must contain a Label column.")
    if df["Label"].isna().any():
        raise ValueError("Input Label column must not contain missing target values.")
    roles = resolve_feature_roles(
        df,
        target="Label",
        identifier="SampleID",
        covariates=covariates,
        categorical_covariates=categorical_covariates,
    )
    sample_ids = model_sample_ids(df)
    X = modeling_frame(df, roles)
    assert_protein_level_features(roles.biomarkers, "Classification training")
    y, encoder = encode_class_labels(df["Label"])
    result = (X, y, encoder, list(roles.biomarkers), sample_ids)
    return (*result, roles) if return_roles else result


def _outer_cv(y: np.ndarray):
    _, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    if len(counts) < 2 or min_count < 2:
        raise StructuralInfeasibility("At least two samples per class are required for stratified cross-validation.")
    return StratifiedKFold(n_splits=min(5, min_count), shuffle=True, random_state=RANDOM_STATE)


def _inner_cv(y: np.ndarray):
    _, counts = np.unique(y, return_counts=True)
    min_count = int(counts.min()) if len(counts) else 0
    splits = min(3, min_count)
    if len(counts) < 2 or splits < 2:
        return None
    return StratifiedKFold(n_splits=splits, shuffle=True, random_state=RANDOM_STATE)


def _fit_import_xgboost(params: dict[str, Any], n_classes: int):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("XGBoost classification requires the optional 'xgboost' package; install it to run this model.") from exc

    objective = "multi:softprob" if n_classes > 2 else "binary:logistic"
    return XGBClassifier(
        objective=objective,
        eval_metric="mlogloss" if n_classes > 2 else "logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist",
        **params,
    )


def _fit_import_lightgbm(params: dict[str, Any], n_classes: int):
    try:
        from lightgbm import LGBMClassifier
    except ImportError as exc:
        raise ImportError("LightGBM classification requires the optional 'lightgbm' package; install it to run this model.") from exc

    return LGBMClassifier(
        objective="multiclass" if n_classes > 2 else "binary",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=-1,
        **params,
    )


def default_params(model_key: str, n_features: int, n_samples: int, n_classes: int) -> dict[str, Any]:
    if model_key == "random_forest":
        return {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2, "max_features": "sqrt"}
    if model_key == "xgboost":
        return {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 0.1}
    if model_key == "lightgbm":
        return {"n_estimators": 250, "num_leaves": 15, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0, "min_child_samples": max(3, min(20, n_samples // 10))}
    if model_key == "svm":
        return {"C": 1.0, "gamma": "scale", "kernel": "rbf"}
    if model_key == "logistic_regression":
        return {"C": 1.0, "l1_ratio": 0.5}
    if model_key == "knn":
        return {"n_neighbors": max(1, min(7, n_samples - 1)), "weights": "distance", "metric": "minkowski"}
    if model_key == "neural_network":
        return {"hidden_layer_sizes": (64,), "alpha": 0.01, "learning_rate_init": 0.001}
    if model_key == "gaussiannb":
        return {"var_smoothing": 1e-8}
    if model_key == "plsda":
        return {"n_components": max(1, min(2, n_features, n_samples - 1))}
    return {}


def build_estimator(model_key: str, params: dict[str, Any], n_classes: int):
    if model_key == "random_forest":
        return RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=1, **params)
    if model_key == "xgboost":
        return _fit_import_xgboost(params, n_classes)
    if model_key == "lightgbm":
        return _fit_import_lightgbm(params, n_classes)
    if model_key == "svm":
        base_estimator = SVC(class_weight="balanced", random_state=RANDOM_STATE, **params)
        return SampleAwareCalibratedClassifierCV(
            estimator=base_estimator,
            method="sigmoid",
            cv=5,
            ensemble=False,
        )
    if model_key == "logistic_regression":
        return make_elasticnet_logistic_regression(
            solver="saga",
            class_weight="balanced",
            max_iter=20000,
            random_state=RANDOM_STATE,
            **params,
        )
    if model_key == "knn":
        params = dict(params)
        params["n_neighbors"] = max(1, int(params.get("n_neighbors", 5)))
        return KNeighborsClassifier(**params)
    if model_key == "neural_network":
        params = dict(params)
        params["hidden_layer_sizes"] = decode_mlp_hidden_layer_sizes(params["hidden_layer_sizes"])
        return SampleAwareMLPClassifier(
            activation="relu",
            solver="adam",
            early_stopping=True,
            validation_fraction=0.2,
            max_iter=800,
            random_state=RANDOM_STATE,
            **params,
        )
    if model_key == "gaussiannb":
        return _SampleAwareGaussianNB(**params)
    if model_key == "plsda":
        return PLSDAClassifier(**params)
    raise ValueError(f"Unsupported classification model: {model_key}")


def build_pipeline(
    model_key: str,
    feature_selection: str,
    params: dict[str, Any],
    n_classes: int,
    roles: FeatureRoles | None = None,
    imputation: str = "median",
) -> Pipeline:
    if roles is None:
        # Backward-compatible construction for callers that supply already prepared arrays.
        scaler = StandardScaler()
        if model_key == "lightgbm":
            scaler = preserve_dataframe_output(scaler)
        steps: list[tuple[str, Any]] = [("scaler", scaler)]
        selector = selector_for_method(feature_selection, task="classification") if model_key != "plsda" else None
        if selector is not None:
            if model_key == "lightgbm":
                selector = preserve_dataframe_output(selector)
            steps.append(("feature_selection", selector))
    else:
        selector = selector_for_method(feature_selection, task="classification") if model_key != "plsda" else None
        steps = [("preprocessor", RoleAwarePreprocessor(
            biomarker_columns=roles.biomarkers,
            numeric_covariates=roles.numeric_covariates,
            categorical_covariates=roles.categorical_covariates,
            imputation=imputation,
            selector=selector,
        ))]
    steps.append(("classifier", build_estimator(model_key, params, n_classes)))
    return ValidationIsolatedPipeline(steps) if model_key in {"svm", "neural_network"} else Pipeline(steps)


def _suggest_params(trial, model_key: str, n_features: int, n_samples: int, n_classes: int, *, min_fit_samples: int | None = None) -> dict[str, Any]:
    if model_key == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 300, 900, step=100),
            "max_depth": trial.suggest_categorical("max_depth", [None, 3, 5, 8, 12]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, max(2, min(10, n_samples // 8))),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
        }
    if model_key == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        }
    if model_key == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 3, max(4, min(30, n_samples // 4))),
        }
    if model_key == "svm":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
            "kernel": trial.suggest_categorical("kernel", ["linear", "rbf"]),
        }
    if model_key == "logistic_regression":
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True), "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95)}
    if model_key == "knn":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 1, max(1, min(15, n_samples - 1, min_fit_samples if min_fit_samples is not None else n_samples))),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["minkowski", "manhattan"]),
        }
    if model_key == "neural_network":
        return {
            "hidden_layer_sizes": trial.suggest_categorical(
                "hidden_layer_sizes", list(MLP_HIDDEN_LAYER_ARCHITECTURES)
            ),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 5e-3, log=True),
        }
    if model_key == "gaussiannb":
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-6, log=True)}
    if model_key == "plsda":
        sample_limit = min_fit_samples if min_fit_samples is not None else n_samples
        upper = max(1, min(n_features, n_samples - 1, sample_limit - 1, 10))
        return {"n_components": trial.suggest_int("n_components", 1, upper)}
    return default_params(model_key, n_features, n_samples, n_classes)


@scoped_preprocessing("Classification tuning and fold feasibility")
def tune_params(
    model_key: str,
    X: pd.DataFrame,
    y: np.ndarray,
    feature_selection: str,
    n_trials: int | None = None,
    roles: FeatureRoles | None = None,
    imputation: str = "median",
    *,
    study_scope: str = "configured_retraining",
    outer_fold: int | None = None,
    study_id: str | None = None,
    provenance_path: str | Path | None = None,
    tuning_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    reject_legacy_n_trials(n_trials)
    inner_cv = _inner_cv(y)
    n_classes = len(np.unique(y))
    fallback = default_params(model_key, X.shape[1], X.shape[0], n_classes)
    if inner_cv is None:
        raise StructuralInfeasibility(f"{model_key}: inner stratified CV is unavailable for these training labels.")
    inner_splits = feasible_preprocessing_splits(X, roles, inner_cv.split(X, y))
    if model_key in {"svm", "neural_network"}:
        feasible = []
        feasibility_pipeline = build_pipeline(model_key, feature_selection, fallback, n_classes, roles, imputation)
        for train, valid in inner_splits:
            try:
                feasibility_pipeline.check_training_feasibility(X.iloc[train], np.asarray(y)[train])
            except StructuralInfeasibility:
                continue
            feasible.append((train, valid))
        if not feasible:
            raise StructuralInfeasibility(f"{model_key}: no feasible inner fitting fold.")
        inner_splits = feasible
    min_fit_samples = min(len(train) for train, _ in inner_splits)
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError as exc:
        raise ImportError("Classification tuning requires optuna.") from exc

    candidate_features = X.shape[1]
    if model_key == "plsda" and roles is not None:
        preprocessor = RoleAwarePreprocessor(roles.biomarkers, roles.numeric_covariates, roles.categorical_covariates, imputation=imputation)
        candidate_features = minimum_training_feature_count(preprocessor, X, y, inner_splits)

    def objective(trial):
        params = _suggest_params(trial, model_key, candidate_features, X.shape[0], n_classes, min_fit_samples=min_fit_samples)
        pipe = build_pipeline(model_key, feature_selection, params, n_classes, roles, imputation)
        scores = cross_val_score(pipe, X, y, cv=inner_splits, scoring="f1_weighted", n_jobs=1, error_score="raise")
        if not np.isfinite(scores).all():
            raise ValueError(f"{model_key}: non-finite inner CV scores.")
        value = float(np.mean(scores))
        return value

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    report = run_adaptive_study(
        study,
        objective,
        task="classification",
        model=model_key,
        study_scope=study_scope,
        objective_name="weighted_f1",
        direction="maximize",
        tolerance=tolerance_for_objective("weighted_f1"),
        seed=RANDOM_STATE,
        study_id=study_id or f"classification-{model_key}-{study_scope}",
        outer_fold=outer_fold,
        provenance_path=provenance_path,
    )
    if tuning_reports is not None:
        tuning_reports.append(report)
    return study.best_params if study.best_params else fallback


def _predict_proba_aligned(
    model: Pipeline, X: pd.DataFrame, classes: np.ndarray, *, return_source_dtype: bool = False,
    model_name: str | None = None, outer_fold: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.dtype]:
    from core.classification_metrics import validate_class_probabilities

    if not hasattr(model, "predict_proba"):
        raise ValueError("Outer-fold AUC requires predict_proba; hard predictions are not probabilities.")
    raw = np.asarray(model.predict_proba(X))
    fitted_classes = getattr(model, "classes_", None)
    if fitted_classes is None:
        fitted_classes = getattr(model.named_steps.get("classifier"), "classes_", None)

    def fail(message: str) -> None:
        try:
            numeric = raw.astype(float)
            finite = bool(np.isfinite(numeric).all())
            outside = bool(np.any((numeric < 0) | (numeric > 1)))
            deviations = np.abs(numeric.sum(axis=1) - 1) if numeric.ndim == 2 else np.asarray([])
            finite_deviations = deviations[np.isfinite(deviations)]
            maximum = float(finite_deviations.max()) if finite_deviations.size else float("nan")
            if raw.dtype == np.float32 and numeric.ndim == 2:
                unit = np.finfo(np.float32).eps / 2
                tolerance = np.finfo(np.float32).eps if len(classes) == 2 else len(classes) * unit / (1 - len(classes) * unit)
            else:
                tolerance = np.sqrt(np.finfo(float).eps) + 1e-8
            invalid_rows = int(np.count_nonzero(
                (~np.isfinite(numeric) | (numeric < 0) | (numeric > 1)).any(axis=1)
                | (~np.isfinite(deviations) | (deviations > tolerance))
            )) if numeric.ndim == 2 else -1
        except (TypeError, ValueError):
            finite, outside, maximum, invalid_rows = False, False, float("nan"), -1
        raise ValueError(
            f"{message} [task=classification, model={model_name or type(model).__name__}, "
            f"outer_fold={outer_fold}, original_dtype={raw.dtype}, original_shape={raw.shape}, "
            f"expected_class_count={len(classes)}, fitted_classes={fitted_classes!r}, "
            f"expected_classes={classes!r}, invalid_rows={invalid_rows}, "
            f"max_abs_row_sum_deviation={maximum:.17g}, nonfinite={not finite}, out_of_bounds={outside}]"
        )

    float32_columns = (
        raw.ndim == 2 and raw.dtype == np.float32 and len(classes) >= 2
    )
    proba = raw if float32_columns else np.asarray(raw, dtype=float)
    if proba.ndim == 1:
        proba = np.column_stack([1 - proba, proba])
    if fitted_classes is None:
        fail("Outer-fold probabilities have no fitted classes_ ordering for alignment.")
    fitted_classes = np.asarray(fitted_classes)
    if pd.Index(fitted_classes).has_duplicates:
        fail("Outer-fold probabilities contain duplicate fitted classes_.")
    if proba.ndim != 2 or proba.shape[1] != len(fitted_classes):
        fail("Outer-fold probability columns do not match fitted classes_.")
    aligned_dtype = np.float32 if float32_columns else float
    aligned = np.zeros((proba.shape[0], len(classes)), dtype=aligned_dtype)
    for j, label in enumerate(fitted_classes):
        matches = np.flatnonzero(classes == label)
        if len(matches) != 1:
            fail(f"Outer-fold fitted class {label!r} is not unique in global classes.")
        aligned[:, matches[0]] = proba[:, j]
    try:
        validated = validate_class_probabilities(
            aligned, len(classes), "Outer-fold predictions",
            source_dtype=raw.dtype if float32_columns else None,
        )
    except ValueError as exc:
        fail(str(exc))
    if return_source_dtype:
        return validated, np.dtype(np.float32 if float32_columns else float)
    return validated


def _auc_metrics(y_true: np.ndarray, proba: np.ndarray, classes: np.ndarray, *,
                 source_dtype=None, folds=None, fold_dtypes=None) -> tuple[float, float]:
    from core.classification_metrics import aligned_ovr_auc, validate_oof_probabilities

    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    proba = np.asarray(proba)
    if y_true.ndim != 1 or classes.ndim != 1 or len(classes) < 2 or len(np.unique(classes)) != len(classes):
        raise ValueError("AUC requires one-dimensional labels and distinct class identities.")
    if proba.ndim != 2 or proba.shape != (len(y_true), len(classes)) or not np.isin(y_true, classes).all():
        raise ValueError("AUC labels do not match the probability rows or class identities.")
    if not np.isfinite(proba).all() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("AUC probabilities must be finite and within [0, 1].")
    if source_dtype is not None and np.dtype(source_dtype) == np.dtype(np.float32):
        native = proba.astype(np.float32)
        if not np.array_equal(native.astype(proba.dtype), proba):
            raise ValueError("AUC float32 provenance does not match probability values.")
        proba = native
    checked = validate_oof_probabilities(
        proba, len(classes), "AUC probabilities", folds=folds, fold_dtypes=fold_dtypes,
        encoding="float64_roundtrip" if fold_dtypes is not None else None,
    )
    return aligned_ovr_auc(y_true, classes, checked)


def _macro_roc_curve(class_fpr: list[np.ndarray], class_tpr: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    from core.classification_metrics import macro_roc_coordinates

    return macro_roc_coordinates(class_fpr, class_tpr)


def _sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray, classes: np.ndarray) -> tuple[float, float]:
    return classification_sensitivity_specificity(y_true, y_pred, classes)


def _transformed_matrix(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str], str]:
    preprocessor = pipeline.named_steps.get("preprocessor")
    names = list(preprocessor.get_feature_names_out()) if preprocessor is not None else selected_feature_names_from_pipeline(pipeline, X.columns.tolist())
    feature_source = "selected_biomarkers_and_covariates" if preprocessor is not None else ("selected_proteins" if "feature_selection" in pipeline.named_steps else "original_proteins")
    current: Any = X
    for step_name, step in pipeline.steps[:-1]:
        current = step.transform(current)
    matrix = np.asarray(current)
    if len(names) != matrix.shape[1]:
        raise ValueError("Classification model feature identities do not match the transformed feature axis.")
    assert_protein_level_features(names, "Classification model explanation")
    return matrix, names, feature_source


def _plot_confusion(prefix: str, model_key: str, y_true: np.ndarray, y_pred: np.ndarray, encoder: LabelEncoder) -> None:
    labels = np.arange(len(encoder.classes_))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plot_confusion_matrix(cm, encoder.classes_, f"{MODEL_SPECS[model_key].public_name} Confusion Matrix", f"{prefix}_{model_key}_confusion_matrix.png")


def _plot_metrics(prefix: str, model_key: str, metrics: dict[str, float], *, output=None) -> None:
    labels = ["Accuracy", "Weighted F1", "Macro AUC", "Micro AUC"]
    values = [metrics.get("Accuracy"), metrics.get("weighted_F1"), metrics.get("Macro_AUC"), metrics.get("Micro_AUC")]
    available = [(label, float(value)) for label, value in zip(labels, values)
                 if value is not None and np.isfinite(value)]
    if not available:
        return
    labels, values = map(list, zip(*available))
    plot_metric_bars(labels, values, f"{MODEL_SPECS[model_key].public_name} Performance",
                     output or f"{prefix}_{model_key}_metrics.png", ylim=(0.0, 1.12))


def _plot_roc(prefix: str, model_key: str, y_true: np.ndarray, proba: np.ndarray, encoder: LabelEncoder, *, auc_scores=None) -> None:
    from core.classification_metrics import classification_roc_evidence, publish_roc_evidence

    if auc_scores is None:
        auc_scores = _auc_metrics(y_true, proba, np.arange(len(encoder.classes_)))
    evidence = classification_roc_evidence(y_true, proba, encoder.classes_, auc_scores=auc_scores)
    stem = f"{prefix}_{model_key}"
    publish_roc_evidence(stem, evidence, prefix=Path(prefix).name, model=model_key, class_names=encoder.classes_,
                         title=f"{MODEL_SPECS[model_key].public_name} ROC", render=plot_roc_curves, require_oof=True)


def _plot_nested(prefix: str, model_key: str, fold_metrics: pd.DataFrame) -> None:
    plot_classification_nested_cv(
        fold_metrics["Fold"],
        fold_metrics["weighted_F1"],
        fold_metrics["AUC"],
        f"{MODEL_SPECS[model_key].public_name} Nested CV",
        f"{prefix}_{model_key}_nested_cv_f1_auc.png",
    )


def train_classification_model(
    csv_path: str,
    prefix: str | None,
    model_key: str,
    feature_selection: str = "no",
    imputation: str = "median",
    covariates: list[str] | None = None,
    categorical_covariates: list[str] | None = None,
) -> Pipeline | None:
    set_seed()
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unsupported classification model: {model_key}")
    X, y, encoder, feature_names, sample_ids, roles = load_classification_data(
        csv_path, covariates, categorical_covariates, return_roles=True
    )
    prefix = prefix or Path(csv_path).stem
    feature_selection = resolve_model_feature_selection(feature_selection, model_key, "classification")
    if model_key == "plsda":
        feature_selection = "none"
    print(f"Running {MODEL_SPECS[model_key].public_name} with feature_selection={feature_selection}")

    classes = np.arange(len(encoder.classes_))
    plan_reason = ""
    try:
        outer_splits = list(_outer_cv(y).split(X, y))
    except StructuralInfeasibility as exc:
        outer_splits, plan_reason = [], str(exc)
    fold_rows = []
    pred_frames = []
    oof_true = []
    oof_pred = []
    oof_proba = []
    fold_probability_dtypes: dict[str, str] = {}
    best_params_by_fold = []
    tuning_reports: list[dict[str, Any]] = []
    missingness_folds = []
    fold_coverage = []

    for fold, (train_idx, test_idx) in enumerate(outer_splits, start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        coverage = {"fold": fold, "test_sample_ids": sample_ids.iloc[test_idx].astype(str).tolist(),
                    "train_sample_ids": sample_ids.iloc[train_idx].astype(str).tolist(),
                    "status": "available", "reason": ""}
        fold_coverage.append(coverage)
        try:
            params = tune_params(
                model_key,
                X_train,
                y_train,
                feature_selection,
                roles=roles,
                imputation=imputation,
                study_scope="outer_fold",
                outer_fold=fold,
                study_id=f"classification-{model_key}-outer-fold-{fold}",
                provenance_path=f"{prefix}_{model_key}_fold{fold}_optuna_study.json",
                tuning_reports=tuning_reports,
            )
            model = build_pipeline(model_key, feature_selection, params, len(classes), roles, imputation)
            model.fit(X_train, y_train)
        except StructuralInfeasibility as exc:
            coverage.update(status="structurally_unavailable", reason=str(exc))
            continue
        best_params_by_fold.append(params)
        missingness_folds.append(model.named_steps["preprocessor"].biomarker_diagnostics(fold))
        with optional_fold_biomarkers(coverage):
            export_outer_fold_biomarkers(prefix, model_key, fold, model, feature_names)
        y_pred = model.predict(X_test)
        proba, source_dtype = _predict_proba_aligned(
            model, X_test, classes, return_source_dtype=True,
            model_name=model_key, outer_fold=fold,
        )
        fold_probability_dtypes[str(fold)] = source_dtype.name
        macro_auc, micro_auc = _auc_metrics(y_test, proba, classes, source_dtype=source_dtype)
        sensitivity, specificity = _sensitivity_specificity(y_test, y_pred, classes)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        fold_rows.append(
            {
                "Model": model_key,
                "Fold": fold,
                "AUC": macro_auc,
                "weighted_F1": float(weighted_f1),
                "Accuracy": float(accuracy_score(y_test, y_pred)),
                "Sensitivity": sensitivity,
                "Specificity": specificity,
                "Macro_AUC": macro_auc,
                "Micro_AUC": micro_auc,
                "Number_of_Train_Samples": int(len(train_idx)),
                "Number_of_Test_Samples": int(len(test_idx)),
            }
        )
        fold_pred = pd.DataFrame(
            {
                "SampleID": sample_ids.iloc[test_idx].to_numpy(),
                "Original Label": encoder.inverse_transform(y_test),
                "Predicted Label": encoder.inverse_transform(y_pred.astype(int)),
                "Fold": fold,
            }
        )
        for idx, cls in enumerate(encoder.classes_):
            fold_pred[f"Probability_{cls}"] = proba[:, idx]
        fold_pred.to_csv(f"{prefix}_{model_key}_fold{fold}_predictions.csv", index=False)
        record_fold_artifacts(coverage, f"{prefix}_{model_key}_fold{fold}_predictions.csv",
                              f"{prefix}_{model_key}_fold{fold}_biomarkers.csv")
        pred_frames.append(fold_pred)
        oof_true.append(y_test)
        oof_pred.append(y_pred)
        oof_proba.append(proba)

    if oof_true:
        y_true_all = np.concatenate(oof_true)
        y_pred_all = np.concatenate(oof_pred)
        proba_all = np.vstack(oof_proba)
        fold_metrics = pd.DataFrame(fold_rows)
        fold_metrics.to_csv(f"{prefix}_{model_key}_outer_fold_metrics.csv", index=False)
        predictions = pd.concat(pred_frames, ignore_index=True)
        predictions.to_csv(f"{prefix}_{model_key}_predictions.csv", index=False)

        pooled_macro_auc, pooled_micro_auc = _auc_metrics(
            y_true_all, proba_all, classes, folds=predictions["Fold"], fold_dtypes=fold_probability_dtypes,
        )
        mean_fold_auc, sd_fold_auc, valid_auc_folds = summarize_fold_metric(fold_metrics["Macro_AUC"])
        summary_metrics = {
            "Model": model_key,
            "Accuracy": float(accuracy_score(y_true_all, y_pred_all)),
            "weighted_F1": float(f1_score(y_true_all, y_pred_all, average="weighted", zero_division=0)),
            "OOF_AUC": pooled_macro_auc,
            "Macro_AUC": pooled_macro_auc,
            "Micro_AUC": pooled_micro_auc,
            "MeanFold_AUC": mean_fold_auc,
            "SDFold_AUC": sd_fold_auc,
            "ValidFold_AUC": valid_auc_folds,
            "MetricScope": "Pooled outer-fold out-of-fold predictions",
        }
        write_metric_figure_bundle(
            pd.DataFrame([summary_metrics]), Path(f"{prefix}_{model_key}_final_validation_metrics.csv"),
            Path(f"{prefix}_{model_key}_metrics.png"),
            lambda table, path: _plot_metrics(prefix, model_key, table.iloc[0].to_dict(), output=path),
        )
        _plot_confusion(prefix, model_key, y_true_all, y_pred_all, encoder)
        _plot_roc(prefix, model_key, y_true_all, proba_all, encoder, auc_scores=(pooled_macro_auc, pooled_micro_auc))
        _plot_nested(prefix, model_key, fold_metrics)
    else:
        from core.classification_metrics import publish_roc_evidence

        publish_roc_evidence(f"{prefix}_{model_key}", {"roc_auc": {}}, prefix=Path(prefix).name, model=model_key)

    write_missingness_qc(prefix + "_" + model_key, X, roles, missingness_folds)

    final_fit = {"status": "available", "reason": ""}
    try:
        final_params = tune_params(
            model_key,
            X,
            y,
            feature_selection,
            roles=roles,
            imputation=imputation,
            study_scope="final_full_development",
            study_id=f"classification-{model_key}-final",
            provenance_path=f"{prefix}_{model_key}_final_optuna_study.json",
            tuning_reports=tuning_reports,
        )
        final_model = build_pipeline(model_key, feature_selection, final_params, len(classes), roles, imputation)
        from core.preprocessing_cache import measured_final_fit

        with measured_final_fit(model_key):
            final_model.fit(X, y)
    except StructuralInfeasibility as exc:
        final_model = final_params = None
        final_fit = {"status": "structurally_unavailable", "reason": str(exc)}
    else:
        joblib.dump(final_model, f"{prefix}_{model_key}_model.pkl")
        from core.data_contracts import fitted_sample_frame

        fitted_raw = fitted_sample_frame(X, sample_ids if roles.identifier else None, csv_path)
        joblib.dump((fitted_raw, y, encoder), f"{prefix}_{model_key}_data.pkl")
        X_final, final_names, _ = _transformed_matrix(final_model, X)
        pd.DataFrame(X_final, columns=final_names).assign(Label=encoder.inverse_transform(y)).to_csv(f"{prefix}_{model_key}_transformed_features.csv", index=False)
        with open(f"{prefix}_{model_key}_best_params.json", "w", encoding="utf-8") as handle:
            json.dump({"final": final_params, "outer_folds": best_params_by_fold, "feature_selection": feature_selection, "imputation": imputation, "feature_roles": roles.__dict__, "adaptive_tuning": tuning_reports}, handle, indent=2)
    write_reproducibility_manifest(
        f"{prefix}_{model_key}_manifest.json",
        input_path=csv_path,
        task="classification",
        model=model_key,
        seed=RANDOM_STATE,
        roles=roles,
        imputation=imputation,
        final_hyperparameters=final_params,
        artifacts=([f"{prefix}_{model_key}_predictions.csv"] if oof_true else [])
                  + ([f"{prefix}_{model_key}_model.pkl", f"{prefix}_{model_key}_data.pkl"] if final_model is not None else []),
        probability_provenance={
            "prediction_file": f"{prefix}_{model_key}_predictions.csv",
            "sha256": file_sha256(f"{prefix}_{model_key}_predictions.csv"),
            "class_columns": [f"Probability_{cls}" for cls in encoder.classes_],
            "fold_dtypes": fold_probability_dtypes,
            "encoding": "float64_roundtrip",
        } if oof_true else None,
        evaluation_coverage=evaluation_coverage(fold_coverage, reason=plan_reason),
        final_fit=final_fit,
        imputation_fallbacks=imputation_fallback_reasons(missingness_folds),
        tuning_studies=tuning_reports,
    )

    if final_model is None:
        return None

    from engines.reliability.learning_curves import generate_learning_curves

    generate_learning_curves(
        prefix,
        task="classification",
        models=[model_key],
        estimator=final_model,
        X_train=X,
        y_train=y,
    )
    print(f"Finished {MODEL_SPECS[model_key].public_name}")
    return final_model


def _cli(model_key: str, function_name: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run protein-level nested CV for {MODEL_SPECS[model_key].public_name}.")
    parser.add_argument("--input", "-i", "--csv", dest="csv", required=True)
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("-f", "--feature_selection", default="no", help="yes/no automatic protein feature selection")
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--imputation", choices=["median", "knn"], default="median")
    parser.add_argument("--covariates", nargs="*", default=None)
    parser.add_argument("--categorical-covariates", nargs="*", default=None)
    args = parser.parse_args()
    set_global_seed(args.seed)
    with task_run_context(args.outdir, "classification"):
        train_classification_model(args.csv, args.prefix, model_key, args.feature_selection, args.imputation, args.covariates, args.categorical_covariates)


__all__ = ["PLSDAClassifier", "train_classification_model", "MODEL_SPECS"]
