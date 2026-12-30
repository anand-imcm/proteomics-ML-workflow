from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from core.sample_feasibility import MODEL_FIT_STATES, UNAVAILABLE_FIT_STATES, StructuralInfeasibility

try:
    from .publication_utils import DEFAULT_RANDOM_STATE, configure_publication_plots
    from .version import BIOMARKERML_VERSION
except ImportError:
    from publication_utils import DEFAULT_RANDOM_STATE, configure_publication_plots
    from version import BIOMARKERML_VERSION

MISSINGNESS_THRESHOLD = 0.50
MISSING_CATEGORY = "__MISSING__"


def preserve_dataframe_output(transformer):
    """Request sklearn's public pandas-output contract when it is available."""
    set_output = getattr(transformer, "set_output", None)
    return set_output(transform="pandas") if callable(set_output) else transformer


@dataclass(frozen=True)
class FeatureRoles:
    identifier: str | None
    target: str
    biomarkers: tuple[str, ...]
    covariates: tuple[str, ...]
    numeric_covariates: tuple[str, ...]
    categorical_covariates: tuple[str, ...]

    def role_for(self, feature: str) -> str:
        if feature == self.identifier:
            return "IDENTIFIER"
        if feature == self.target:
            return "TARGET"
        if feature in self.covariates:
            return "COVARIATE"
        if feature in self.biomarkers:
            return "BIOMARKER"
        raise KeyError(feature)


def resolve_feature_roles(
    data: pd.DataFrame,
    *,
    target: str = "Label",
    identifier: str | None = "SampleID",
    covariates: Sequence[str] | None = None,
    categorical_covariates: Sequence[str] | None = None,
) -> FeatureRoles:
    requested = [str(value) for value in (covariates or [])]
    categorical_requested = [str(value) for value in (categorical_covariates or [])]
    if len(requested) != len(set(requested)):
        raise ValueError("Covariate names must not be duplicated.")
    missing = sorted(set(requested + categorical_requested) - set(data.columns))
    if missing:
        raise ValueError(f"Requested covariate columns were not found: {', '.join(missing)}")
    if target in requested:
        raise ValueError("The target column cannot also be a covariate.")
    if identifier and identifier in requested:
        raise ValueError("The identifier column cannot also be a covariate.")
    if not set(categorical_requested).issubset(requested):
        raise ValueError("Every --categorical-covariates value must also appear in --covariates.")

    numeric = []
    categorical = []
    for name in requested:
        if name in categorical_requested or not pd.api.types.is_numeric_dtype(data[name]):
            categorical.append(name)
        else:
            numeric.append(name)
    excluded = {target, *requested}
    if identifier and identifier in data.columns:
        excluded.add(identifier)
    biomarkers = [str(column) for column in data.columns if column not in excluded]
    if not biomarkers:
        raise ValueError("No biomarker columns remain after assigning feature roles.")
    return FeatureRoles(
        identifier=identifier if identifier in data.columns else None,
        target=target,
        biomarkers=tuple(biomarkers),
        covariates=tuple(requested),
        numeric_covariates=tuple(numeric),
        categorical_covariates=tuple(categorical),
    )


def modeling_frame(data: pd.DataFrame, roles: FeatureRoles) -> pd.DataFrame:
    frame = data.loc[:, list(roles.biomarkers + roles.covariates)].copy()
    for column in roles.biomarkers + roles.numeric_covariates:
        frame[column] = _numeric_measurements(frame[column])
    for column in roles.categorical_covariates:
        frame[column] = frame[column].astype("object")
    return frame


def _numeric_measurements(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if (values.notna() & numeric.isna()).any() or np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(f"Feature {values.name!r} has invalid numeric measurements.")
    return numeric


def _require_numeric_covariate_coverage(numeric: pd.DataFrame) -> None:
    absent = numeric.columns[numeric.isna().all(axis=0)].tolist()
    if absent:
        raise StructuralInfeasibility(f"Numeric covariates are all missing in the training fold: {absent}")


def feasible_preprocessing_splits(X, roles, splits):
    """Keep the same structurally feasible training folds for all tuning candidates."""
    if roles is None:
        return list(splits)
    result = []
    for train, valid in splits:
        subset = X.iloc[train]
        try:
            _require_preprocessing_coverage(subset, roles)
        except StructuralInfeasibility:
            continue
        result.append((train, valid))
    if not result:
        raise StructuralInfeasibility("No inner training fold has the required biomarker/covariate coverage.")
    return result


def _require_preprocessing_coverage(subset, roles):
    FoldLocalMissingnessFilter().fit(subset.loc[:, list(roles.biomarkers)])
    _require_numeric_covariate_coverage(subset.loc[:, list(roles.numeric_covariates)])


def _neural_preprocessing_training_indices(y, task, random_state):
    return neural_validation_plan(y, task=task, random_state=random_state)[0]


def neural_validation_plan(y, *, task, random_state, plan=None):
    from core.sample_feasibility import classification_validation_split, regression_validation_split

    targets = np.asarray(y)
    if targets.ndim != 1 or pd.isna(targets).any():
        raise ValueError("Neural validation requires non-missing one-dimensional targets.")
    if task == "regression" and not np.isfinite(targets.astype(float)).all():
        raise ValueError("Neural regression targets must be finite.")
    indices = np.arange(len(y))
    if plan is not None:
        train, valid = (np.asarray(part) for part in plan)
        combined = np.concatenate([train, valid])
        if (train.ndim != 1 or valid.ndim != 1 or not len(train) or not len(valid)
                or not np.issubdtype(combined.dtype, np.integer)
                or not np.array_equal(np.sort(combined), indices)):
            raise ValueError("Invalid neural internal training/validation membership.")
        if task == "classification" and (
                set(np.asarray(y)[train]) != set(y) or set(np.asarray(y)[valid]) != set(y)):
            raise ValueError("Neural validation plan must retain each classification class in both partitions.")
        if task not in {"classification", "regression"}:
            raise ValueError(f"Unsupported neural preprocessing task: {task}")
        return train, valid
    if task == "classification":
        train, valid, _, _ = classification_validation_split(indices, y, random_state=random_state)
    elif task == "regression":
        train, valid, _, _ = regression_validation_split(indices, y, random_state=random_state)
    else:
        raise ValueError(f"Unsupported neural preprocessing task: {task}")
    return train, valid


def fit_neural_preprocessor(preprocessor, X, y, *, task, random_state):
    """Fit only on the estimator's existing internal training partition."""
    if len(X) != len(y):
        raise ValueError("Neural preprocessing requires aligned input and target rows.")
    plan = neural_validation_plan(y, task=task, random_state=random_state)
    train = plan[0]
    preprocessor.fit(X.iloc[train], np.asarray(y)[train])
    preprocessor.neural_validation_plan_ = tuple(part.copy() for part in plan)
    return preprocessor.transform(X)


def feasible_neural_preprocessing_splits(X, y, roles, splits, *, task, random_state):
    """Keep tuning comparisons on the same feasible folds for every candidate."""
    targets = np.asarray(y)
    result = []
    for train, valid in splits:
        train = np.asarray(train)
        try:
            internal = _neural_preprocessing_training_indices(targets[train], task, random_state)
            _require_preprocessing_coverage(X.iloc[train[internal]], roles)
        except StructuralInfeasibility:
            continue
        result.append((train, valid))
    if not result:
        raise StructuralInfeasibility("No inner fold has the required neural internal-training biomarker/covariate coverage.")
    return result


class FoldLocalMissingnessFilter(BaseEstimator, TransformerMixin):
    """Retain biomarkers missing in at most half of training-fold subjects."""

    def __init__(self, threshold: float = MISSINGNESS_THRESHOLD):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame = self._as_frame(X, fitting=True)
        self.feature_names_in_ = np.asarray([str(column) for column in frame.columns], dtype=object)
        self.missing_fraction_ = frame.isna().mean(axis=0).astype(float)
        self.missing_fraction_.index = self.feature_names_in_
        self.available_count_ = pd.Series(len(frame), index=self.feature_names_in_, dtype=int)
        self.retained_features_ = [name for name in self.feature_names_in_ if self.missing_fraction_[name] <= self.threshold]
        self.removed_features_ = [name for name in self.feature_names_in_ if name not in self.retained_features_]
        if not self.retained_features_:
            raise StructuralInfeasibility("No biomarkers remain after fold-local missingness filtering.")
        return self

    def transform(self, X):
        if not hasattr(self, "retained_features_"):
            raise ValueError("FoldLocalMissingnessFilter is not fitted.")
        frame = self._as_frame(X, fitting=False)
        missing = [name for name in self.feature_names_in_ if name not in frame.columns]
        extra = [str(name) for name in frame.columns if str(name) not in set(self.feature_names_in_)]
        if missing or extra:
            raise ValueError(
                "Biomarker schema differs from the fitted training schema "
                f"(missing={missing[:5]}, extra={extra[:5]})."
            )
        return frame.loc[:, self.retained_features_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.retained_features_, dtype=object)

    def _as_frame(self, X, *, fitting: bool) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
            frame.columns = [str(column) for column in frame.columns]
            return frame
        array = np.asarray(X)
        if array.ndim != 2:
            raise ValueError("Biomarker matrix must be two-dimensional.")
        if fitting:
            columns = [f"Feature_{index + 1}" for index in range(array.shape[1])]
        else:
            columns = list(self.feature_names_in_)
        return pd.DataFrame(array, columns=columns)


class FoldLocalImputer(BaseEstimator, TransformerMixin):
    """Median or scaled distance-weighted KNN imputation fitted on training data."""

    def __init__(self, method: str = "median", n_neighbors: int = 5):
        self.method = method
        self.n_neighbors = n_neighbors

    def fit(self, X, y=None):
        frame = self._frame(X, fitting=True)
        if self.method not in {"median", "knn"}:
            raise ValueError("imputation must be 'median' or 'knn'.")
        self.feature_names_in_ = np.asarray(frame.columns.astype(str), dtype=object)
        self.medians_ = frame.median(axis=0, skipna=True)
        if self.medians_.isna().any():
            names = self.medians_.index[self.medians_.isna()].tolist()
            raise ValueError(f"Cannot impute all-missing retained biomarkers: {names[:5]}")
        self.fallback_used_ = False
        self.fallback_reason_ = ""
        if self.method == "knn":
            self.center_ = frame.mean(axis=0, skipna=True)
            self.scale_ = frame.std(axis=0, skipna=True, ddof=0).replace(0.0, 1.0).fillna(1.0)
            standardized = (frame - self.center_) / self.scale_
            if (not np.isfinite(self.center_.to_numpy(dtype=float)).all()
                    or not np.isfinite(self.scale_.to_numpy(dtype=float)).all()
                    or not standardized.isna().equals(frame.isna())
                    or np.isinf(standardized.to_numpy(dtype=float, na_value=np.nan)).any()):
                raise ValueError("KNN imputation scaling produced invalid training values.")
            neighbors = min(max(1, int(self.n_neighbors)), max(1, len(frame) - 1))
            self.knn_ = KNNImputer(n_neighbors=neighbors, weights="distance")
            try:
                transformed = self.knn_.fit_transform(standardized)
            except ValueError as exc:
                self.fallback_used_ = True
                self.fallback_reason_ = str(exc)
                warnings.warn(
                    "Fold-local distance-weighted KNN imputation could not operate; "
                    f"using fold-local medians for this fit ({exc}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                if transformed.shape != frame.shape or not np.isfinite(transformed).all():
                    raise ValueError("KNN imputer did not return a finite matrix with the fitted schema.")
        return self

    def transform(self, X):
        frame = self._frame(X, fitting=False)
        if self.method == "median" or self.fallback_used_:
            result = frame.fillna(self.medians_)
        else:
            standardized = (frame - self.center_) / self.scale_
            if (not standardized.isna().equals(frame.isna())
                    or np.isinf(standardized.to_numpy(dtype=float, na_value=np.nan)).any()):
                raise ValueError("KNN imputation scaling produced invalid assessment values.")
            try:
                transformed = self.knn_.transform(standardized)
            except ValueError as exc:
                self.fallback_used_ = True
                self.fallback_reason_ = str(exc)
                warnings.warn(
                    "Fold-local distance-weighted KNN transform failed; using fitted "
                    f"training medians for this fold ({exc}).",
                    RuntimeWarning,
                    stacklevel=2,
                )
                result = frame.fillna(self.medians_)
            else:
                result = pd.DataFrame(transformed, columns=self.feature_names_in_, index=frame.index)
                result = result * self.scale_ + self.center_
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError("Fold-local imputation produced non-finite biomarker values.")
        return result

    def _frame(self, X, *, fitting: bool) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
            frame.columns = [str(column) for column in frame.columns]
        else:
            array = np.asarray(X)
            columns = [f"Feature_{i + 1}" for i in range(array.shape[1])] if fitting else list(self.feature_names_in_)
            frame = pd.DataFrame(array, columns=columns)
        if not fitting and list(frame.columns) != list(self.feature_names_in_):
            raise ValueError("Imputation input schema differs from the fitted training schema.")
        return frame.apply(_numeric_measurements)


class RoleAwarePreprocessor(BaseEstimator, TransformerMixin):
    """Fold-local biomarker preprocessing plus covariates that bypass selection."""

    def __init__(
        self,
        biomarker_columns: Sequence[str],
        numeric_covariates: Sequence[str] = (),
        categorical_covariates: Sequence[str] = (),
        imputation: str = "median",
        selector=None,
        missingness_threshold: float = MISSINGNESS_THRESHOLD,
    ):
        self.biomarker_columns = biomarker_columns
        self.numeric_covariates = numeric_covariates
        self.categorical_covariates = categorical_covariates
        self.imputation = imputation
        self.selector = selector
        self.missingness_threshold = missingness_threshold

    def fit(self, X, y=None):
        from core.preprocessing_cache import reuse_training_fit

        return reuse_training_fit(self, RoleAwarePreprocessor._fit_training, X, y)

    def _cacheable_training_fit(self):
        from numbers import Integral
        from sklearn.feature_selection import SelectFromModel
        from sklearn.linear_model import ElasticNet, LogisticRegression
        from core.publication_utils import BorutaProteinSelector

        if type(self) is not RoleAwarePreprocessor:
            return False
        selector = self.selector
        if selector is None:
            return True
        if type(selector) is BorutaProteinSelector:
            return isinstance(selector.random_state, Integral)
        return (type(selector) is SelectFromModel and not selector.prefit
                and type(selector.estimator) in {ElasticNet, LogisticRegression}
                and isinstance(selector.estimator.random_state, Integral))

    def _fit_training(self, X, y):
        frame = self._validate_frame(X, fitting=True)
        biomarkers = frame.loc[:, list(self.biomarker_columns)].apply(_numeric_measurements)
        self.missingness_filter_ = FoldLocalMissingnessFilter(
            threshold=self.missingness_threshold,
        ).fit(biomarkers)
        retained = self.missingness_filter_.transform(biomarkers)
        self.biomarker_imputer_ = FoldLocalImputer(self.imputation).fit(retained)
        imputed = self.biomarker_imputer_.transform(retained)
        self.biomarker_scaler_ = StandardScaler().fit(imputed)
        scaled = pd.DataFrame(
            self.biomarker_scaler_.transform(imputed), columns=imputed.columns, index=imputed.index
        )
        self.selector_ = clone(self.selector) if self.selector is not None else None
        if self.selector_ is not None:
            from core.preprocessing_cache import record_selection_fit

            record_selection_fit()
            self.selector_.fit(scaled, y)
            support = np.asarray(self.selector_.get_support(), dtype=bool)
            if support.size != scaled.shape[1] or not support.any():
                raise ValueError("Biomarker feature selection produced an invalid or empty feature set.")
            self.selected_biomarker_names_ = list(np.asarray(scaled.columns, dtype=object)[support])
        else:
            self.selected_biomarker_names_ = list(scaled.columns)

        self.numeric_imputer_ = None
        self.numeric_scaler_ = None
        if self.numeric_covariates:
            numeric = frame.loc[:, list(self.numeric_covariates)].apply(_numeric_measurements)
            _require_numeric_covariate_coverage(numeric)
            self.numeric_imputer_ = SimpleImputer(strategy="median").fit(numeric)
            numeric_imputed = self.numeric_imputer_.transform(numeric)
            self.numeric_scaler_ = StandardScaler().fit(numeric_imputed)

        self.categorical_imputer_ = None
        self.categorical_encoder_ = None
        self.encoded_categorical_names_ = []
        if self.categorical_covariates:
            categorical = frame.loc[:, list(self.categorical_covariates)].astype("object")
            categorical = categorical.where(pd.notna(categorical), np.nan)
            self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY).fit(categorical)
            categorical_filled = self.categorical_imputer_.transform(categorical).astype(str)
            kwargs = {"handle_unknown": "ignore"}
            try:
                self.categorical_encoder_ = OneHotEncoder(sparse_output=False, **kwargs)
            except TypeError:
                self.categorical_encoder_ = OneHotEncoder(sparse=False, **kwargs)
            encoded = self.categorical_encoder_.fit(categorical_filled)
            self.encoded_categorical_names_ = [str(name) for name in encoded.get_feature_names_out(list(self.categorical_covariates))]
        self.covariate_feature_names_ = list(self.numeric_covariates) + self.encoded_categorical_names_
        self.feature_names_out_ = self.selected_biomarker_names_ + self.covariate_feature_names_
        names = pd.Index(self.feature_names_out_)
        if names.has_duplicates:
            collisions = names[names.duplicated()].unique().tolist()
            raise ValueError(f"Preprocessing output feature names collide: {collisions}")
        self.feature_roles_out_ = {
            **{name: "BIOMARKER" for name in self.selected_biomarker_names_},
            **{name: "COVARIATE" for name in self.covariate_feature_names_},
        }
        return self

    def transform(self, X):
        from core.preprocessing_cache import reuse_transform

        return reuse_transform(self, RoleAwarePreprocessor._transform_with_fitted_state, X)

    def _transform_with_fitted_state(self, X):
        frame = self._validate_frame(X, fitting=False)
        biomarkers = frame.loc[:, list(self.biomarker_columns)].apply(_numeric_measurements)
        retained = self.missingness_filter_.transform(biomarkers)
        imputed = self.biomarker_imputer_.transform(retained)
        scaled = pd.DataFrame(
            self.biomarker_scaler_.transform(imputed), columns=imputed.columns, index=frame.index
        )
        if self.selector_ is not None:
            selected_values = self.selector_.transform(scaled)
            selected = pd.DataFrame(selected_values, columns=self.selected_biomarker_names_, index=frame.index)
        else:
            selected = scaled.loc[:, self.selected_biomarker_names_]
        pieces = [selected]
        if self.numeric_covariates:
            numeric = frame.loc[:, list(self.numeric_covariates)].apply(_numeric_measurements)
            values = self.numeric_scaler_.transform(self.numeric_imputer_.transform(numeric))
            pieces.append(pd.DataFrame(values, columns=list(self.numeric_covariates), index=frame.index))
        if self.categorical_covariates:
            categorical = frame.loc[:, list(self.categorical_covariates)].astype("object")
            values = self.categorical_encoder_.transform(self.categorical_imputer_.transform(categorical).astype(str))
            pieces.append(pd.DataFrame(values, columns=self.encoded_categorical_names_, index=frame.index))
        output = pd.concat(pieces, axis=1)
        return output.loc[:, self.feature_names_out_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)

    def biomarker_diagnostics(self, fold: int) -> pd.DataFrame:
        filt = self.missingness_filter_
        return pd.DataFrame(
            {
                "Feature": filt.feature_names_in_,
                "Role": "BIOMARKER",
                "Fold": int(fold),
                "TrainingMissingRate": [float(filt.missing_fraction_[name]) for name in filt.feature_names_in_],
                "AvailableTrainingSamples": [int(filt.available_count_[name]) for name in filt.feature_names_in_],
                "Retained": [name in set(filt.retained_features_) for name in filt.feature_names_in_],
                "ImputationMethodRequested": self.imputation,
                "ImputationMethodUsed": "median" if self.biomarker_imputer_.fallback_used_ else self.imputation,
                "ImputationFallbackReason": self.biomarker_imputer_.fallback_reason_,
            }
        )

    def _validate_frame(self, X, *, fitting: bool) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RoleAwarePreprocessor requires a pandas DataFrame with named features.")
        columns = pd.Index(map(str, X.columns))
        expected = list(self.biomarker_columns) + list(self.numeric_covariates) + list(self.categorical_covariates)
        expected_set = set(expected)
        if columns.has_duplicates or len(expected) != len(expected_set):
            raise ValueError("Model preprocessing requires unique feature names and roles.")
        supplied = set(columns)
        missing = [name for name in expected if name not in supplied]
        if missing:
            raise ValueError(f"Model input is missing fitted feature columns: {missing[:5]}")
        unexpected = [name for name in columns if name not in expected_set]
        if unexpected:
            raise ValueError(f"Model input has unexpected feature columns: {unexpected[:5]}")
        if fitting:
            self.feature_names_in_ = np.asarray(expected, dtype=object)
        elif hasattr(self, "feature_names_in_") and list(self.feature_names_in_) != expected:
            raise ValueError("Fitted raw feature axis disagrees with the preprocessing roles.")
        frame = X if X.columns.equals(columns) else X.set_axis(columns, axis=1)
        return frame if list(columns) == expected else frame.loc[:, expected]


def raw_role_preprocessor(estimator):
    """Return the named raw-axis owner, never the final estimator's transformed axis."""
    from sklearn.pipeline import Pipeline

    if isinstance(estimator, Pipeline) and estimator.steps:
        estimator = estimator.steps[0][1]
    return estimator if isinstance(estimator, RoleAwarePreprocessor) else None


def selector_for_method(method: str, *, task: str):
    try:
        from .publication_utils import BorutaProteinSelector, make_elasticnet_selector
    except ImportError:
        from publication_utils import BorutaProteinSelector, make_elasticnet_selector

    if method == "boruta":
        return BorutaProteinSelector(task=task, random_state=DEFAULT_RANDOM_STATE, max_iter=60, n_estimators=400)
    if method == "elasticnet":
        return make_elasticnet_selector(task=task)
    return None


def write_missingness_qc(
    prefix: str,
    X: pd.DataFrame,
    roles: FeatureRoles,
    fold_tables: Sequence[pd.DataFrame],
) -> pd.DataFrame:
    biomarkers = X.loc[:, list(roles.biomarkers)]
    overall = pd.DataFrame(
        {
            "Feature": biomarkers.columns.astype(str),
            "Role": "BIOMARKER",
            "OverallMissingRate": biomarkers.isna().mean().to_numpy(dtype=float),
            "OverallAvailableSamples": int(len(biomarkers)),
        }
    )
    folds = pd.concat(list(fold_tables), ignore_index=True) if fold_tables else pd.DataFrame()
    if not folds.empty:
        qc = folds.merge(overall, on=["Feature", "Role"], how="left")
        frequency = folds.groupby("Feature", as_index=False)["Retained"].mean().rename(columns={"Retained": "RetentionFrequency"})
        qc = qc.merge(frequency, on="Feature", how="left")
    else:
        qc = overall.assign(RetentionFrequency=np.nan)
    qc.to_csv(f"{prefix}_missingness_qc.csv", index=False)
    _plot_missingness_landscape(overall, f"{prefix}_missingness_landscape.png")
    if not folds.empty:
        _plot_retention_stability(folds, f"{prefix}_missingness_retention_stability.png")
    return qc


def _plot_missingness_landscape(overall: pd.DataFrame, output: str) -> None:
    configure_publication_plots()
    import matplotlib.pyplot as plt

    ordered = overall.sort_values("OverallMissingRate", ascending=False).reset_index(drop=True)
    x = np.arange(len(ordered))
    retained = ordered["OverallMissingRate"].le(MISSINGNESS_THRESHOLD).to_numpy()
    fig, ax = plt.subplots(figsize=(9.6, 5.2))
    ax.plot(x, ordered["OverallMissingRate"], color="#374151", linewidth=0.8, alpha=0.72)
    ax.scatter(x[retained], ordered.loc[retained, "OverallMissingRate"], s=9, color="#2A9D8F", alpha=0.82, label="At or below 50%", rasterized=True)
    ax.scatter(x[~retained], ordered.loc[~retained, "OverallMissingRate"], s=9, color="#D1495B", alpha=0.82, label="Above 50%", rasterized=True)
    ax.axhline(MISSINGNESS_THRESHOLD, color="#B23A48", linestyle="--", linewidth=1.3, label="50% threshold")
    removed = int((ordered["OverallMissingRate"] > MISSINGNESS_THRESHOLD).sum())
    rates = ordered["OverallMissingRate"].to_numpy(dtype=float)
    summary = (
        f"Features: {len(ordered):,}\n"
        f"At/below threshold: {len(ordered) - removed:,}  |  Above: {removed:,}\n"
        f"Median: {np.nanmedian(rates):.1%}  |  IQR: "
        f"{np.nanpercentile(rates, 25):.1%}-{np.nanpercentile(rates, 75):.1%}"
    )
    ax.set(title="Feature Missingness Landscape", xlabel="Biomarkers ranked by descriptive missingness", ylabel="Overall missing rate")
    ax.text(0.99, 0.96, summary, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "#D1D5DB", "alpha": 0.92, "pad": 5})
    ax.set_ylim(0, 1.02)
    ax.set_xlim(-max(1, len(ordered) * 0.01), max(1, len(ordered) - 1) + max(1, len(ordered) * 0.01))
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=8.5)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def _plot_retention_stability(folds: pd.DataFrame, output: str) -> None:
    configure_publication_plots()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    matrix = folds.pivot_table(index="Feature", columns="Fold", values="Retained", aggfunc="first")
    frequency = matrix.mean(axis=1)
    order = (
        pd.DataFrame({"frequency": frequency, "feature": matrix.index.astype(str)}, index=matrix.index)
        .sort_values(["frequency", "feature"], ascending=[False, True])
        .index
    )
    matrix = matrix.loc[order]
    frequency = frequency.loc[order]
    height = min(12.0, max(5.4, 4.8 + 0.004 * len(matrix)))
    fig = plt.figure(figsize=(10.2, height))
    grid = fig.add_gridspec(1, 2, width_ratios=[5.2, 1.15], wspace=0.08)
    ax = fig.add_subplot(grid[0, 0])
    frequency_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set(title="Fold-local Feature Retention Stability", xlabel="Outer fold", ylabel="Biomarkers ordered by retention frequency")
    ax.set_xticks(np.arange(matrix.shape[1]), [str(value) for value in matrix.columns])
    ax.set_yticks([])
    frequency_ax.barh(np.arange(len(frequency)), frequency.to_numpy(dtype=float), color="#35618D", height=1.0)
    frequency_ax.set_xlim(0, 1)
    frequency_ax.set_xlabel("Retention\nfrequency")
    frequency_ax.set_yticks([])
    frequency_ax.grid(axis="x", color="#E5E7EB", linewidth=0.6)
    frequency_ax.invert_yaxis()
    complete = int(np.isclose(frequency, 1.0).sum())
    variable = int(((frequency > 0) & (frequency < 1)).sum())
    removed = int(np.isclose(frequency, 0.0).sum())
    fig.text(0.5, 0.01, f"Always retained: {complete:,}  |  Fold-variable: {variable:,}  |  Always removed: {removed:,}", ha="center", fontsize=8.5)
    ax.legend(
        handles=[
            Patch(facecolor=plt.get_cmap("RdYlGn")(0.0), label="Removed"),
            Patch(facecolor=plt.get_cmap("RdYlGn")(1.0), label="Retained"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        ncol=2,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, bottom=0.10)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_identity_csv(path, identities, *, converters=None, **kwargs) -> pd.DataFrame:
    """Keep CSV identity tokens verbatim; only empty fields are missing."""
    source = Path(path)
    if source.is_file():
        with source.open(newline="", encoding="utf-8-sig") as handle:
            header = next(csv.reader(handle), [])
        if not header or len(set(header)) != len(header):
            raise ValueError(f"Missing or duplicate CSV columns: {source}")

    def identity(token):
        return token if token.strip() else None

    parsers = {**(converters or {}), **dict.fromkeys(identities, identity)}
    if isinstance(kwargs.get("dtype"), dict):
        kwargs["dtype"] = {column: dtype for column, dtype in kwargs["dtype"].items() if column not in parsers}
    return pd.read_csv(path, converters=parsers, **kwargs)


def model_sample_ids(frame: pd.DataFrame) -> pd.Series:
    if "SampleID" not in frame:
        return pd.Series([f"Sample_{i + 1}" for i in range(len(frame))], index=frame.index, dtype=object)
    ids = frame["SampleID"]
    if ids.isna().any() or ids.astype(str).str.strip().eq("").any() or ids.astype(str).duplicated().any():
        raise ValueError("SampleID values must be non-missing, non-blank and unique.")
    return ids.astype(str)


def fitted_sample_frame(frame: pd.DataFrame, sample_ids, input_path) -> pd.DataFrame:
    """Record only source-issued IDs, without changing the fit or feature axis."""
    result = frame.copy(deep=False)
    if isinstance(sample_ids, pd.Series) and not sample_ids.index.equals(frame.index):
        raise ValueError("Fitted sample identities do not follow the development row order.")
    ids = None if sample_ids is None else tuple(sample_ids)
    result.attrs["biomarkerml_fitted_samples"] = {
        "input_sha256": file_sha256(input_path), "ids": ids, "index": tuple(frame.index),
    }
    read_fitted_sample_identity(result)
    return result


def read_fitted_sample_identity(frame):
    """A historical index is not an original sample identifier."""
    record = getattr(frame, "attrs", {}).get("biomarkerml_fitted_samples")
    if record is None:
        return None
    if (not isinstance(record, dict) or not isinstance(record.get("input_sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["input_sha256"])
            or record.get("index") != tuple(frame.index)):
        raise ValueError("Invalid fitted sample identity or development row order.")
    ids = record.get("ids")
    if ids is not None and (
        not isinstance(ids, tuple) or len(ids) != len(frame)
        or any(not isinstance(value, str) or not value.strip() for value in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Missing, duplicate or misaligned fitted SampleIDs.")
    return record


_POSITIVE_SHAP_FLAGS = ("HasPositiveTrueSHAPEvidence", "HasPositiveFoldTrueSHAPEvidence",
                        "HasPositiveFinalTrueSHAPEvidence")


def read_protein_evidence(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read scientific metadata explicitly without coercing numerical evidence."""
    keys = ("Protein", "Feature", "Source", "Target", "ConnectedSeedProtein", "SelectedProtein",
            "CoexpressedProtein", "ProteinA", "ProteinB", "SampleID", "InputSHA256", "ClassName", "ClassFigureKey",
            "GeneSymbol", "DisplayFeature", "DisplayLabel", "UniProtID", "EntrezID", "STRINGID", "STRINGPreferredName",
            "SourceSTRINGID", "TargetSTRINGID", "ExpandedProtein", "TopHubProtein", "Model", "FoldKey",
            "SupportingModels", "ImportanceSource", "Importance_Source", "AttributionSource")
    text = ("AttributionScale", "FeatureRole", "FoldAttributionScale", "FinalAttributionScale")
    flags = ("IsTrueSHAP", *_POSITIVE_SHAP_FLAGS)
    table = read_identity_csv(path, keys, dtype=dict.fromkeys((*text, *flags), "string"))
    present = [name for name in flags if name in table]
    recheck = [name for name in present if table[name].isna().any()]
    if recheck:
        # Recover raw boolean tokens without changing default NA handling for numerical columns.
        raw = pd.read_csv(path, usecols=recheck, dtype="string", keep_default_na=False)
        if not raw.index.equals(table.index):
            raise ValueError(f"CSV row alignment changed while reading boolean evidence in '{path}'.")
    for name in present:
        tokens = table[name]
        if name in recheck:
            if not raw[name].where(tokens.notna()).equals(tokens):
                raise ValueError(f"{name} tokens changed while reading boolean evidence in '{path}'.")
            tokens = raw[name]
        values = {"": None, "true": True, "false": False}
        if name == "IsTrueSHAP":
            values.update({"1": True, "1.0": True, "yes": True, "0": False, "0.0": False, "no": False})
        normalized = tokens.str.strip().str.casefold()
        invalid = ~normalized.isin(values)
        if invalid.any():
            token = tokens.loc[invalid].iloc[0]
            raise ValueError(f"Invalid {name} boolean token {token!r} in '{path}'.")
        table[name] = normalized.map(values).astype("boolean")
    return table


def read_per_class_shap_evidence(path: str | os.PathLike[str], *, allow_annotation_only=False) -> pd.DataFrame:
    """Validate the shared class/feature evidence used by publication and PDF."""
    table = read_protein_evidence(path)
    if allow_annotation_only and "GeneSymbol" in table and not {"ClassName", "MeanSHAP"} & set(table):
        return pd.DataFrame()
    if table.empty or not {"Feature", "ClassName", "MeanSHAP"}.issubset(table):
        raise ValueError(f"Invalid per-class SHAP evidence: '{path}'.")
    if table[["Feature", "ClassName"]].isna().any().any() or table.duplicated(["Feature", "ClassName"]).any():
        raise ValueError(f"Missing or duplicate feature/class SHAP identity in '{path}'.")
    table["MeanSHAP"] = pd.to_numeric(table["MeanSHAP"], errors="raise")
    if not np.isfinite(table["MeanSHAP"].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite signed SHAP evidence in '{path}'.")
    if "MeanAbsSHAP" in table:
        absolute = pd.to_numeric(table["MeanAbsSHAP"], errors="raise")
        if not np.isfinite(absolute.to_numpy(dtype=float)).all() or absolute.lt(0).any():
            raise ValueError(f"Invalid mean absolute SHAP evidence in '{path}'.")
        table["MeanAbsSHAP"] = absolute
    if "ClassFigureKey" in table:
        mapping = table[["ClassFigureKey", "ClassName"]].drop_duplicates()
        if (mapping.isna().any().any() or mapping["ClassName"].duplicated().any()
                or mapping["ClassFigureKey"].astype(str).str.casefold().duplicated().any()):
            raise ValueError(f"Conflicting SHAP figure keys in '{path}'.")
    return table


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_fitted_artifacts(manifest_path, task, model, paths, *, metadata=None, declared_companions=()):
    """Check exact fitted inputs before deserializing; legacy artifacts lack digests."""
    manifest_path = Path(manifest_path)
    if metadata is None:
        if not manifest_path.is_file():
            return
        metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("task") != task or metadata.get("model") != model:
        raise ValueError(f"Incompatible fitted-artifact identity: '{manifest_path}'.")
    paths = [Path(path) for path in paths]
    companions = tuple(map(Path, declared_companions))
    _verify_fitted_availability(metadata, paths, manifest_path, model, optional=companions)
    if "fitted_artifact_sha256" not in metadata:
        return
    digests = metadata["fitted_artifact_sha256"]
    declared = metadata.get("artifacts")
    if not isinstance(digests, dict) or not isinstance(declared, list):
        raise ValueError(f"Invalid fitted-artifact provenance in '{manifest_path}'.")
    for path in dict.fromkeys((*paths, *(path for path in companions if path.name in declared))):
        if (path.name not in declared or path.name not in digests
                or not path.is_file() or digests[path.name] != file_sha256(path)):
            raise ValueError(f"{model}: fitted artifact is missing from provenance or has changed: '{path}'.")


def _verify_fitted_availability(metadata, paths, manifest_path, model, *, required=(), optional=()):
    declared = metadata.get("artifacts", [])
    final_fit = metadata.get("final_fit", {})
    if (not isinstance(declared, list) or not isinstance(final_fit, dict)
            or ("final_fit" in metadata and final_fit.get("status") not in MODEL_FIT_STATES)):
        raise ValueError(f"Invalid fitted-artifact availability in '{manifest_path}'.")
    unavailable = final_fit.get("status") in UNAVAILABLE_FIT_STATES
    if unavailable and (not isinstance(final_fit.get("reason"), str) or not final_fit["reason"].strip()):
        raise ValueError(f"Invalid unavailable fitted-artifact reason in '{manifest_path}'.")
    for path in (*paths, *optional):
        if unavailable and (path.name in declared or path.exists() or path.is_symlink()):
            raise ValueError(f"{model}: unavailable fit conflicts with declared or existing artifact '{path}'.")
    for path in (*paths, *optional):
        if (path.name in declared or (path in required and final_fit.get("status") == "available")) and not path.is_file():
            raise ValueError(f"{model}: missing declared fitted artifact '{path}'.")
    return unavailable


def require_declared_fitted_evidence(manifest_path, task, model, expected_paths, *, optional=()) -> bool:
    """Reject missing required reload inputs; return whether fitting was unavailable."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        return False
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify_fitted_artifacts(manifest_path, task, model, (), metadata=metadata)
    required = tuple(map(Path, expected_paths))
    return _verify_fitted_availability(metadata, required, manifest_path, model, required=required,
                                       optional=tuple(map(Path, optional)))



def imputation_fallback_reasons(fold_tables: Sequence[pd.DataFrame]) -> list[str]:
    reasons: set[str] = set()
    for table in fold_tables:
        if table is None or table.empty or "ImputationFallbackReason" not in table.columns:
            continue
        reasons.update(
            str(value)
            for value in table["ImputationFallbackReason"].dropna().tolist()
            if str(value).strip()
        )
    return sorted(reasons)

@contextmanager
def optional_fold_biomarkers(record: dict):
    """Record only verified structural absence, separately from the prediction."""
    from core.sample_feasibility import StructuralInfeasibility

    try:
        yield
    except StructuralInfeasibility as exc:
        if not str(exc).strip():
            raise ValueError("Unavailable fold biomarkers require a structural reason.") from exc
        record["biomarker_status"] = {"status": "structurally_unavailable", "reason": str(exc)}


def biomarker_fold_available(record: Mapping) -> bool:
    if record.get("status") not in MODEL_FIT_STATES:
        raise ValueError("Invalid OOF fold availability.")
    if "biomarker_status" not in record:
        return record["status"] == "available"
    evidence = record["biomarker_status"]
    if (record["status"] != "available" or not isinstance(evidence, Mapping)
            or evidence.get("status") != "structurally_unavailable"
            or not isinstance(evidence.get("reason"), str) or not evidence["reason"].strip()):
        raise ValueError("Invalid independent biomarker fold availability.")
    return False


def record_fold_artifacts(record: dict, prediction_file: str, biomarker_file: str) -> None:
    paths = {"predictions": prediction_file}
    if biomarker_fold_available(record):
        paths["biomarkers"] = biomarker_file
    elif Path(biomarker_file).exists() or Path(biomarker_file).is_symlink():
        raise ValueError(f"Unavailable biomarker fold has an unexpected artifact: '{biomarker_file}'.")
    record["artifacts"] = {kind: {"name": Path(path).name, "sha256": file_sha256(path)}
                           for kind, path in paths.items()}


def evaluation_coverage(folds: list[dict], *, reason: str = "") -> dict:
    valid = sum(record["status"] == "available" for record in folds)
    status = "UNAVAILABLE_OOF" if not valid else "COMPLETE_OOF" if valid == len(folds) else "PARTIAL_VALID_OOF"
    return {"status": status, "folds": folds, "reason": reason}


def outer_training_memberships(coverage: Mapping, context: str) -> dict[int, frozenset[str] | None]:
    """Resolve training IDs only from explicit membership or a declared complete CV partition."""
    records = coverage["folds"]
    rule = coverage.get("training_membership")
    if rule not in (None, "partition_complement"):
        raise ValueError(f"{context}: unsupported outer training membership rule.")
    held_out = {row["fold"]: frozenset(row["test_sample_ids"]) for row in records}
    universe = frozenset().union(*held_out.values())
    if (len(held_out) != len(records)
            or sum(len(row["test_sample_ids"]) for row in records) != len(universe)
            or any(not ids for ids in held_out.values())):
        raise ValueError(f"{context}: invalid or overlapping outer evaluation partition.")
    if rule == "partition_complement" and len(records) < 2:
        raise ValueError(f"{context}: complementary outer CV requires at least two folds.")
    training = {}
    for row in records:
        fold = row["fold"]
        complement = universe - held_out[fold]
        if "train_sample_ids" not in row:
            training[fold] = complement if rule == "partition_complement" else None
            continue
        ids = row["train_sample_ids"]
        if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError(f"{context}: malformed training membership in fold {fold}.")
        membership = frozenset(ids)
        if (len(membership) != len(ids) or not membership <= complement
                or (rule == "partition_complement" and membership != complement)):
            raise ValueError(f"{context}: training membership conflicts with the outer partition in fold {fold}.")
        training[fold] = membership
    return training


def write_fold_prediction_evidence(predictions: pd.DataFrame, records: list[dict],
                                   prefix: str, prediction_key: str, biomarker_key: str) -> None:
    for record in records:
        if record["status"] != "available":
            continue
        fold = record["fold"]
        name = f"{prefix}_{prediction_key}_fold{fold}_predictions.csv"
        rows = predictions.loc[predictions["Fold"].eq(fold)]
        if (rows.empty or not rows["SampleID"].is_unique
                or set(rows["SampleID"].astype(str)) != set(record["test_sample_ids"])):
            raise ValueError(f"{prediction_key}: held-out evidence does not match fold {fold}.")
        rows.to_csv(name, index=False)
        record_fold_artifacts(record, name, f"{prefix}_{biomarker_key}_fold{fold}_biomarkers.csv")


def write_reproducibility_manifest(
    output: str | os.PathLike[str],
    *,
    input_path: str | os.PathLike[str],
    task: str,
    model: str,
    seed: int,
    roles: FeatureRoles,
    imputation: str,
    final_hyperparameters: Mapping | None = None,
    artifacts: Sequence[str] = (),
    imputation_fallbacks: Sequence[str] = (),
    tuning_studies: Sequence[Mapping] = (),
    tuning_artifacts: Sequence[str] = (),
    probability_provenance: Mapping | None = None,
    evaluation_coverage: Mapping | None = None,
    final_fit: Mapping | None = None,
) -> None:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        revision = None
    versions = {}
    for package in ("numpy", "pandas", "sklearn", "optuna", "joblib"):
        try:
            module = __import__(package)
            versions[package] = getattr(module, "__version__", "unknown")
        except Exception:
            versions[package] = None
    source = Path(input_path)
    payload = {
        "schema_version": 1,
        "biomarkerml_version": BIOMARKERML_VERSION,
        "code_revision": revision,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "task": task,
        "model": model,
        "random_seed": int(seed),
        "python_version": platform.python_version(),
        "package_versions": versions,
        "input": {"name": source.name, "sha256": file_sha256(source)},
        "preprocessing": {
            "missingness_threshold": MISSINGNESS_THRESHOLD,
            "missingness_rule": "drop when training missing fraction > 0.50; retain at exactly 0.50",
            "imputation": imputation,
            "imputation_fallback_triggered": bool(imputation_fallbacks),
            "imputation_fallback_reasons": sorted({str(value) for value in imputation_fallbacks if str(value)}),
            "feature_roles": asdict(roles),
        },
        "final_hyperparameters": dict(final_hyperparameters or {}),
        "adaptive_tuning": [dict(study) for study in tuning_studies],
        "adaptive_tuning_artifacts": [str(value) for value in tuning_artifacts],
        "artifacts": [str(Path(value).name) for value in artifacts],
    }
    if probability_provenance is not None:
        payload["probability_provenance"] = dict(probability_provenance)
    if evaluation_coverage is not None:
        coverage = dict(evaluation_coverage)
        if coverage["status"] in {"COMPLETE_OOF", "PARTIAL_VALID_OOF"}:
            predictions = [Path(name) for name in artifacts if str(name).endswith("_predictions.csv")]
            if len(predictions) != 1 or predictions[0].name.endswith("_full_data_predictions.csv"):
                raise ValueError(f"{model}: available OOF must declare one aggregate prediction file.")
            prediction = predictions[0]
            coverage["aggregate_provenance"] = {"name": prediction.name, "sha256": file_sha256(prediction)}
            if task == "regression":
                coverage["target_evidence_dtype"] = "float64"
        payload["evaluation_coverage"] = coverage
    if final_fit is not None:
        payload["final_fit"] = dict(final_fit)
        if final_fit.get("status") == "available":
            fitted_files = [Path(name) for name in artifacts if str(name).endswith(".pkl")]
            payload["fitted_artifact_sha256"] = {path.name: file_sha256(path) for path in fitted_files}
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def verify_aggregate_oof_provenance(coverage: Mapping, path: Path, *, staged: bool = False) -> None:
    """Verify current aggregate evidence without requiring new fields in older manifests."""
    if "aggregate_provenance" not in coverage:
        return
    evidence = coverage["aggregate_provenance"]
    if (coverage.get("status") not in {"COMPLETE_OOF", "PARTIAL_VALID_OOF"}
            or not isinstance(evidence, Mapping) or evidence.get("name") != path.name
            or not path.is_file() or (path.is_symlink() and (not staged or path.resolve().name != path.name))
            or evidence.get("sha256") != file_sha256(path)):
        raise RuntimeError(f"Missing, altered or incompatible aggregate OOF artifact '{path}'.")
