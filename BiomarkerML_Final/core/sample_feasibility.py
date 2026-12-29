"""Explicit sample-size feasibility for scientific fitting boundaries."""

from copy import deepcopy
from fractions import Fraction
from numbers import Integral
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.utils import check_random_state


class StructuralInfeasibility(ValueError):
    """A fitting context has too few observations for a defined method."""


class RegressionLossOutOfRange(ValueError):
    """A required regression computation is not representable or numerically valid."""


UNAVAILABLE_FIT_STATES = frozenset({"structurally_unavailable", "numerically_unavailable"})
MODEL_FIT_STATES = UNAVAILABLE_FIT_STATES | {"available"}


def fit_unavailability(exc):
    if isinstance(exc, RegressionLossOutOfRange):
        return "numerically_unavailable"
    if isinstance(exc, StructuralInfeasibility):
        return "structurally_unavailable"
    raise TypeError("Expected an explicit fit availability exception.")


class _MLPValidationSplitRequired(Exception):
    """The native MLP holdout does not provide a defined validation score."""


def mlp_validation_fraction(y, requested, *, classification):
    """Reserve a usable, disjoint validation subset for sklearn early stopping."""
    n = len(y)
    if not 0 < requested < 1:
        raise ValueError("MLP validation fraction must be between zero and one.")
    if classification:
        labels = np.unique(y)
        if len(labels) < 2:
            raise StructuralInfeasibility("MLP classification requires at least two training classes.")
        minimum_train = len(labels)
        minimum_valid = 2  # Accuracy is defined without requiring every class in validation.
    else:
        minimum_valid, minimum_train = 2, 1  # Validation R2 needs at least two targets.
        values = np.asarray(y, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("MLP regression targets must be finite.")
        if np.unique(values).size < 2:
            raise StructuralInfeasibility("MLP validation R2 requires distinct target values.")
    if n < 2 + minimum_train:
        raise StructuralInfeasibility("MLP cannot retain independent training and validation samples.")
    requested_count = int(np.ceil(requested * n))
    count = min(max(requested_count, minimum_valid), n - minimum_train)
    return requested if count == requested_count else (count - 0.5) / n


def clone_for_mlp_epochs(estimator, epoch_budget):
    """Prepare one fresh estimator for a caller-controlled partial_fit loop."""
    return clone(estimator).set_params(
        early_stopping=False,
        # sklearn resolves random_state on each call; keep one advancing RNG.
        random_state=deepcopy(check_random_state(estimator.random_state)),
        n_iter_no_change=epoch_budget,
    )


class _SampleAwareMLP:
    def validation_plan(self, y, sample_weight=None):
        y = np.asarray(y)
        classification = isinstance(self, MLPClassifier)
        effective = mlp_validation_fraction(y, self.validation_fraction, classification=classification)
        weights = None if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if weights is not None and (weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("MLP sample weights must be aligned, finite and nonnegative.")
        positive = np.ones(len(y), dtype=bool) if weights is None else weights > 0
        train, valid = _mlp_validation_indices(y, positive, int(np.ceil(effective * len(y))),
                                               classification, self.random_state)
        return train, valid, weights

    def fit_with_validation_plan(self, X, y, plan):
        if self.solver != "adam" or self.warm_start or not self.early_stopping:
            raise ValueError("Isolated MLP preprocessing requires a fresh Adam early-stopping fit.")
        train, valid, weights = plan
        self._fit_explicit_validation(X, np.asarray(y), train, valid, weights, isinstance(self, MLPClassifier))
        self.effective_validation_fraction_ = len(valid) / len(y)
        self.validation_indices_ = valid.copy()
        self.training_indices_ = train.copy()
        self.validation_strategy_ = "explicit_preprocessing_isolation"
        return self

    def fit(self, X, y, **fit_params):
        requested = self.validation_fraction
        classification = isinstance(self, MLPClassifier)
        if not self.early_stopping or self.solver not in {"adam", "sgd"}:
            result = super().fit(X, y, **fit_params)
            self.effective_validation_fraction_ = None
            self.validation_strategy_ = "not_used"
            self.__dict__.pop("validation_indices_", None)
            return result
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != (X.shape[0] if hasattr(X, "shape") else len(X)):
            raise ValueError("Sample-aware MLP requires aligned one-dimensional targets.")
        effective = mlp_validation_fraction(y, requested, classification=classification)
        weights = fit_params.get("sample_weight")
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.shape != y.shape or not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("MLP sample weights must be aligned, finite and nonnegative.")
        positive = np.ones(len(y), dtype=bool) if weights is None else weights > 0
        train, valid = _mlp_validation_indices(y, positive, int(np.ceil(effective * len(y))),
                                               classification, self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        self._early_stop_class_totals = dict(zip(classes, counts)) if classification else None
        self._checking_validation_score = True
        try:
            self.validation_fraction = effective
            try:
                # Zero-weight rows can make a native fit invalid before scoring.
                if not positive.all() or (classification and counts.min() < 2):
                    raise _MLPValidationSplitRequired
                result = super().fit(X, y, **fit_params)
            except _MLPValidationSplitRequired:
                if self.solver != "adam" or self.warm_start:
                    raise ValueError("Explicit MLP validation requires a fresh Adam fit.") from None
                if fit_params.keys() - {"sample_weight"}:
                    raise TypeError(f"Unsupported MLP fit parameters: {sorted(fit_params.keys() - {'sample_weight'})}.")
                self._fit_explicit_validation(X, y, train, valid, weights, classification)
                self.effective_validation_fraction_ = len(valid) / len(y)
                self.validation_indices_ = valid.copy()
                self.validation_strategy_ = "explicit"
                return self
        finally:
            self.validation_fraction = requested
            self.__dict__.pop("_early_stop_class_totals", None)
            self.__dict__.pop("_checking_validation_score", None)
        self.__dict__.pop("validation_indices_", None)
        self.effective_validation_fraction_ = effective
        self.validation_strategy_ = "sklearn"
        return result

    def _score(self, X, y, *args, **kwargs):
        # Supported sklearn hook: _fit_stochastic scores its decoded holdout via
        # _score(X_val, y_val[, sample_weight]) before checkpoint selection.
        if getattr(self, "_checking_validation_score", False):
            totals = self._early_stop_class_totals
            if totals is not None:
                classes, counts = np.unique(y, return_counts=True)
                if any(label not in totals or count > totals[label] for label, count in zip(classes, counts)):
                    raise ValueError("MLP validation labels do not match fitting labels.")
                if any(count == totals[label] for label, count in zip(classes, counts)):
                    raise _MLPValidationSplitRequired("MLP holdout removed a training class.")
            elif np.unique(y).size < 2:
                raise _MLPValidationSplitRequired("MLP holdout R2 is undefined for constant targets.")
        value = super()._score(X, y, *args, **kwargs)
        if getattr(self, "_checking_validation_score", False) and not np.isfinite(value):
            raise ValueError("Native MLP validation produced a non-finite score.")
        return value

    def _fit_explicit_validation(self, X, y, train, valid, weights, classification):
        if not isinstance(self.max_iter, Integral) or self.max_iter < 1:
            raise ValueError("MLP maximum iterations must be a positive integer.")

        def take(indices):
            if hasattr(X, "iloc"):
                return X.iloc[indices]
            return (X if hasattr(X, "shape") else np.asarray(X))[indices]

        candidate = clone_for_mlp_epochs(self, self.max_iter)
        if weights is not None:
            train = train[weights[train] > 0]
        X_train, X_valid = take(train), take(valid)
        params = {"classes": np.unique(y)} if classification else {}
        if weights is not None:
            params["sample_weight"] = weights[train]
        score = accuracy_score if classification else r2_score
        scoring_params = {} if classification else {"force_finite": False}
        val_weight = None if weights is None else weights[valid]
        best, stale, history = -np.inf, 0, []
        for _ in range(self.max_iter):
            candidate.partial_fit(X_train, y[train], **params)
            predicted = candidate.predict(X_valid)
            if not classification and val_weight is None:
                value = regression_r2(y[valid], predicted)
                if np.isnan(value) and np.unique(y[valid]).size >= 2:
                    raise RegressionLossOutOfRange("Required MLP validation R2 is outside float64 range.")
            else:
                value = float(score(y[valid], predicted, sample_weight=val_weight, **scoring_params))
            if not np.isfinite(value):
                raise ValueError("Explicit MLP validation produced a non-finite score.")
            history.append(value)
            stale = stale + 1 if value < best + self.tol else 0
            if value > best:
                best = value
                coefs = [array.copy() for array in candidate.coefs_]
                intercepts = [array.copy() for array in candidate.intercepts_]
            if stale > self.n_iter_no_change:
                break
        else:
            warnings.warn(f"Stochastic Optimizer: Maximum iterations ({self.max_iter}) reached "
                          "and the optimization hasn't converged yet.", ConvergenceWarning, stacklevel=2)
        parameters = self.get_params(deep=False)
        self.__dict__.update({key: value for key, value in vars(candidate).items() if key not in parameters})
        self.coefs_, self.intercepts_ = coefs, intercepts
        self._best_coefs, self._best_intercepts = coefs, intercepts
        self.n_iter_ = len(history)
        self.validation_scores_, self.best_validation_score_, self.best_loss_ = history, best, None
        self._no_improvement_count = stale


def _mlp_validation_indices(y, positive, count, classification, random_state):
    order = deepcopy(check_random_state(random_state)).permutation(len(y))
    eligible = order[positive[order]]
    if classification:
        labels, counts = np.unique(y, return_counts=True)
        if positive.all() and counts.min() >= 2 and count >= len(labels):
            train, valid, _, _ = classification_validation_split(
                np.arange(len(y)), y, random_state=deepcopy(check_random_state(random_state)),
                test_fraction=(count - 0.5) / len(y))
            return train, valid
        reserved = []
        for label in labels:
            indices = eligible[y[eligible] == label]
            if not len(indices):
                raise StructuralInfeasibility("MLP training requires positive weight in every class.")
            reserved.append(indices[0])
        pool = order[~np.isin(order, reserved)]
        positive_pool = pool[positive[pool]]
        if len(pool) < 2 or not len(positive_pool):
            raise StructuralInfeasibility("MLP cannot reserve a scored holdout without losing a class.")
        first, train_reserved = positive_pool[:1], reserved
    else:
        if len(eligible) < 3 or np.unique(y[eligible]).size < 2:
            raise StructuralInfeasibility("MLP R2 needs two distinct positively weighted validation targets and training evidence.")
        a = eligible[0]
        b = eligible[y[eligible] != y[a]][0]
        first = np.array([a, b])
        train_reserved = eligible[~np.isin(eligible, first)][:1]
    remainder = order[~np.isin(order, [*first, *train_reserved])]
    valid = np.concatenate([first, remainder[:max(0, count - len(first))]])
    train = order[~np.isin(order, valid)]
    return train, valid


class SampleAwareMLPClassifier(_SampleAwareMLP, MLPClassifier):
    pass


class SampleAwareMLPRegressor(_SampleAwareMLP, MLPRegressor):
    pass


class ValidationIsolatedPipeline(Pipeline):
    """Keep ordinary fitted Pipeline access while isolating nested validation."""

    def fit(self, X, y=None, **params):
        self._validate_steps()
        final_name, estimator = self.steps[-1]
        if (not isinstance(estimator, (SampleAwareCalibratedClassifierCV, _SampleAwareMLP))
                or isinstance(estimator, _SampleAwareMLP) and not estimator.early_stopping):
            return super().fit(X, y, **params)
        weight_name = f"{final_name}__sample_weight"
        if params.keys() - {weight_name}:
            raise TypeError(f"Unsupported isolated pipeline fit parameters: {sorted(params.keys() - {weight_name})}")
        weights = params.get(weight_name)
        preprocessing = Pipeline([(name, clone(step)) for name, step in self.steps[:-1]])
        if isinstance(estimator, SampleAwareCalibratedClassifierCV):
            if estimator.ensemble is not False:
                raise ValueError("Isolated calibration requires ensemble=False.")
            calibrated = clone(estimator)
            calibrated.estimator = Pipeline([*preprocessing.steps, ("svm", clone(estimator.estimator))])
            fit_params = {} if weights is None else {"sample_weight": weights, "svm__sample_weight": weights}
            calibrated.fit(X, y, **fit_params)
            if len(calibrated.calibrated_classifiers_) != 1:
                raise ValueError("Expected one full-training fitted estimator for ensemble=False calibration.")
            fitted = calibrated.calibrated_classifiers_[0].estimator
            if not isinstance(fitted, Pipeline):
                raise ValueError("Calibration did not retain its fitted preprocessing pipeline.")
            # The sigmoid was fitted to held-out scores; inference uses this one
            # full-training base estimator with exactly its fitted preprocessing.
            self.steps = [*fitted.steps[:-1], (final_name, calibrated)]
            calibrated.calibrated_classifiers_[0].estimator = fitted.steps[-1][1]
            calibrated.estimator = clone(estimator.estimator)
            calibrated.n_features_in_ = fitted.steps[-1][1].n_features_in_
            calibrated.__dict__.pop("feature_names_in_", None)
            if hasattr(fitted.steps[-1][1], "feature_names_in_"):
                calibrated.feature_names_in_ = fitted.steps[-1][1].feature_names_in_.copy()
            self.preprocessing_fit_scope_ = "calibration_training_folds_and_full_training_final_estimator"
        else:
            plan = estimator.validation_plan(y, weights)
            train = plan[0]
            if plan[2] is not None:
                train = train[plan[2][train] > 0]
            take = X.iloc[train] if hasattr(X, "iloc") else np.asarray(X)[train]
            preprocessing.fit(take, np.asarray(y)[train])
            transformed = preprocessing.transform(X)
            estimator.fit_with_validation_plan(transformed, y, plan)
            self.steps = [*preprocessing.steps, (final_name, estimator)]
            self.preprocessing_fit_scope_ = "internal_training_partition"
        return self

    def check_training_feasibility(self, X, y):
        """Check sample/coverage constraints before comparing tuning candidates."""
        estimator = self.steps[-1][1]
        preprocessing = Pipeline(self.steps[:-1])
        if isinstance(estimator, SampleAwareCalibratedClassifierCV):
            calibration_pipeline_fold_count(preprocessing, X, y, estimator.cv)
            partitions = [np.arange(len(y))]
        elif isinstance(estimator, _SampleAwareMLP):
            partitions = [estimator.validation_plan(y)[0]]
        else:
            return
        for train in partitions:
            require_pipeline_coverage(preprocessing, X, train)


def require_pipeline_coverage(pipeline, X, train):
    from core.data_contracts import _require_preprocessing_coverage, FeatureRoles

    preprocessor = pipeline.named_steps.get("preprocessor")
    if preprocessor is not None and hasattr(preprocessor, "biomarker_columns"):
        roles = FeatureRoles(None, "Label", tuple(preprocessor.biomarker_columns),
                             tuple(preprocessor.numeric_covariates) + tuple(preprocessor.categorical_covariates),
                             tuple(preprocessor.numeric_covariates), tuple(preprocessor.categorical_covariates))
        _require_preprocessing_coverage(X.iloc[train], roles)


def calibration_pipeline_fold_count(pipeline, X, y, requested):
    maximum = calibration_fold_count(y, requested)
    for folds in range(maximum, 1, -1):
        try:
            for train, _ in StratifiedKFold(n_splits=folds).split(X, y):
                require_pipeline_coverage(pipeline, X, train)
        except StructuralInfeasibility:
            continue
        return folds
    raise StructuralInfeasibility("No calibration fold count retains training-only feature coverage.")


def minimum_training_feature_count(preprocessor, X, y, splits):
    widths = []
    labels = np.asarray(y)
    for train, _ in splits:
        X_train = X.iloc[train] if hasattr(X, "iloc") else np.asarray(X)[train]
        fitted = clone(preprocessor).fit(X_train, labels[train])
        names = fitted.get_feature_names_out()
        if len(names) < 1:
            raise StructuralInfeasibility("A training fold has no transformed features.")
        widths.append(len(names))
    if not widths:
        raise StructuralInfeasibility("No inner training folds are available.")
    return min(widths)


def _needs_exact_reduction(*arrays):
    """Detect unsafe squaring, including a tiny value beside a large matched pair."""
    for values in arrays:
        if not len(values):
            continue
        exponents = np.frexp(values)[1]
        if exponents.max() > 450 or exponents.min() < -450:
            return True
    return False


def _finite_ratio(value, *, root=False):
    """Round an exact result only at its own output scale, or mark it unavailable."""
    from math import ldexp, sqrt

    if not value:
        return 0.
    try:
        if root:
            # Normalize the rational before taking its root; the square itself
            # need not be representable even when its root is.
            shift = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
            result = ldexp(sqrt(float(value / Fraction(2) ** (2 * shift))), shift)
        else:
            result = float(value)
    except OverflowError:
        return float("nan")
    return result if result else float("nan")


def summarize_fold_metric(values):
    numbers = np.asarray(values, dtype=float)
    if numbers.ndim != 1 or np.isinf(numbers).any():
        raise ValueError("Fold metric evidence must be one-dimensional and cannot contain infinity.")
    valid = numbers[np.isfinite(numbers)]
    count = len(valid)
    if count < 2:
        return (float(valid[0]) if count else np.nan), np.nan, count
    # Fold lists are short. Exact centering avoids cancellation at large offsets.
    observations = [Fraction(x) for x in valid.tolist()]
    mean = sum(observations) / count
    variance = sum((x - mean) ** 2 for x in observations) / (count - 1)
    return _finite_ratio(mean), _finite_ratio(variance, root=True), count


def _regression_vectors(y_true, y_pred):
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or predicted.ndim != 1 or truth.shape != predicted.shape:
        raise ValueError("R2 requires aligned one-dimensional targets and predictions.")
    if not np.isfinite(truth).all():
        raise ValueError("Regression targets must be finite.")
    if not np.isfinite(predicted).all():
        raise RegressionLossOutOfRange("Regression predictions must be finite.")
    return truth, predicted


def _exact_regression_scores(truth, predicted):
    observed = [Fraction(x) for x in truth.tolist()]
    n = len(observed)
    residuals = [x - Fraction(y) for x, y in zip(observed, predicted.tolist())]
    sse = sum(x * x for x in residuals)
    sst = sum(x * x for x in observed) - sum(observed) ** 2 / n
    return {"MSE": _finite_ratio(sse / n), "RMSE": _finite_ratio(sse / n, root=True),
            "MAE": _finite_ratio(sum(map(abs, residuals)) / n),
            "R2": _finite_ratio((sst - sse) / sst) if sst else np.nan}


def regression_r2(y_true, y_pred):
    truth, predicted = _regression_vectors(y_true, y_pred)
    if len(truth) < 2 or np.all(truth == truth[0]):
        return float("nan")
    if _needs_exact_reduction(truth, predicted):
        return _exact_regression_scores(truth, predicted)["R2"]
    # A rounded target mean may dominate a very small spread. Near equal
    # sums of squares also need subtraction before division, not 1 - round(1).
    if np.ptp(truth) <= np.sqrt(np.finfo(float).eps) * np.max(np.abs(truth)):
        return _exact_regression_scores(truth, predicted)["R2"]
    result = float(r2_score(truth, predicted, force_finite=False))
    if not np.isfinite(result) or abs(result) <= len(truth) * np.finfo(float).eps:
        return _exact_regression_scores(truth, predicted)["R2"]
    return result


def regression_oof_scores(y_true, y_pred, *, include_mse=False):
    """Each statistic is available independently of the range of the others."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    truth, predicted = _regression_vectors(y_true, y_pred)
    if not len(truth):
        raise ValueError("Regression OOF requires at least one observation.")
    if _needs_exact_reduction(truth, predicted):
        scores = _exact_regression_scores(truth, predicted)
    else:
        mse = float(mean_squared_error(truth, predicted))
        scores = {"MSE": mse, "RMSE": float(np.sqrt(mse)),
                  "MAE": float(mean_absolute_error(truth, predicted)),
                  "R2": regression_r2(truth, predicted)}
    if not include_mse:
        scores.pop("MSE")
    return scores


def regression_validation_loss(truth, predicted, *, root):
    """Keep the native validation reduction unless its dtype cannot safely square."""
    from sklearn.metrics import mean_squared_error

    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if predicted.ndim == 2 and predicted.shape[1] == 1:
        predicted = predicted[:, 0]
    actual, fitted = _regression_vectors(truth, predicted)
    if not len(actual):
        raise ValueError("Empty regression validation fold.")
    if _needs_exact_reduction(actual, fitted):
        loss = _exact_regression_scores(actual, fitted)["RMSE" if root else "MSE"]
        if not np.isfinite(loss):
            raise RegressionLossOutOfRange("Required regression validation loss is outside float64 range.")
        return loss
    if np.result_type(truth, predicted) == np.float32:
        # Float32 SSE can overflow even with finite, representable errors.
        errors = np.abs(actual - fitted)
        info = np.finfo(np.float32)
        if (np.max(errors) >= np.sqrt(info.max / len(errors))
                or np.any((errors > 0) & (errors < np.sqrt(info.tiny)))):
            truth, predicted = actual, fitted
    mse = mean_squared_error(truth, predicted)
    return float(np.sqrt(mse) if root else mse)


def regression_target_dispersion(y, *, root):
    """Population SD or variance used solely as the existing Optuna scale floor."""
    values = np.asarray(y)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid regression target scale.")
    wide = values.astype(float, copy=False)
    extreme = _needs_exact_reduction(wide)
    # A rounded mean at a large offset can double the variance of two
    # adjacent observations. Center exactly in that regime.
    magnitude = np.max(np.abs(wide))
    if extreme or np.ptp(wide) <= np.sqrt(np.finfo(float).eps) * magnitude:
        if np.all(wide == wide[0]):
            return 0.
        data = [Fraction(x) for x in wide.tolist()]
        mean = sum(data) / len(data)
        scale = _finite_ratio(sum((x - mean) ** 2 for x in data) / len(data), root=root)
        if not np.isfinite(scale):
            raise RegressionLossOutOfRange("Regression target dispersion is outside float64 range.")
        return scale
    if values.dtype == np.float32:
        info = np.finfo(np.float32)
        if (magnitude >= np.sqrt(info.max / len(values)) / 2
                or np.ptp(wide) <= max(np.sqrt(info.tiny), np.sqrt(info.eps) * magnitude)):
            values = wide
    return float(np.std(values) if root else np.var(values))


def neural_regression_targets(values):
    """Narrow only the model's fitting targets, never its original OOF evidence."""
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError("Regression Label values must be finite.")
    if np.any(np.abs(values.astype(float, copy=False)) > np.finfo(np.float32).max):
        raise RegressionLossOutOfRange("Regression fitting targets are outside neural float32 range.")
    narrowed = values.astype(np.float32, copy=False)
    if np.any((values != 0) & (narrowed == 0)):
        raise RegressionLossOutOfRange("Nonzero regression fitting targets are below neural float32 range.")
    return narrowed


def neural_regression_mse(criterion, predicted, observed):
    """Keep the native reduction unless its residual squares risk range loss."""
    import torch

    loss = criterion(predicted, observed)
    if loss.dtype == torch.float64:
        value = loss.item()
        widen = not np.isfinite(value) or (value == 0 and predicted.ne(observed).any())
    else:
        tiny = torch.finfo(loss.dtype).tiny
        # Transfer the native loss and its range flag together. The flag is
        # independent of the aggregate: individual squares may disappear.
        with torch.no_grad():
            unsafe = (predicted.ne(observed) & ((predicted - observed).abs() < tiny ** .5)).any()
            if loss.is_cuda:
                value, unsafe = torch.stack((loss.detach(), unsafe.to(loss.dtype))).tolist()
            else:
                value, unsafe = loss.item(), unsafe.item()
        widen = not np.isfinite(value) or unsafe or 0 < value < tiny
    if widen:
        if not observed.isfinite().all():
            raise ValueError("Non-finite supervised neural regression targets.")
        if not predicted.isfinite().all():
            raise RegressionLossOutOfRange("Non-finite supervised neural regression predictions.")
        loss = criterion(predicted.double(), observed.double())
        value = loss.item()
        if not np.isfinite(value) or (value == 0 and predicted.ne(observed).any()):
            raise RegressionLossOutOfRange("Required supervised neural regression MSE is outside float64 range.")
    return loss, value


def _require_finite_neural_tensors(tensors, context, kind):
    import torch

    checks = {}
    with torch.no_grad():
        for tensor in tensors:
            if torch.is_tensor(tensor) and tensor.is_floating_point():
                checks.setdefault(tensor.device, []).append(tensor.isfinite().all())
        if any(not torch.stack(flags).all().item() for flags in checks.values()):
            raise RegressionLossOutOfRange(f"{context}: non-finite {kind}.")


def neural_regression_optimizer_step(optimizer, loss, value, *, context):
    """Do not update on invalid gradients or return a contaminated Adam state."""
    if not np.isfinite(value):
        raise RegressionLossOutOfRange(f"{context}: non-finite training loss.")
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    loss.backward()
    updated = [p for p in parameters if p.grad is not None]
    _require_finite_neural_tensors((p.grad for p in updated), context, "gradient before optimizer update")
    optimizer.step()
    # Adam's second moment can overflow while the parameter stays finite.
    _require_finite_neural_tensors(
        (tensor for p in updated for tensor in (p, *optimizer.state.get(p, {}).values())),
        context, "parameter or optimizer state after update",
    )


def validate_neural_regression_checkpoint(module, training, validation, *, context):
    if not np.isfinite([training, validation]).all():
        raise RegressionLossOutOfRange(f"{context}: non-finite training or validation loss.")
    _require_finite_neural_tensors(
        (*module.parameters(), *module.buffers()), context, "checkpoint parameter or buffer",
    )


def ordered_oof_membership(fold_ids, fold_indices):
    """Return sample order and original fold IDs for successful held-out folds."""
    if not fold_ids or len(fold_ids) != len(fold_indices) or len(set(fold_ids)) != len(fold_ids):
        raise ValueError("OOF fold identities must be nonempty, unique and aligned.")
    indices = [np.asarray(values) for values in fold_indices]
    if any(values.ndim != 1 or not len(values) or values.dtype.kind not in "iu" or (values < 0).any()
           for values in indices):
        raise ValueError("OOF sample indices must be nonempty nonnegative integer vectors.")
    combined = np.concatenate(indices)
    if len(np.unique(combined)) != len(combined):
        raise ValueError("OOF sample indices must be unique across folds.")
    folds = np.concatenate([np.full(len(values), fold, dtype=int) for fold, values in zip(fold_ids, indices)])
    order = np.argsort(combined)
    return order, combined[order], folds[order]


def training_batch_size(n_samples, requested, *modules):
    import torch.nn as nn

    if requested < 1:
        raise ValueError("Requested training batch size must be positive.")
    if n_samples < 1:
        raise StructuralInfeasibility("Training requires a nonempty dataset.")
    has_batchnorm = any(isinstance(layer, nn.BatchNorm1d) for module in modules for layer in module.modules())
    if has_batchnorm and n_samples < 2:
        raise StructuralInfeasibility("Batch normalization requires at least two training samples.")
    return min(n_samples, max(2 if has_batchnorm else 1, requested))


def training_loader_options(n_samples, requested, *modules):
    """Keep standard batches unless a small remainder needs preserving."""
    import torch.nn as nn

    batch = training_batch_size(n_samples, requested, *modules)
    batchnorm = any(isinstance(layer, nn.BatchNorm1d) for module in modules for layer in module.modules())
    remainder = n_samples % batch
    if batchnorm and remainder == 1:
        smaller = (size for size in range(batch - 1, 1, -1) if n_samples % size != 1)
        batch = next(smaller, None)
        if batch is None:
            batch = next(size for size in range(3, n_samples + 1) if n_samples % size != 1)
        return {"batch_size": batch, "shuffle": True, "drop_last": False}
    if remainder and n_samples < 2 * batch:
        return {"batch_size": batch, "shuffle": True, "drop_last": False}
    return {"batch_size": batch, "shuffle": True, "drop_last": True}


def stratified_fold_count(y, requested=5):
    if not isinstance(requested, int) or requested < 2:
        raise ValueError("Stratified CV requires an integer fold count of at least two.")
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("Stratified CV labels must be one-dimensional.")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or np.min(counts) < 2:
        raise StructuralInfeasibility("Stratified CV requires at least two observations in each of two classes.")
    return min(requested, int(np.min(counts)))


def regression_validation_split(X, y, *, random_state):
    """Preserve the neural 80/20 split while identifying insufficient samples."""
    from sklearn.model_selection import train_test_split

    y = np.asarray(y)
    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("Regression validation requires aligned one-dimensional targets.")
    if not np.isfinite(y).all():
        raise ValueError("Regression validation targets must be finite.")
    if len(X) < 2:
        raise StructuralInfeasibility("Regression internal validation requires at least two samples.")
    return train_test_split(X, y, test_size=0.2, random_state=random_state)


def neural_regression_tuning_splits(splits):
    """Use a candidate-independent set of folds and feasible normalization choices."""
    valid = [(train, test) for train, test in splits if len(train) >= 2 and len(test)]
    if not valid:
        raise StructuralInfeasibility("No inner regression fold can retain independent neural training and validation.")
    min_internal_train = min(len(train) - int(np.ceil(0.2 * len(train))) for train, _ in valid)
    return valid, [True, False] if min_internal_train >= 2 else [False]


def neural_classification_tuning_splits(X, y, *, random_state):
    cv = StratifiedKFold(n_splits=stratified_fold_count(y), shuffle=True, random_state=random_state)
    classes = np.unique(y)
    valid = []
    for train, test in cv.split(X, y):
        _, counts = np.unique(np.asarray(y)[train], return_counts=True)
        if len(counts) == len(classes) and np.min(counts) >= 2:
            valid.append((train, test))
    if not valid:
        raise StructuralInfeasibility("No inner classification fold can retain every class in neural training and validation.")
    return valid


def regression_cv(n_samples, *, random_state, stratify=None, requested=5):
    if not isinstance(requested, int) or requested < 2:
        raise ValueError("Regression CV requires an integer fold count of at least two.")
    if n_samples < 2:
        raise StructuralInfeasibility("Regression CV requires at least two samples.")
    folds = min(requested, n_samples)
    if folds < 2:
        raise ValueError("Regression CV requires at least two folds.")
    if stratify is not None:
        labels = np.asarray(stratify)
        if labels.ndim != 1 or len(labels) != n_samples:
            raise ValueError("Regression strata must align with the training samples.")
        if np.isfinite(labels).all():
            classes, counts = np.unique(labels, return_counts=True)
            if len(classes) > 1 and np.min(counts) >= folds:
                return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state), labels
    return KFold(n_splits=folds, shuffle=True, random_state=random_state), None


def classification_validation_split(X, y, *, random_state, test_fraction=0.2):
    labels = np.asarray(y)
    values = np.asarray(X)
    if labels.ndim != 1 or len(values) != len(labels):
        raise ValueError("Validation split requires aligned one-dimensional labels.")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or np.min(counts) < 2:
        raise StructuralInfeasibility("Internal validation requires at least two samples per class.")
    n_valid = max(len(classes), int(np.ceil(len(labels) * test_fraction)))
    if n_valid > len(labels) - len(classes):
        raise StructuralInfeasibility("Internal validation cannot retain every class in training.")
    if n_valid == int(np.ceil(len(labels) * test_fraction)):
        split = train_test_split(values, labels, test_size=test_fraction, random_state=random_state, stratify=labels)
        if len(np.unique(split[2])) == len(classes) and len(np.unique(split[3])) == len(classes):
            return split
    rng = check_random_state(random_state)
    allocation = np.ones(len(classes), dtype=int)
    desired = counts * (n_valid / len(labels))
    while allocation.sum() < n_valid:
        remaining = counts - 1 - allocation
        eligible = np.flatnonzero(remaining > 0)
        if not len(eligible):
            raise StructuralInfeasibility("Internal validation cannot preserve training class coverage.")
        chosen = eligible[np.argmax(desired[eligible] - allocation[eligible])]
        allocation[chosen] += 1
    train, valid = [], []
    for label, n_class_valid in zip(classes, allocation):
        indices = rng.permutation(np.flatnonzero(labels == label))
        valid.extend(indices[:n_class_valid])
        train.extend(indices[n_class_valid:])
    train, valid = rng.permutation(train), rng.permutation(valid)
    return values[train], values[valid], labels[train], labels[valid]


def calibration_fold_count(y, requested=5):
    if not isinstance(requested, int) or requested < 2:
        raise ValueError("Calibration requires an integer fold count of at least two.")
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("Calibration labels must be one-dimensional.")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or np.min(counts) < 2:
        raise StructuralInfeasibility(
            "Sigmoid calibration requires at least two classes with two training observations each."
        )
    folds = min(requested, int(np.min(counts)))
    for train, valid in StratifiedKFold(n_splits=folds).split(np.zeros(len(labels)), labels):
        if len(np.unique(labels[train])) != len(classes) or len(np.unique(labels[valid])) != len(classes):
            raise StructuralInfeasibility("Calibration split does not cover every class.")
    return folds


class SampleAwareCalibratedClassifierCV(CalibratedClassifierCV):
    """Keep the requested configuration while fitting a feasible calibration CV."""

    def fit(self, X, y, sample_weight=None, **fit_params):
        requested_cv = self.cv
        if not isinstance(requested_cv, int) or requested_cv < 2:
            raise ValueError("Sample-aware calibration requires an integer cv of at least two.")
        effective_cv = calibration_fold_count(y, requested_cv)
        if isinstance(self.estimator, Pipeline):
            effective_cv = calibration_pipeline_fold_count(self.estimator, X, y, requested_cv)
        self.cv = effective_cv
        try:
            result = super().fit(X, y, sample_weight=sample_weight, **fit_params)
        finally:
            self.cv = requested_cv
        self.effective_calibration_cv_ = effective_cv
        return result
