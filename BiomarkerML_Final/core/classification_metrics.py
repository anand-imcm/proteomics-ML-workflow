from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal, InvalidOperation

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder


def canonical_class_axis(labels):
    """Order finite numeric labels numerically without merging distinct CSV tokens."""
    labels = np.asarray(labels, dtype=object).astype(str)
    classes = sorted(set(labels))
    try:
        numbers = {label: Decimal(label) for label in classes}
    except InvalidOperation:
        numbers = {}
    if numbers and all(number.is_finite() for number in numbers.values()):
        classes.sort(key=lambda label: (numbers[label], label))
    return classes


def encode_class_labels(labels):
    labels = np.asarray(labels, dtype=object).astype(str)
    classes = canonical_class_axis(labels)
    encoder = LabelEncoder()
    # Object classes use the exact-label lookup in LabelEncoder, not binary search.
    encoder.classes_ = np.asarray(classes, dtype=object)
    return encoder.transform(labels), encoder


def classification_f1(y_true, y_pred, *, average):
    """Keep undefined positive-class F1 separate from a measured zero."""
    from sklearn.metrics import f1_score

    truth, prediction = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or truth.shape != prediction.shape or not len(truth):
        raise ValueError("F1 requires aligned nonempty one-dimensional observations.")
    if average == "binary":
        if not np.isin(truth, (0, 1)).all() or not np.isin(prediction, (0, 1)).all():
            raise ValueError("Binary F1 requires encoded labels 0 and 1.")
        if not ((truth == 1) | (prediction == 1)).any():
            return float("nan")
    return float(f1_score(truth, prediction, average=average))


def validate_class_probabilities(values, n_classes: int, context: str, *, source_dtype=None) -> np.ndarray:
    source = np.asarray(values)
    probabilities = np.asarray(source, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != n_classes:
        raise ValueError(f"{context}: probability columns do not match the {n_classes} class labels.")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"{context}: probabilities contain non-finite values.")
    if np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError(f"{context}: probabilities must be within [0, 1].")
    # Bound the sum of n rounded float32 probabilities by gamma_n, with unit
    # roundoff eps/2. Keep the stricter default for arrays without provenance.
    if (
        n_classes >= 2
        and source.dtype == np.float32
        and source_dtype is not None
        and np.dtype(source_dtype) == np.dtype(np.float32)
    ):
        unit_roundoff = np.finfo(np.float32).eps / 2
        rtol = 0.0
        atol = np.finfo(np.float32).eps if n_classes == 2 else n_classes * unit_roundoff / (1 - n_classes * unit_roundoff)
    else:
        # Match log_loss's float64 normalization check for the values passed downstream.
        rtol, atol = np.sqrt(np.finfo(probabilities.dtype).eps), 1e-8
    if not np.allclose(
        probabilities.sum(axis=1), 1.0,
        rtol=rtol, atol=atol,
    ):
        raise ValueError(f"{context}: probability rows do not sum to one.")
    return probabilities


def validate_deep_fold_probabilities(model, values, n_classes: int, context: str) -> np.ndarray:
    """Check encoded deep-model class columns without changing native probabilities."""
    fitted_classes = getattr(model, "classes_", None)
    if fitted_classes is None or not np.array_equal(np.asarray(fitted_classes), np.arange(n_classes)):
        raise ValueError(f"{context}: fitted class order does not match encoded class columns.")
    source = np.asarray(values)
    validate_class_probabilities(
        source, n_classes, context,
        source_dtype=source.dtype if source.dtype == np.float32 else None,
    )
    return source


def validate_oof_probabilities(values, n_classes, context, *, folds=None, fold_dtypes=None, encoding=None):
    """Validate probabilities at each fold's recorded precision, without normalizing."""
    if encoding not in (None, "float64_roundtrip"):
        raise ValueError(f"{context}: unsupported probability provenance encoding.")
    values = np.asarray(values)
    if fold_dtypes is None:
        if encoding is not None:
            raise ValueError(f"{context}: probability encoding requires native fold dtypes.")
        return validate_class_probabilities(values, n_classes, context,
                                            source_dtype=values.dtype if values.dtype == np.float32 else None)
    if (values.ndim != 2 or values.shape[1] != n_classes
            or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()):
        raise ValueError(f"{context}: probabilities must match the class axis and be finite and within [0, 1].")
    fold_axis = np.asarray(folds).astype(str)
    if fold_axis.shape != (len(values),) or set(fold_axis) != set(fold_dtypes):
        raise ValueError(f"{context}: inconsistent probability provenance fold identifiers.")
    for fold, dtype in fold_dtypes.items():
        original = values[fold_axis == fold]
        if dtype == "float32":
            native = original.astype(np.float32)
            compatible = native.astype(float) == original
            if encoding is None and not compatible.all():
                # Historical writers could serialize native floats as shortest decimals.
                compatible |= native.astype(str).astype(float) == original
            if not compatible.all():
                raise ValueError(f"{context}: float32 probability provenance does not match recorded scores in fold {fold}.")
            validate_class_probabilities(native, n_classes, context, source_dtype=native.dtype)
        elif dtype == "float64":
            validate_class_probabilities(original.astype(float), n_classes, context)
        else:
            raise ValueError(f"{context}: unsupported probability provenance dtype {dtype!r}.")
    return values


def aligned_ovr_auc(y, classes, validated_scores) -> tuple[float, float]:
    """Rank original validated scores, not re-normalized multiclass probabilities."""
    from sklearn.metrics import roc_auc_score
    import pandas as pd

    encoded = pd.Categorical(y, categories=classes).codes
    if (encoded < 0).any():
        raise ValueError("AUC labels do not match the probability class axis.")
    if not len(encoded):
        return np.nan, np.nan
    if len(classes) == 2:
        if len(np.unique(encoded)) < 2:
            return np.nan, np.nan
        binary = float(roc_auc_score(encoded, validated_scores[:, 1]))
        return binary, binary
    indicators = np.eye(len(classes), dtype=int)[encoded]
    micro = float(roc_auc_score(indicators.ravel(), validated_scores.ravel()))
    if len(np.unique(encoded)) < len(classes):
        return np.nan, micro
    macro = float(np.mean([roc_auc_score(indicators[:, i], validated_scores[:, i]) for i in range(len(classes))]))
    return macro, micro


ROC_CURVE_CONTRACT = "ovr-area-v1"


def macro_roc_coordinates(class_fpr, class_tpr):
    """Average piecewise-linear curves, retaining both sides of vertical jumps."""
    curves = []
    if not class_fpr or len(class_fpr) != len(class_tpr):
        raise ValueError("Macro ROC requires aligned class curves.")
    for fpr, tpr in zip(class_fpr, class_tpr):
        fpr, tpr = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
        if (fpr.ndim != 1 or fpr.shape != tpr.shape or len(fpr) < 2
                or not np.isfinite(fpr).all() or not np.isfinite(tpr).all()
                or np.any(np.diff(fpr) < 0) or np.any(np.diff(tpr) < 0)
                or fpr[0] != 0 or fpr[-1] != 1 or tpr[0] != 0 or tpr[-1] != 1):
            raise ValueError("Invalid class ROC coordinates.")
        x, starts, counts = np.unique(fpr, return_index=True, return_counts=True)
        curves.append((x, tpr[starts], tpr[starts + counts - 1]))
    grid = np.unique(np.concatenate([x for x, _, _ in curves]))
    sides = np.zeros((len(grid), 2))
    for x, before, after in curves:
        hi = np.searchsorted(x, grid)
        at_knot = x[hi] == grid
        knot_index = hi[at_knot]
        sides[at_knot, 0] += before[knot_index]
        sides[at_knot, 1] += after[knot_index]
        right = hi[~at_knot]
        left = right - 1
        fraction = (grid[~at_knot] - x[left]) / (x[right] - x[left])
        interpolated = after[left] + fraction * (before[right] - after[left])
        sides[~at_knot] += interpolated[:, None]
    sides /= len(curves)
    return np.repeat(grid, 2), sides.ravel()


def multiclass_roc_coordinates(indicators, scores):
    from sklearn.metrics import auc, roc_curve

    indicators, scores = np.asarray(indicators), np.asarray(scores)
    if (indicators.ndim != 2 or scores.shape != indicators.shape or indicators.shape[1] < 2
            or not np.isfinite(scores).all() or not np.isin(indicators, [0, 1]).all()
            or not np.equal(indicators.sum(axis=1), 1).all()):
        raise ValueError("ROC requires aligned one-hot labels and finite scores.")
    fpr, tpr, aucs = {}, {}, {}
    for i in range(indicators.shape[1]):
        truth = indicators[:, i]
        if np.unique(truth).size == 2:
            fpr[i], tpr[i], _ = roc_curve(truth, scores[:, i])
            aucs[i] = auc(fpr[i], tpr[i])
    if len(fpr) != indicators.shape[1]:
        return np.array([]), np.array([]), np.nan, (fpr, tpr, aucs)
    x, y = macro_roc_coordinates(list(fpr.values()), list(tpr.values()))
    return x, y, float(np.mean(list(aucs.values()))), (fpr, tpr, aucs)


def classification_roc_evidence(targets, scores, class_names, *, auc_scores):
    from sklearn.metrics import auc, roc_curve

    targets, scores = np.asarray(targets), np.asarray(scores)
    count = len(class_names)
    if (count < 2 or targets.ndim != 1 or scores.shape != (len(targets), count)
            or not np.isin(targets, np.arange(count)).all() or not np.isfinite(scores).all()):
        raise ValueError("ROC labels and scores do not match the encoded class axis.")
    fpr, tpr, aucs = {}, {}, {}
    if len(targets) and count > 2:
        indicators = np.eye(count, dtype=int)[targets.astype(int)]
        x, y, macro, (fpr, tpr, aucs) = multiclass_roc_coordinates(indicators, scores)
        fpr["micro"], tpr["micro"], _ = roc_curve(indicators.ravel(), scores.ravel())
        aucs["micro"] = auc(fpr["micro"], tpr["micro"])
        if np.isfinite(macro):
            fpr["macro"], tpr["macro"], aucs["macro"] = x, y, macro
        actual = (macro, aucs["micro"])
    elif count == 2 and np.unique(targets).size == 2:
        fpr[1], tpr[1], _ = roc_curve(targets, scores[:, 1])
        aucs[1] = auc(fpr[1], tpr[1])
        actual = (aucs[1], aucs[1])
    else:
        actual = (np.nan, np.nan)
    if not np.allclose(actual, auc_scores, rtol=0, atol=1e-12, equal_nan=True):
        raise ValueError("ROC curves disagree with the reported OOF AUC.")
    return {"fpr": fpr, "tpr": tpr, "roc_auc": aucs, "class_count": count, "curve_contract": ROC_CURVE_CONTRACT}


def roc_plot_curves(evidence, class_names):
    from core.publication_utils import classification_colors

    colors = classification_colors(class_names)

    def label(key):
        if isinstance(key, str):
            return f"{key.title()}-average"
        return f"Positive class: {class_names[key]}" if len(class_names) == 2 else str(class_names[key])

    aucs = evidence["roc_auc"]
    keys = [key for key in (*range(len(class_names)), "micro", "macro") if key in aucs]
    if len(keys) != len(aucs):
        raise ValueError("ROC curves do not match the fitted class axis.")
    return [{"fpr": evidence["fpr"][key], "tpr": evidence["tpr"][key], "auc": aucs[key], "label": label(key),
             "roc_type": key if isinstance(key, str) else "binary" if len(class_names) == 2 else "class",
             **({} if isinstance(key, str) else {"color": colors[str(class_names[key])]})}
            for key in keys]


def validate_roc_identity(identity, coordinate_name, *, class_count=None, prefix=None):
    if not isinstance(identity, dict) or identity.get("task") != "classification":
        raise ValueError(f"Invalid ROC task identity: {coordinate_name}")
    run, model, classes = (identity.get(key) for key in ("prefix", "model", "class_names"))
    if (any(not isinstance(part, str) or not part or "/" in part or "\\" in part for part in (run, model))
            or coordinate_name != f"{run}_{model}_roc_data.npy" or (prefix is not None and prefix != run)
            or not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(label, str) or not label for label in classes)
            or len(set(classes)) != len(classes) or (class_count is not None and len(classes) != class_count)):
        raise ValueError(f"Invalid ROC run, model or class axis: {coordinate_name}")


def read_roc_payload(path):
    from pickle import UnpicklingError

    try:
        data = np.load(path, allow_pickle=True).item()
    except (OSError, ValueError, EOFError, UnpicklingError) as exc:
        raise ValueError(f"Cannot read ROC evidence '{path}': {exc}") from exc
    if not isinstance(data, dict) or not {"fpr", "tpr", "roc_auc"}.issubset(data):
        raise ValueError(f"Invalid ROC evidence schema in '{path}'.")
    return data


def _validate_roc_against_oof(predictions, classes, evidence):
    from core.data_contracts import read_identity_csv

    table = read_identity_csv(predictions, ("Original Label",), float_precision="round_trip")
    columns = [f"Probability_{label}" for label in classes]
    if ([name for name in table.columns if name.startswith("Probability_")] != columns
            or "Original Label" not in table or not table["Original Label"].isin(classes).all()):
        raise ValueError(f"OOF class ordering does not match its ROC figure: {predictions}")
    scores = table[columns].to_numpy(dtype=float)
    truth = table["Original Label"].map({label: index for index, label in enumerate(classes)}).to_numpy()
    aucs = evidence["roc_auc"]
    expected = ((aucs.get(1, np.nan),) * 2 if len(classes) == 2
                else (aucs.get("macro", np.nan), aucs.get("micro", np.nan)))
    try:
        actual = classification_roc_evidence(truth, scores, classes, auc_scores=expected)
        matches = all(actual[field].keys() == evidence[field].keys()
                      and all(np.array_equal(value, evidence[field][key])
                              for key, value in actual[field].items())
                      for field in ("fpr", "tpr"))
    except ValueError as exc:
        raise ValueError(f"ROC evidence does not match its authoritative OOF predictions: {predictions}") from exc
    if not matches:
        raise ValueError(f"ROC evidence does not match its authoritative OOF predictions: {predictions}")


def verify_roc_figure_binding(figure, *, expected_identity=None):
    import json
    from core.data_contracts import file_sha256
    from core.publication_utils import PLOT_FORMATS

    declaration = figure.with_suffix(".figure-formats.json")
    record = json.loads(declaration.read_text(encoding="utf-8")) if declaration.is_file() else {}
    if not isinstance(record, dict):
        raise ValueError(f"Invalid ROC figure declaration: {declaration}")
    source = record.get("roc_source")
    name = figure.name.removesuffix("_roc_curve.png") + "_roc_data.npy"
    coordinates = figure.with_name(name)
    payload = read_roc_payload(coordinates) if coordinates.is_file() else None
    coordinate_identity = payload.get("identity") if payload is not None else None
    if coordinate_identity is not None:
        validate_roc_identity(coordinate_identity, name, class_count=payload.get("class_count"))
    if source is None and expected_identity is None and coordinate_identity is None:
        return
    if not isinstance(source, dict) or not figure.name.endswith("_roc_curve.png"):
        raise ValueError(f"Missing or invalid ROC source binding: {figure}")
    validate_roc_identity(source, name)
    hashes = record.get("sha256")
    if (source.get("name") != name or not coordinates.is_file()
            or file_sha256(coordinates) != source.get("sha256")
            or coordinate_identity != {k: v for k, v in source.items() if k not in {"name", "sha256"}}
            or (expected_identity is not None and coordinate_identity != expected_identity)
            or record.get("contract") != "three-format-v1" or not isinstance(hashes, dict)
            or any(not figure.with_suffix(f".{fmt}").is_file()
                   or hashes.get(fmt) != file_sha256(figure.with_suffix(f".{fmt}")) for fmt in PLOT_FORMATS)):
        raise ValueError(f"Missing or changed bound ROC evidence: {figure}")
    if "predictions_sha256" in source:
        predictions = figure.with_name(name.removesuffix("_roc_data.npy") + "_predictions.csv")
        if not predictions.is_file() or file_sha256(predictions) != source["predictions_sha256"]:
            raise ValueError(f"Missing or changed OOF source for ROC figure: {predictions}")
        _validate_roc_against_oof(predictions, source["class_names"], payload)


def publish_roc_evidence(stem, evidence, *, prefix, model, class_names=(), title="", render=None, require_oof=False):
    """Publish ROC coordinates and three representations as one exception-safe generation."""
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from core.data_contracts import file_sha256
    from core.overall_benchmark import _read_roc_artifact
    from core.publication_utils import PLOT_FORMATS, commit_figure_files

    stem = Path(stem)
    if stem.name != f"{prefix}_{model}" or not prefix or not model:
        raise ValueError(f"Invalid ROC run/model identity: {stem}")
    coordinate_name = f"{stem.name}_roc_data.npy"
    figure_names = [f"{stem.name}_roc_curve.{fmt}" for fmt in (*PLOT_FORMATS, "figure-formats.json")]
    names = [coordinate_name, *figure_names]
    if not evidence["roc_auc"]:
        obsolete = tuple(stem.parent / name for name in names
                         if (stem.parent / name).exists() or (stem.parent / name).is_symlink())
        if obsolete:
            commit_figure_files({}, remove=obsolete)
        return
    identity = {"prefix": prefix, "task": "classification", "model": model, "class_names": list(map(str, class_names))}
    predictions = stem.parent / f"{stem.name}_predictions.csv"
    if require_oof and not predictions.is_file():
        raise ValueError(f"ROC publication requires authoritative OOF predictions: {predictions}")
    if predictions.is_file():
        identity["predictions_sha256"] = file_sha256(predictions)
        _validate_roc_against_oof(predictions, identity["class_names"], evidence)
    if render is None or len(identity["class_names"]) != evidence["class_count"]:
        raise ValueError("ROC publication requires the fitted class axis and a renderer.")
    with TemporaryDirectory(prefix=".roc-stage-", dir=stem.parent) as directory:
        stage = Path(directory)
        coordinates = stage / coordinate_name
        np.save(coordinates, {**evidence, "identity": identity}, allow_pickle=True)
        _read_roc_artifact(coordinates, model)
        render(roc_plot_curves(evidence, class_names), title, stage / figure_names[0])
        declaration = stage / figure_names[-1]
        record = json.loads(declaration.read_text(encoding="utf-8"))
        hashes = {}
        for fmt, name in zip(PLOT_FORMATS, figure_names, strict=False):
            member = stage / name
            if not member.is_file() or member.stat().st_size == 0:
                raise ValueError(f"Missing or empty staged ROC figure: {member}")
            hashes[fmt] = file_sha256(member)
        if record.get("contract") != "three-format-v1" or record.get("sha256") != hashes:
            raise ValueError(f"Invalid staged ROC figure declaration: {declaration}")
        record["roc_source"] = {**identity, "name": coordinate_name, "sha256": file_sha256(coordinates)}
        declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
        if "predictions_sha256" in identity:
            (stage / predictions.name).symlink_to(predictions.resolve())
        verify_roc_figure_binding(stage / figure_names[0], expected_identity=identity)
        commit_figure_files({stem.parent / name: stage / name for name in names})


def per_class_sensitivity_specificity_from_confusion_matrix(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one-vs-rest metrics, using NaN for undefined class denominators."""
    cm = np.asarray(matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        return np.array([], dtype=float), np.array([], dtype=float)
    if not np.isfinite(cm).all() or (cm < 0).any():
        raise ValueError("Confusion matrix counts must be finite and nonnegative.")

    sensitivities = np.full(cm.shape[0], np.nan, dtype=float)
    specificities = np.full(cm.shape[0], np.nan, dtype=float)
    total = float(cm.sum())
    for index in range(cm.shape[0]):
        tp = float(cm[index, index])
        fn = float(cm[index, :].sum() - tp)
        fp = float(cm[:, index].sum() - tp)
        tn = total - tp - fn - fp
        if tp + fn:
            sensitivities[index] = tp / (tp + fn)
        if tn + fp:
            specificities[index] = tn / (tn + fp)
    return sensitivities, specificities


def sensitivity_specificity_from_confusion_matrix(matrix: np.ndarray) -> tuple[float, float]:
    """Return binary or macro one-vs-rest sensitivity and specificity."""
    cm = np.asarray(matrix)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] < 2:
        return float("nan"), float("nan")

    if cm.shape == (2, 2):
        if not np.isfinite(cm).all() or (cm < 0).any():
            raise ValueError("Confusion matrix counts must be finite and nonnegative.")
        tn, fp, fn, tp = cm.ravel()
        sensitivity_denominator = tp + fn
        specificity_denominator = tn + fp
        sensitivity = tp / sensitivity_denominator if sensitivity_denominator else np.nan
        specificity = tn / specificity_denominator if specificity_denominator else np.nan
        return float(sensitivity), float(specificity)

    sensitivities, specificities = per_class_sensitivity_specificity_from_confusion_matrix(cm)
    defined_sensitivities = sensitivities[~np.isnan(sensitivities)]
    defined_specificities = specificities[~np.isnan(specificities)]
    sensitivity = np.mean(defined_sensitivities) if defined_sensitivities.size else np.nan
    specificity = np.mean(defined_specificities) if defined_specificities.size else np.nan
    return float(sensitivity), float(specificity)


def classification_sensitivity_specificity(
    y_true: Sequence[object],
    y_pred: Sequence[object],
    labels: Sequence[object],
) -> tuple[float, float]:
    """Compute metrics using an explicit, stable class order."""
    ordered_labels = list(labels)
    if len(ordered_labels) < 2:
        return float("nan"), float("nan")
    class_ids = set(ordered_labels)
    if len(class_ids) != len(ordered_labels):
        raise ValueError("Sensitivity and specificity require distinct class labels.")
    actual, predicted = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.shape != predicted.shape:
        raise ValueError("Sensitivity and specificity require aligned observations.")
    if not set(actual).issubset(class_ids) or not set(predicted).issubset(class_ids):
        raise ValueError("Observed labels do not match the sensitivity/specificity class axis.")
    matrix = confusion_matrix(y_true, y_pred, labels=ordered_labels)
    return sensitivity_specificity_from_confusion_matrix(matrix)
