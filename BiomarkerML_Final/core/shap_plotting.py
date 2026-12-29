"""Isolate the plotting RNG from scientific SHAP computation."""

import hashlib
import json
import re
from contextlib import contextmanager
from inspect import Parameter, signature
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def shap_device_record_path(root, prefix, model):
    from core.overall_benchmark import _model_identity

    return Path(root) / f".{prefix}_{_model_identity(model)}_shap_device.json"


def read_shap_device_record(root, prefix, model):
    path = shap_device_record_path(root, prefix, model)
    if not path.exists() and not path.is_symlink():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or "fitted_manifest" not in record
            or record.get("prefix") != prefix or record.get("record") != path.name
            or not isinstance(record.get("reason"), str)):
        raise ValueError(f"Invalid device-dependent SHAP evidence declaration: {path}")
    fit = record["fitted_manifest"]
    if fit is not None and (not isinstance(fit, dict) or set(fit) != {"name", "sha256", "input_sha256"}
                            or not isinstance(fit["name"], str) or Path(fit["name"]).name != fit["name"]
                            or not isinstance(fit["sha256"], str) or re.fullmatch(r"[a-f0-9]{64}", fit["sha256"]) is None):
        raise ValueError(f"Invalid fitted binding in device-dependent SHAP declaration: {path}")
    receipt = record.get("recomputed_table_sha256")
    if receipt is not None and (record["reason"] != "recomputed" or not isinstance(receipt, str)
                                or re.fullmatch(r"[a-f0-9]{64}", receipt) is None):
        raise ValueError(f"Invalid recomputed SHAP receipt: {path}")
    if "current_task_reuse" in record and type(record["current_task_reuse"]) is not bool:
        raise ValueError(f"Invalid SHAP task reuse receipt: {path}")
    return record


def require_shap_device_binding(record, binding, context, *, table_digest=None):
    if record is None:
        return
    if record.get("current_task_reuse") is False:
        raise ValueError(f"Historical SHAP is not eligible for current task reuse: {context}")
    if isinstance(binding, dict) and binding == record["fitted_manifest"]:
        return
    if table_digest and table_digest == record.get("recomputed_table_sha256"):
        return
    raise ValueError(f"Device-dependent SHAP evidence lacks the matching fitted generation: {context}")


def require_shap_device_table(record, evidence, table):
    # A display-only declaration can authenticate its beeswarm, not a neighbouring CSV.
    bound = evidence.get("table_name") == table.name and bool(evidence.get("table_sha256"))
    require_shap_device_binding(record, evidence.get("fitted_manifest") if bound else None, table,
                                table_digest=evidence.get("table_sha256") if bound else None)


def published_shap_source(table: Path) -> Path:
    """Recover the producer path for a linked or provenance-staged table."""
    source = table.resolve(strict=True)
    if source == table.absolute():
        provenance = table.with_name(f".{table.name}.biomarkerml-stage.json")
        if provenance.is_file():
            record = json.loads(provenance.read_text(encoding="utf-8"))
            from core.data_contracts import file_sha256

            if not isinstance(record, dict) or not isinstance(record.get("source"), str) or not record["source"]:
                raise ValueError(f"Invalid staged SHAP source declaration: {provenance}")
            original = Path(record["source"])
            if original.name != table.name:
                raise ValueError(f"Staged SHAP table no longer matches its source: {table}")
            local_digest = file_sha256(table)
            if record.get("sha256") is not None and local_digest != record["sha256"]:
                raise ValueError(f"Altered localized SHAP table: {table}")
            try:
                original_digest = file_sha256(original) if original.is_file() else None
            except (FileNotFoundError, PermissionError):
                original_digest = None
            if original_digest is not None:
                if original_digest != local_digest:
                    raise ValueError(f"Staged SHAP table no longer matches its source: {table}")
                source = original
    return source


def shap_device_record_for_source(source, prefix, model):
    folder = source.parent
    root = folder.parent if folder.parent.name in {"classification_shap", "regression_shap"} else folder
    return read_shap_device_record(root, prefix, model)


def _shap_device_record(outdir, prefix, key, task, reason):
    from core.data_contracts import file_sha256

    path = shap_device_record_path(outdir, prefix, key)
    stem = "vae_reg" if key == "VAE_MLP_reg" else key
    manifest = outdir / f"{prefix}_{stem}_manifest.json"
    fit = _shap_fit_manifest(manifest, {"model": key, "task": task}) if manifest.is_file() else None
    record = {"prefix": prefix, "record": path.name, "fitted_manifest": fit, "reason": reason or "recomputed"}
    if reason is None and fit is None:
        table = outdir / f"{prefix}_{key}_shap_values.csv"
        scientific = verify_published_shap_table(table, statistics_only=True)
        evidence = (scientific or {}).get("shap_evidence", {})
        digest = file_sha256(table)
        if evidence.get("table_sha256") == digest:
            record["recomputed_table_sha256"] = digest
    return record


def write_shap_device_record(outdir, prefix, key, task, reason, *, current_task_reuse=None):
    from core.publication_utils import commit_figure_files

    path = shap_device_record_path(outdir, prefix, key)
    record = _shap_device_record(outdir, prefix, key, task, reason)
    if current_task_reuse is not None:
        record["current_task_reuse"] = current_task_reuse
    with TemporaryDirectory(prefix=".shap-device-", dir=outdir) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(record) + "\n", encoding="utf-8")
        commit_figure_files({path: staged})


@contextmanager
def shap_artifact_transaction(prefix, model):
    """Publish one model's scientific tables and figure generation together."""
    from core.data_contracts import file_sha256
    from core.publication_utils import PLOT_FORMATS, commit_figure_files

    target = Path(prefix)
    model_stem = f"{target.name}_{model}"
    manifest_key = "vae_reg" if model == "VAE_MLP_reg" else model
    manifest = target.parent / f"{target.name}_{manifest_key}_manifest.json"
    names = re.compile(r"(?:[A-Za-z0-9_.-]+)\Z")
    if not names.fullmatch(model):
        raise ValueError(f"Invalid SHAP model artifact identity: {model}")

    def owned(path):
        return owns_shap_artifact(path, model_stem)

    with TemporaryDirectory(prefix=".shap-stage-", dir=target.parent) as root:
        stage = Path(root)
        if manifest.is_file():
            (stage / manifest.name).symlink_to(manifest.resolve())
        yield str(stage / target.name)
        generated = sorted(path for path in stage.iterdir() if owned(path))
        if not {f"{model_stem}_shap_values.csv", f"{model_stem}_top_shap_biomarkers.csv"}.issubset(
            {path.name for path in generated}
        ):
            raise ValueError(f"Missing staged SHAP scientific tables: {model_stem}")
        for path in generated:
            if not path.is_file() or path.is_symlink() or not path.stat().st_size:
                raise ValueError(f"Missing or empty SHAP artifact: {path}")
            if path.suffix == ".png":
                declaration = path.with_suffix(".figure-formats.json")
                record = json.loads(declaration.read_text(encoding="utf-8")) if declaration.is_file() else {}
                if (record.get("contract") != "three-format-v1"
                        or any(not path.with_suffix(f".{fmt}").is_file()
                               or path.with_suffix(f".{fmt}").stat().st_size == 0
                               or record.get("sha256", {}).get(fmt) != file_sha256(path.with_suffix(f".{fmt}"))
                               for fmt in PLOT_FORMATS)):
                    raise ValueError(f"Invalid three-format SHAP figure set: {path}")
                stem = path.stem.removeprefix(model_stem + "_")
                if stem != "shap_summary_beeswarm":
                    table_name = f"{model_stem}_" + (
                        "per_class_shap.csv" if stem.startswith("per_class_shap_") else "shap_values.csv"
                    )
                    binding = {"name": table_name, "sha256": file_sha256(stage / table_name), "kind": stem}
                    if "shap_bar_view" in record:
                        binding["bar_view"] = record.pop("shap_bar_view")
                    if stem == "shap_summary_bar":
                        beeswarm = stage / f"{model_stem}_shap_summary_beeswarm.figure-formats.json"
                        binding["beeswarm_declaration_sha256"] = file_sha256(beeswarm)
                        binding["output"] = record.get("shap_output")
                    record["shap_table_source"] = binding
                    verify_shap_table_figure(path, binding)
                    declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
        if (stage / f"{model_stem}_shap_cohort_evidence.json").is_file():
            verify_published_shap_table(stage / f"{model_stem}_shap_values.csv")
        replacements = {target.parent / path.name: path for path in generated}
        obsolete = tuple(path for path in target.parent.iterdir() if owned(path) and path not in replacements)
        root = target.parent.resolve()
        marker = shap_device_record_path(root, target.name, model)
        if marker.is_file():
            record = _shap_device_record(stage, target.name, model, root.name.removesuffix("_shap"), None)
            evidence = stage / marker.name
            evidence.write_text(json.dumps(record) + "\n", encoding="utf-8")
            replacements[marker] = evidence
        commit_figure_files(replacements, remove=obsolete)


def owns_shap_artifact(path, model_stem):
    from core.publication_utils import PLOT_FORMATS

    if not path.name.startswith(model_stem + "_"):
        return False
    suffix = path.name[len(model_stem) + 1:]
    if suffix in {"shap_values.csv", "top_shap_biomarkers.csv", "shap_annotations.csv", "per_class_shap.csv",
                  "shap_cohort_evidence.npz", "shap_cohort_evidence.json", "shap_beeswarm_evidence.npz"}:
        return True
    for fmt in (*PLOT_FORMATS, "figure-formats.json"):
        stem = suffix.removesuffix("." + fmt)
        if stem != suffix and (stem in {"shap_bar", "shap_radar", "shap_summary_dot", "shap_summary_bar", "shap_summary_beeswarm"}
                               or re.fullmatch(r"per_class_shap_[A-Za-z0-9_.-]+", stem)):
            return True
    return False


def verify_shap_table_figure(figure, binding):
    from core.data_contracts import file_sha256, read_per_class_shap_evidence, read_protein_evidence

    kind = binding.get("kind") if isinstance(binding, dict) else None
    if not isinstance(kind, str) or not figure.stem.endswith("_" + kind):
        raise ValueError(f"Invalid SHAP figure source identity: {figure}")
    model_stem = figure.stem.removesuffix("_" + kind)
    class_figure = kind.startswith("per_class_shap_")
    table = figure.with_name(model_stem + ("_per_class_shap.csv" if class_figure else "_shap_values.csv"))
    if binding.get("name") != table.name or not table.is_file() or file_sha256(table) != binding.get("sha256"):
        raise ValueError(f"Missing or changed scientific table for SHAP figure: {figure}")
    if "bar_view" in binding:
        from core.publication_utils import meaningful_display_mask

        view = binding["bar_view"]
        evidence = read_protein_evidence(table)
        if not isinstance(view, dict):
            raise ValueError(f"Invalid independent SHAP bar scope: {figure}")
        column, limit = view.get("column"), view.get("limit")
        if (kind != "shap_bar" or column not in {"ImportanceValue", "MeanAbsSHAP"} or column not in evidence
                or type(limit) is not int or limit < 1 or "Feature" not in evidence or not evidence["Feature"].is_unique):
            raise ValueError(f"Invalid independent SHAP bar scope: {figure}")
        expected = evidence.loc[meaningful_display_mask(evidence[column])].head(limit).iloc[::-1]
        values = np.asarray(view.get("values"), dtype=float)
        if (expected["Feature"].tolist() != view.get("features") or values.shape != (len(expected),)
                or not np.allclose(expected[column].to_numpy(dtype=float), values, rtol=1e-12, atol=0)):
            raise ValueError(f"Independent SHAP bar differs from its scientific table: {figure}")
    if class_figure:
        evidence = read_per_class_shap_evidence(table)
        key = kind.removeprefix("per_class_shap_")
        if "ClassFigureKey" not in evidence or evidence.loc[evidence["ClassFigureKey"].eq(key), "ClassName"].nunique() != 1:
            raise ValueError(f"Invalid per-class SHAP figure identity: {figure}")
    if kind == "shap_summary_bar":
        beeswarm = figure.with_name(f"{model_stem}_shap_summary_beeswarm.png")
        declaration = beeswarm.with_suffix(".figure-formats.json")
        if not declaration.is_file() or file_sha256(declaration) != binding.get("beeswarm_declaration_sha256"):
            raise ValueError(f"Official SHAP bar does not match its explanation cohort: {figure}")
        reference = json.loads(declaration.read_text(encoding="utf-8"))
        verify_beeswarm_binding(beeswarm, reference)
        scope = binding.get("output")
        original = reference.get("shap_output")
        if scope is None and original is None:
            return
        if (not isinstance(scope, dict) or not isinstance(original, dict)
                or scope not in (original, {**original, "class": None, "scope": "global_bar"})):
            raise ValueError(f"Official SHAP bar declares the wrong aggregation scope: {figure}")


def record_independent_shap_bar(figure, plotted, column, limit):
    path = Path(figure).with_suffix(".figure-formats.json")
    declaration = json.loads(path.read_text(encoding="utf-8"))
    declaration["shap_bar_view"] = {"column": column, "limit": int(limit),
                                    "features": plotted["Feature"].astype(str).tolist(),
                                    "values": plotted[column].astype(float).tolist()}
    path.write_text(json.dumps(declaration) + "\n", encoding="utf-8")


def fixed_latent_shap_prediction(model, values, *, seed, classification):
    """Explain the fitted predictor conditional on one common Gaussian draw."""
    import torch

    values = np.asarray(values)
    if not values.flags.writeable:
        values = values.copy()
    features = torch.as_tensor(values, dtype=torch.float32, device=model.device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent_noise = torch.randn((1, model.latent_dim), generator=generator, dtype=torch.float32).to(model.device)
    supervised = model.mlp if classification else model.mlp_model
    model.vae.eval()
    supervised.eval()
    outputs = []
    with torch.inference_mode():
        for batch in features.split(model.batch_size):
            mean, logvar = model.vae.encoder(batch)
            reconstructed = model.vae.decoder(mean + latent_noise * torch.exp(.5 * logvar.clamp(-10, 10)))
            prediction = supervised(reconstructed)
            outputs.append(torch.softmax(prediction, dim=1) if classification else prediction.reshape(-1))
    return torch.cat(outputs).cpu().numpy()


def verify_shap_additivity(arrays, bases, prediction, *, sample_bases, context):
    """Check reconstruction in the caller's explicit output space."""
    raw_values, raw_bases, raw_prediction = np.stack(arrays, axis=-1), np.asarray(bases), np.asarray(prediction)
    if raw_values.ndim != 3:
        raise ValueError(f"Invalid SHAP sample, feature or output axis: {context}")
    single_precision = any(value.dtype == np.dtype(np.float32) for value in (raw_values, raw_bases, raw_prediction))
    values, observed = raw_values.astype(float, copy=False), raw_prediction.astype(float, copy=False)
    if observed.ndim == 1:
        observed = observed[:, None]
    n_samples, _, n_outputs = values.shape
    base = raw_bases.astype(float, copy=False)
    if sample_bases and n_outputs == 1 and base.shape == (n_samples,):
        base = base[:, None]
    elif not sample_bases and n_outputs == 1 and base.ndim == 0:
        base = base.reshape(1)
    expected_base_shape = (n_samples, n_outputs) if sample_bases else (n_outputs,)
    if (base.shape != expected_base_shape or observed.shape != (n_samples, n_outputs)
            or not np.isfinite(base).all() or not np.isfinite(observed).all() or not np.isfinite(values).all()):
        raise ValueError(f"Invalid SHAP base or explained-output axis: {context}")
    # Tree predictions and neural callbacks can be float32; independently
    # evaluating a batch can change reduction order without changing its units.
    scale = np.abs(base) + np.abs(values).sum(axis=1) + np.abs(observed)
    error = np.abs(base + values.sum(axis=1) - observed)
    atol, rtol = (2e-6, 2e-5) if single_precision else (1e-10, 1e-9)
    if not np.isfinite(scale).all() or not np.isfinite(error).all() or not np.all(error <= atol + rtol * scale):
        raise ValueError(f"SHAP attributions do not reconstruct the explained output: {context}")


def verify_shap_sample_axis(explanation, sample):
    names = getattr(explanation, "feature_names", None)
    if names is not None and hasattr(sample, "columns") and list(names) != list(sample.columns):
        raise ValueError("SHAP explanation feature order differs from its actual input.")
    values = getattr(explanation, "data", None)
    if values is not None and not np.array_equal(np.asarray(values, dtype=float),
                                                  np.asarray(sample, dtype=float), equal_nan=True):
        raise ValueError("SHAP explanation sample/feature values differ from its actual input.")


def call_shap_permutation(explainer, sample, *, max_evals):
    """Use SHAP's presentation-only progress switch when exposed."""
    try:
        parameter = signature(explainer).parameters.get("silent")
    except (TypeError, ValueError):
        parameter = None
    if parameter is not None and parameter.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}:
        return explainer(sample, max_evals=max_evals, silent=True)
    return explainer(sample, max_evals=max_evals)


def shap_explainer_evidence(explainer, kind, bases, prediction, *, sample_bases,
                            requested_background=None, background_positions=None):
    """Keep the evaluated output and effective masker, not merely requested inputs."""
    metadata = {"kind": kind, "link": "identity", "base_axis": "sample_output" if sample_bases else "output"}
    arrays = {"base_values": np.asarray(bases), "evaluated_output": np.asarray(prediction)}
    masker = getattr(explainer, "masker", None)
    background = getattr(masker, "data", None) if masker is not None else None
    if background is not None:
        arrays["background"] = np.asarray(background, dtype=float)
        metadata["background_rows"] = len(arrays["background"])
        if requested_background is not None:
            requested = np.asarray(requested_background, dtype=float)
            positions = np.asarray(background_positions)
            if (positions.shape != (len(requested),) or positions.dtype.kind not in "iu"
                    or (positions < 0).any() or len(set(positions)) != len(positions)):
                raise ValueError("Invalid requested SHAP background row positions.")
            limit = getattr(masker, "max_samples", None)
            if type(limit) is not int or limit < 1:
                raise ValueError("SHAP background row identity requires the actual masker sample limit.")
            selected = np.arange(len(requested))
            if len(selected) > limit:
                from shap.utils import sample

                # Independent samples row positions by the same call on its data.
                selected = sample(selected, limit)
            if not np.array_equal(requested[selected], arrays["background"], equal_nan=True):
                raise ValueError("Effective SHAP masker rows disagree with their sampled development positions.")
            arrays.update(background_requested_positions=positions, background_positions=positions[selected])
            metadata.update(background_source="development_rows", background_max_samples=limit)
    elif kind == "tree_path_dependent":
        metadata["background_source"] = "fitted_tree_paths"
    return metadata, arrays


def shap_sample_evidence(frame, positions):
    from core.data_contracts import read_fitted_sample_identity

    positions = np.asarray(positions)
    if (positions.ndim != 1 or positions.dtype.kind not in "iu" or not len(positions)
            or ((positions < 0) | (positions >= len(frame))).any()
            or len(set(positions)) != len(positions)):
        raise ValueError("Invalid fitted row positions for the SHAP explanation cohort.")
    identity = read_fitted_sample_identity(frame)
    metadata = {"status": "unrecoverable_historical", "development_rows": len(frame)}
    arrays = {"sample_positions": positions}
    if identity is not None:
        metadata.update(input_sha256=identity["input_sha256"], status="source_has_no_sample_id")
        if identity["ids"] is not None:
            fitted = np.asarray(identity["ids"], dtype=str)
            arrays.update(fitted_sample_ids=fitted, sample_ids=fitted[positions])
            metadata["status"] = "recorded_source_sample_ids"
    return metadata, arrays


def _representative_row_positions(y, n_samples: int, limit: int, rng: np.random.RandomState) -> np.ndarray:
    """Select a deterministic empirical-distribution cohort by row position."""
    if n_samples <= 0:
        return np.empty(0, dtype=int)
    limit = min(max(1, int(limit)), n_samples)
    if limit == n_samples:
        return np.arange(n_samples, dtype=int)
    if y is None:
        return np.sort(rng.choice(n_samples, size=limit, replace=False))

    labels = np.asarray(y).reshape(-1)
    if labels.shape[0] != n_samples:
        raise ValueError("SHAP labels must align with the explanation matrix.")
    return _proportional_group_positions(labels, limit, rng)


def _proportional_group_positions(groups, limit: int, rng: np.random.RandomState) -> np.ndarray:
    group_ids, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    targets = counts.astype(float) * (limit / int(counts.sum()))
    allocation = np.floor(targets).astype(int)
    if limit >= len(group_ids):
        allocation = np.maximum(allocation, 1)
    allocation = np.minimum(allocation, counts)
    fractions = targets - np.floor(targets)
    remaining = limit - int(allocation.sum())
    while remaining > 0:
        candidates = np.flatnonzero(allocation < counts)
        if not len(candidates):
            break
        chosen = candidates[np.argmax(fractions[candidates] + rng.uniform(0.0, 1e-12, len(candidates)))]
        allocation[chosen] += 1
        fractions[chosen] = -1.0
        remaining -= 1
    while remaining < 0:
        candidates = np.flatnonzero(allocation > 1)
        if not len(candidates):
            candidates = np.flatnonzero(allocation > 0)
        chosen = candidates[np.argmin(fractions[candidates])]
        allocation[chosen] -= 1
        remaining += 1
    selected = []
    for group_index, count in enumerate(allocation):
        positions = np.flatnonzero(inverse == group_index)
        if count:
            selected.extend(rng.choice(positions, size=int(count), replace=False).tolist())
    return np.sort(np.asarray(selected, dtype=int))


def _regression_distribution_positions(y, n_samples: int, limit: int, rng: np.random.RandomState) -> np.ndarray:
    """Sample regression rows proportionally across deterministic target quantiles."""
    if n_samples <= 0:
        return np.empty(0, dtype=int)
    limit = min(max(1, int(limit)), n_samples)
    if limit == n_samples:
        return np.arange(n_samples, dtype=int)
    if y is None:
        return np.sort(rng.choice(n_samples, size=limit, replace=False))
    targets = np.asarray(y, dtype=float).reshape(-1)
    if targets.shape[0] != n_samples or not np.isfinite(targets).all():
        return np.sort(rng.choice(n_samples, size=limit, replace=False))
    unique_targets = np.unique(targets)
    bin_count = min(10, limit, len(unique_targets))
    if bin_count < 2:
        return np.sort(rng.choice(n_samples, size=limit, replace=False))
    edges = np.unique(np.quantile(targets, np.linspace(0.0, 1.0, bin_count + 1)))
    if len(edges) < 3:
        return np.sort(rng.choice(n_samples, size=limit, replace=False))
    bins = np.searchsorted(edges[1:-1], targets, side="right")
    return _proportional_group_positions(bins, limit, rng)


def representative_shap_positions(frame, y, size, allocate, rng):
    """Sample in canonical source-ID order, then recover original row positions."""
    from core.data_contracts import read_fitted_sample_identity

    identity = read_fitted_sample_identity(frame)
    ids = identity["ids"] if identity is not None else None
    order = np.argsort(ids, kind="stable") if ids is not None else np.arange(len(frame))
    labels = None if y is None else np.asarray(y)
    if labels is not None and labels.shape != (len(frame),):
        raise ValueError("SHAP targets must align with the fitted sample axis.")
    positions = allocate(None if labels is None else labels[order], len(frame), size, rng)
    return order[positions]


def record_shap_sampling(evidence, positions, targets, *, policy, sample_limit, background_limit, seed,
                         classes=None):
    metadata, arrays = evidence
    metadata["sampling"] = {
        "policy": policy, "seed": seed, "requested_explanation_rows": sample_limit,
        "explanation_rows": len(positions), "requested_background_rows": background_limit,
        "background_rows": metadata.get("background_rows"),
    }
    if targets is not None:
        observed = np.asarray(targets)
        if classes is not None:
            # Store encoded positions on the fitted class axis, not display labels.
            indices = {label: i for i, label in enumerate(classes)}
            observed = np.asarray([indices[label] for label in observed])
            metadata["sampling"]["explanation_class_counts"] = np.bincount(
                observed[positions], minlength=len(classes)).tolist()
            if "background_positions" in arrays:
                metadata["sampling"]["background_class_counts"] = np.bincount(
                    observed[arrays["background_positions"]], minlength=len(classes)).tolist()
        arrays["fitted_sampling_targets"] = observed


def verified_binary_log_odds(estimator, sample, prediction, n_outputs):
    """Establish the decision semantics while the real fitted estimator is available."""
    from scipy.special import expit
    from sklearn.linear_model import LogisticRegression

    classes = getattr(estimator, "classes_", ())
    margin = np.asarray(prediction)
    if n_outputs != 1 or len(classes) != 2 or margin.shape != (len(sample),):
        return None
    if isinstance(estimator, LogisticRegression):
        if getattr(estimator, "multi_class", None) == "multinomial":
            return None
        if not np.array_equal(estimator.decision_function(sample), margin):
            return None
        objective = "sklearn_binary_logistic_decision"
    elif type(estimator).__module__.startswith("xgboost.") and hasattr(estimator, "get_booster"):
        objective = json.loads(estimator.get_booster().save_config())["learner"]["objective"]["name"]
        if objective != "binary:logistic":
            return None
    elif type(estimator).__module__.startswith("lightgbm.") and hasattr(estimator, "booster_"):
        fitted = estimator.booster_.dump_model(num_iteration=1).get("objective", "").split()
        if (not fitted or fitted[0] != "binary" or len(fitted) > 2
                or (len(fitted) == 2 and re.fullmatch(r"sigmoid:1(?:\.0+)?", fitted[1]) is None)):
            return None
        objective = "lightgbm_binary_unit_sigmoid"
    else:
        return None
    positive = np.asarray(estimator.predict_proba(sample))[:, 1]
    if not np.allclose(expit(margin.astype(float)), positive, rtol=5e-6, atol=2e-7):
        return None
    return objective, positive


def verify_binary_direction(scope, metadata, arrays, traced):
    from scipy.special import expit

    objective = metadata.get("binary_log_odds")
    probability = traced.get("positive_class_probability")
    if objective is None and probability is None:
        return False
    expected = {"sklearn_binary_logistic_decision": ("linear", "classification_decision_logit"),
                "binary:logistic": ("tree_path_dependent", "classification_raw_margin"),
                "lightgbm_binary_unit_sigmoid": ("tree_path_dependent", "classification_raw_margin")}
    margin = traced["evaluated_output"]
    if (not isinstance(objective, str) or objective not in expected
            or expected[objective] != (metadata["kind"], scope["output"]) or scope["task"] != "classification"
            or len(scope["class_axis"]) != 2 or scope["class"] != scope["class_axis"][1]
            or len(arrays) != 1 or margin.shape != (arrays.shape[1],) or probability is None
            or probability.shape != margin.shape or not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()
            or not np.allclose(expit(margin.astype(float)), probability, rtol=5e-6, atol=2e-7)):
        raise ValueError("Invalid verified binary decision attribution semantics.")
    verify_shap_additivity([-arrays[0]], -traced["base_values"], -margin,
                           sample_bases=metadata["base_axis"] == "sample_output", context=scope["model"])
    return True


def shap_display_mask(mean_abs, feature_names, roles=None):
    from core.publication_utils import meaningful_display_mask

    keep = meaningful_display_mask(mean_abs)
    if roles is not None:
        keep &= np.asarray([roles.get(name) == "BIOMARKER" for name in feature_names], dtype=bool)
    return keep


def _verify_shap_sampling(metadata, traced, sample_axis, identities, scope):
    record = metadata.get("sampling")
    targets = traced.get("fitted_sampling_targets")
    if record is None and targets is None:
        return  # A historical cohort does not claim the current sampling policy.
    if not isinstance(record, dict) or not isinstance(sample_axis, dict):
        raise ValueError("Missing SHAP sampling or fitted population declaration.")
    policy, seed = record.get("policy"), record.get("seed")
    classification = scope["task"] == "classification"
    valid_policies = ({"class-proportional-v1", "vae-class-proportional-v1"} if classification
                      else {"target-quantile-v1", "vae-target-quantile-v1", "uniform-no-target-v1"})
    if not isinstance(policy, str) or policy not in valid_policies or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid SHAP sampling policy or seed.")
    population = sample_axis["development_rows"]
    positions = identities["sample_positions"]
    expected_limit = 100 if policy.startswith("vae-") else 120
    if (record.get("requested_explanation_rows") != expected_limit
            or len(positions) != min(population, expected_limit) or record.get("explanation_rows") != len(positions)):
        raise ValueError("SHAP explanation size disagrees with the sampling policy.")
    if policy == "uniform-no-target-v1":
        if targets is not None:
            raise ValueError("Uniform SHAP evidence cannot claim a fitted target axis.")
    elif (targets is None or targets.shape != (population,) or targets.dtype.kind not in "fiu"
          or not np.isfinite(targets).all()):
        raise ValueError("Invalid fitted SHAP sampling targets.")
    if classification:
        allocate = _representative_row_positions
        if targets.dtype.kind not in "iu" or set(targets) != set(range(len(scope["class_axis"]))):
            raise ValueError("SHAP sampling labels disagree with the fitted class ordering.")
    else:
        allocate = _regression_distribution_positions

    fitted_ids = identities.get("fitted_sample_ids")
    order = (np.argsort(fitted_ids, kind="stable") if fitted_ids is not None and not policy.startswith("vae-")
             else np.arange(population))
    ordered_targets = None if targets is None else targets[order]
    rng = np.random.RandomState(seed)
    if not np.array_equal(positions, order[allocate(ordered_targets, population, expected_limit, rng)]):
        raise ValueError("SHAP cohort positions disagree with the recorded sampling policy.")
    limit = record.get("requested_background_rows")
    bound = traced.get("background_positions")
    if metadata["kind"] == "tree_path_dependent":
        if (limit is not None or bound is not None or record.get("background_rows") is not None
                or metadata.get("background_source") != "fitted_tree_paths" or "background" in traced):
            raise ValueError("Tree-path SHAP cannot claim explicit background samples.")
    else:
        if (type(limit) is not int or limit < 1 or bound is None or record.get("background_rows") != len(bound)
                or (not policy.startswith("vae-") and limit != (100 if metadata["kind"] == "linear" else 30))
                or not np.array_equal(traced["background_requested_positions"],
                                      order[allocate(ordered_targets, population, limit, rng)])
                or (not policy.startswith("vae-") and len(bound) != min(population, limit))):
            raise ValueError("SHAP background does not match the recorded sampling policy.")
    if classification:
        for key, rows in (("explanation_class_counts", positions), ("background_class_counts", bound)):
            expected = None if rows is None else np.bincount(targets[rows], minlength=len(scope["class_axis"])).tolist()
            if record.get(key) != expected:
                raise ValueError("SHAP class counts disagree with the recorded cohort rows.")


def summary_plot_with_rng(plot, *args, seed, **kwargs):
    parameter = signature(plot).parameters.get("rng")
    if parameter is not None and parameter.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}:
        return plot(*args, rng=np.random.default_rng(seed), **kwargs)
    # Older SHAP exposes no RNG argument. Give its plotting-only call a
    # deterministic legacy state and restore the caller's sequence on exit.
    state = np.random.get_state()
    try:
        np.random.set_state(np.random.RandomState(seed).get_state())
        return plot(*args, **kwargs)
    finally:
        np.random.set_state(state)


def save_beeswarm_evidence(stem, values, features, proteins, labels, seed):
    # Store only the columns visible in the official dot plot, in its original
    # display order. Never publish the underlying sample values in Final.
    # SHAP's sort=False displays the supplied columns in reverse order.
    columns = np.argsort(np.sum(np.abs(values), axis=0))[-20:][::-1]
    digest = hashlib.sha256(Path(f"{stem}_shap_summary_beeswarm.png").read_bytes()).hexdigest()
    np.savez_compressed(
        f"{stem}_shap_beeswarm_evidence.npz", values=np.asarray(values)[:, columns],
        features=np.asarray(features, dtype=float)[:, columns],
        proteins=np.asarray(proteins, dtype=str)[columns], labels=np.asarray(labels, dtype=str)[columns],
        seed=np.asarray(seed, dtype=np.int64), figure_sha256=np.asarray(digest),
    )


def read_beeswarm_evidence(path, figure=None):
    archive = np.load(path, allow_pickle=False)
    if not hasattr(archive, "files"):
        raise ValueError(f"Invalid SHAP beeswarm display archive: {path}")
    with archive:
        if not {"values", "features", "proteins", "labels", "seed", "figure_sha256"}.issubset(archive.files):
            raise ValueError(f"Incomplete SHAP beeswarm display evidence: {path}")
        values, features = archive["values"], archive["features"]
        proteins, labels = archive["proteins"], archive["labels"]
        seed, digest = archive["seed"], archive["figure_sha256"]
        if (proteins.ndim != 1 or labels.ndim != 1 or proteins.dtype.kind != "U" or labels.dtype.kind != "U"
                or seed.ndim != 0 or seed.dtype.kind not in "iu" or digest.ndim != 0 or digest.dtype.kind != "U"):
            raise ValueError(f"Invalid SHAP beeswarm display evidence axes or types: {path}")
        proteins, labels = proteins.tolist(), labels.tolist()
        seed, digest = int(seed.item()), digest.item()
    if (values.dtype.kind not in "fiub" or features.dtype.kind not in "fiub"
            or not isinstance(proteins, list) or not isinstance(labels, list)
            or values.ndim != 2 or values.shape != features.shape or not 1 <= len(proteins) <= 20
            or values.shape[1] != len(proteins) or len(proteins) != len(set(proteins))
            or len(labels) != len(proteins) or not all(isinstance(item, str) and item for item in proteins + labels)
            or not np.isfinite(values).all() or np.isinf(features).any() or seed < 0
            or (figure is not None and digest != hashlib.sha256(Path(figure).read_bytes()).hexdigest())):
        raise ValueError(f"Invalid SHAP beeswarm display evidence in {path}")
    return values, features, proteins, labels, seed


def _bind_shap_cohort(stem, staged_stem, scope, explanation_cohort, explainer_evidence, sample_evidence):
    from core.data_contracts import file_sha256

    arrays, feature_values, feature_names = explanation_cohort
    cohort = Path(f"{staged_stem}_shap_cohort_evidence.npz")
    explainer_metadata, explainer_arrays = explainer_evidence or (None, {})
    sample_metadata, sample_arrays = sample_evidence or (None, {})
    explainer_arrays = dict(explainer_arrays)
    if "background_positions" in explainer_arrays and "fitted_sample_ids" in sample_arrays:
        explainer_arrays["background_sample_ids"] = sample_arrays["fitted_sample_ids"][explainer_arrays["background_positions"]]
    np.savez_compressed(cohort, values=np.stack(arrays), features=np.asarray(feature_values, dtype=float),
                        feature_names=np.asarray(feature_names, dtype=str), **explainer_arrays, **sample_arrays)
    table = Path(f"{stem}_shap_values.csv")
    binding = {
        "table_name": table.name, "table_sha256": file_sha256(table),
        "cohort": {"contract": "mean-abs-over-explained-rows-and-outputs-v1",
                   "name": cohort.name, "sha256": file_sha256(cohort)},
    }
    (cohort.parent / table.name).symlink_to(table.resolve())
    if explainer_metadata is not None:
        binding["cohort"]["explainer"] = explainer_metadata
    if sample_metadata is not None:
        binding["cohort"]["sample_axis"] = sample_metadata
    if scope["task"] == "classification":
        per_class = Path(f"{stem}_per_class_shap.csv")
        if not per_class.is_file():
            raise ValueError(f"Missing class-specific SHAP scientific table: {per_class}")
        binding["per_class_sha256"] = file_sha256(per_class)
        (cohort.parent / per_class.name).symlink_to(per_class.resolve())
    key = "vae_reg" if scope["model"] == "VAE_MLP_reg" else scope["model"]
    manifest = stem.parent / f"{scope['prefix']}_{key}_manifest.json"
    if manifest.is_file():
        binding["fitted_manifest"] = _shap_fit_manifest(manifest, scope)
        (cohort.parent / manifest.name).symlink_to(manifest.resolve())
    return binding, cohort


def publish_shap_cohort_without_figure(stem, scope, cohort, *, explainer_evidence=None, sample_evidence=None):
    from core.publication_utils import commit_figure_files

    stem = Path(stem)
    scope = {**scope, "evidence_scope": "complete_explanation_cohort"}
    validate_beeswarm_output(scope)
    with TemporaryDirectory(prefix=".shap-cohort-stage-", dir=stem.parent) as directory:
        stage = Path(directory)
        binding, archive = _bind_shap_cohort(stem, stage / stem.name, scope, cohort, explainer_evidence, sample_evidence)
        declaration = archive.with_suffix(".json")
        declaration.write_text(json.dumps({"shap_output": scope, "shap_evidence": binding}) + "\n", encoding="utf-8")
        verify_published_shap_table(stage / binding["table_name"], localized=True)
        commit_figure_files({stem.parent / path.name: path for path in (archive, declaration)})


def publish_official_shap_plots(
    stem, beeswarm_values, bar_values, features, proteins, labels, seed, *,
    output_scope=None, explanation_cohort=None, explainer_evidence=None, sample_evidence=None,
):
    import matplotlib.pyplot as plt
    import shap
    from core.data_contracts import file_sha256
    from core.publication_utils import PLOT_FORMATS, commit_figure_files, configure_publication_plots

    configure_publication_plots()
    stem = Path(stem)
    table = Path(f"{stem}_shap_values.csv")
    if output_scope is not None:
        output_scope = {**output_scope, "evidence_scope": "complete_explanation_cohort"}
        validate_beeswarm_output(output_scope)
        if not table.is_file() or explanation_cohort is None:
            raise ValueError(f"Missing SHAP scientific table or explanation cohort: {table}")
        arrays, _, names = explanation_cohort
        ids = list(map(str, names))
        columns = [ids.index(str(protein)) for protein in proteins]
        expected_bar = np.stack(arrays)[:, :, columns]
        bars = np.asarray(bar_values)
        if bars.ndim == 2 and len(expected_bar) == 1:
            bars = bars[np.newaxis, ...]
        if not np.array_equal(bars, expected_bar):
            raise ValueError(f"Official SHAP bar inputs differ from the authoritative output cohort: {stem}")
    with TemporaryDirectory(prefix=".shap-figure-stage-", dir=stem.parent) as directory:
        staged_stem = Path(directory) / stem.name
        outputs = {}
        for kind, values, options in (("beeswarm", beeswarm_values, {}), ("bar", bar_values, {"plot_type": "bar"})):
            png = Path(f"{staged_stem}_shap_summary_{kind}.png")
            try:
                summary_plot_with_rng(shap.summary_plot, values, features, feature_names=labels,
                                      max_display=min(20, len(labels)), show=False, seed=seed, **options)
                plt.savefig(png)
            finally:
                plt.close()
            declaration = png.with_suffix(".figure-formats.json")
            record = json.loads(declaration.read_text(encoding="utf-8"))
            hashes = {fmt: file_sha256(png.with_suffix(f".{fmt}")) for fmt in PLOT_FORMATS}
            if record.get("contract") != "three-format-v1" or record.get("sha256") != hashes:
                raise ValueError(f"Invalid staged SHAP figure formats: {declaration}")
            if output_scope is not None:
                record["shap_output"] = ({**output_scope, "class": None, "scope": "global_bar"}
                                         if kind == "bar" and isinstance(bar_values, list) and len(bar_values) > 1
                                         else output_scope)
                declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
            for suffix in (*PLOT_FORMATS, "figure-formats.json"):
                member = png.with_suffix(f".{suffix}")
                outputs[stem.parent / member.name] = member
        save_beeswarm_evidence(staged_stem, beeswarm_values, features, proteins, labels, seed)
        evidence = Path(f"{staged_stem}_shap_beeswarm_evidence.npz")
        png = Path(f"{staged_stem}_shap_summary_beeswarm.png")
        shown_values, _, shown_proteins, _, _ = read_beeswarm_evidence(evidence, png)
        declaration = png.with_suffix(".figure-formats.json")
        record = json.loads(declaration.read_text(encoding="utf-8"))
        record["shap_evidence"] = {
            "display_name": evidence.name, "display_sha256": file_sha256(evidence),
            "samples": len(shown_values), "proteins": shown_proteins,
            "table_name": table.name if table.is_file() else None,
            "table_sha256": file_sha256(table) if table.is_file() else None,
        }
        if output_scope is not None:
            binding, cohort = _bind_shap_cohort(stem, staged_stem, output_scope, explanation_cohort,
                                               explainer_evidence, sample_evidence)
            record["shap_evidence"].update(binding)
            outputs[stem.parent / cohort.name] = cohort
        declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
        if output_scope is None and table.is_file():
            (Path(directory) / table.name).symlink_to(table.resolve())
        verify_beeswarm_binding(png, record)
        outputs[stem.parent / evidence.name] = evidence
        commit_figure_files(outputs)


def verify_beeswarm_binding(figure, declaration, *, check_classes=True):
    from core.data_contracts import file_sha256

    binding = declaration.get("shap_evidence")
    if not isinstance(binding, dict) or not figure.name.endswith("_shap_summary_beeswarm.png"):
        raise ValueError(f"Invalid SHAP display binding: {figure}")
    stem = figure.name.removesuffix("_shap_summary_beeswarm.png")
    display = figure.with_name(f"{stem}_shap_beeswarm_evidence.npz")
    if (binding.get("display_name") != display.name or not display.is_file()
            or file_sha256(display) != binding.get("display_sha256")):
        raise ValueError(f"Missing or altered SHAP display evidence: {display}")
    values, features, proteins, _, _ = read_beeswarm_evidence(display, figure)
    if binding.get("samples") != len(values) or binding.get("proteins") != proteins:
        raise ValueError(f"SHAP display axes disagree with their declaration: {display}")
    _verify_shap_scientific_source(figure, stem, declaration.get("shap_output"), binding, values, features, proteins,
                                   check_classes=check_classes)


def _verify_shap_scientific_source(anchor, stem, output, binding, values, features, proteins, *,
                                   check_classes=True, statistics_only=False, class_errors=None):
    from core.data_contracts import file_sha256, read_protein_evidence

    if not isinstance(binding, dict):
        raise ValueError(f"Invalid SHAP scientific binding: {anchor}")
    if output is not None:
        validate_beeswarm_output(output)
        if stem != f"{output['prefix']}_{output['model']}":
            raise ValueError(f"SHAP run or model identity mismatch: {anchor}")
    model = binding.get("fitted_manifest")
    if model is not None:
        if output is None or not isinstance(model, dict):
            raise ValueError(f"Invalid fitted-model provenance for SHAP: {anchor}")
        key = "vae_reg" if output["model"] == "VAE_MLP_reg" else output["model"]
        path = anchor.with_name(f"{output['prefix']}_{key}_manifest.json")
        if not path.is_file() or _shap_fit_manifest(path, output) != model:
            raise ValueError(f"SHAP fitted-model generation changed: {path}")
    table = anchor.with_name(f"{stem}_shap_values.csv")
    complete = output is not None and output.get("evidence_scope") == "complete_explanation_cohort"
    has_table_binding = "table_name" in binding or "table_sha256" in binding
    if (complete or has_table_binding) and binding.get("table_name") != table.name:
        raise ValueError(f"Missing SHAP scientific table binding: {table}")
    if output is not None and not has_table_binding and model is None:
        raise ValueError(f"Missing fitted or tabular SHAP scientific source: {anchor}")
    if binding.get("table_name") is not None:
        if not table.is_file() or binding["table_name"] != table.name or file_sha256(table) != binding.get("table_sha256"):
            raise ValueError(f"Missing or altered SHAP scientific table: {table}")
        evidence = read_protein_evidence(table)
        if (not {"Feature", "IsTrueSHAP", "Model", "Task", "AttributionScale"}.issubset(evidence)
                or not evidence["Feature"].is_unique or not set(proteins).issubset(evidence["Feature"])
                or not evidence["IsTrueSHAP"].eq(True).fillna(False).all()
                or (output and (not evidence["Model"].eq(output["model"]).all()
                                or not evidence["Task"].eq(output["task"]).all()
                                or not evidence["AttributionScale"].eq(output["output"]).fillna(False).all()))):
            raise ValueError(f"Scientific SHAP evidence contradicts its display declaration: {table}")
        if complete:
            if "cohort" not in binding:
                raise ValueError(f"Missing scientific SHAP cohort declaration: {anchor}")
            _verify_beeswarm_cohort(anchor, stem, evidence, binding, output, values, features, proteins,
                                     check_classes=check_classes, statistics_only=statistics_only,
                                     class_errors=class_errors)
    if not complete and "cohort" in binding:
        raise ValueError(f"Undeclared scientific SHAP cohort scope: {anchor}")


def verify_published_shap_table(table: Path, *, localized=False, statistics_only=False, class_errors=None) -> dict | None:
    """Verify linked SHAP evidence and return its declaration when available."""
    source = table if localized else published_shap_source(table)
    stem = source.name.removesuffix("_shap_values.csv")
    png = source.with_name(f"{stem}_shap_summary_beeswarm.png")
    cohort = source.with_name(f"{stem}_shap_cohort_evidence.npz")
    declaration = png.with_suffix(".figure-formats.json")
    cohort_declaration = cohort.with_suffix(".json")
    if cohort_declaration.is_file():
        if declaration.exists() or (png.exists() and not statistics_only):
            raise ValueError(f"Conflicting SHAP figure and scientific-only cohort declarations: {source}")
        record = json.loads(cohort_declaration.read_text(encoding="utf-8"))
        if (not isinstance(record, dict) or not isinstance(record.get("shap_evidence"), dict)
                or not isinstance(record.get("shap_output"), dict)
                or record["shap_output"].get("evidence_scope") != "complete_explanation_cohort"):
            raise ValueError(f"Invalid scientific-only SHAP cohort declaration: {source}")
        _verify_shap_scientific_source(cohort_declaration, stem, record["shap_output"], record["shap_evidence"],
                                       None, None, [], class_errors=class_errors)
        return record
    if not declaration.is_file():
        if cohort.exists() or cohort.is_symlink():
            raise ValueError(f"Missing declaration for the scientific SHAP cohort: {cohort}")
        return
    try:
        record = json.loads(declaration.read_text(encoding="utf-8"))
    except ValueError:
        if statistics_only and not (cohort.exists() or cohort.is_symlink()):
            return None  # Broken display metadata cannot attest independently readable historical statistics.
        raise
    if not isinstance(record, dict):
        if statistics_only and not (cohort.exists() or cohort.is_symlink()):
            return None
        raise ValueError(f"Invalid scientific SHAP figure declaration: {declaration}")
    if "shap_evidence" in record:
        if statistics_only:
            if (not isinstance(record["shap_evidence"], dict)
                    and not (cohort.exists() or cohort.is_symlink())
                    and not (isinstance(record.get("shap_output"), dict)
                             and record["shap_output"].get("evidence_scope") == "complete_explanation_cohort")):
                return None
            # A display subset and its rendered bytes are not inputs to the global statistic.
            _verify_shap_scientific_source(png, stem, record.get("shap_output"), record["shap_evidence"],
                                           None, None, [], statistics_only=True, class_errors=class_errors)
        else:
            verify_beeswarm_binding(png, record)
    elif (cohort.exists() or cohort.is_symlink() or
          (isinstance(record.get("shap_output"), dict)
           and record["shap_output"].get("evidence_scope") == "complete_explanation_cohort")):
        raise ValueError(f"Missing binding for the scientific SHAP cohort: {cohort}")
    return record


def require_shap_task_reuse(table, fit_manifest, *, task, model, prefix, task_seed,
                            native_background, top_n, historical_neural=None):
    """Apply task eligibility separately from historical scientific readability."""
    from core.data_contracts import read_protein_evidence
    from core.publication_utils import DEFAULT_RANDOM_STATE, PLOT_FORMATS

    source = published_shap_source(table)
    record = verify_published_shap_table(source, localized=True)
    if not record or not (binding := record.get("shap_evidence")) or not (cohort := binding.get("cohort")):
        raise ValueError("No verified complete SHAP cohort for current task reuse.")
    scope = record["shap_output"]
    fit = _shap_fit_manifest(fit_manifest, {"task": task, "model": model})
    if (any(scope.get(k) != v for k, v in (("task", task), ("model", model), ("prefix", prefix)))
            or binding.get("fitted_manifest") != fit or not fit["input_sha256"]
            or (cohort.get("sample_axis") or {}).get("input_sha256") != fit["input_sha256"]):
        raise ValueError("SHAP evidence does not bind the requested fitted generation and input dataset.")
    native = model in {"vae", "vaemlp", "VAE_MLP_reg", "MLP_in_VAE_reg"}
    seed = DEFAULT_RANDOM_STATE if native else task_seed
    scientific = cohort.get("explainer") or {}
    sampling = scientific.get("sampling")
    kind = scientific.get("kind")
    policy = ("class-proportional-v1" if task == "classification" else "target-quantile-v1")
    if native:
        policy = f"vae-{policy}"
        expected = ("classification_probability" if task == "classification" else "regression_prediction")
        conditional = model in {"vae", "VAE_MLP_reg"}
        if (kind != "permutation" or scope["output"] != expected + ("_conditional_latent" if conditional else "")
                or (conditional and scope.get("latent_seed") != DEFAULT_RANDOM_STATE)):
            raise ValueError("Neural SHAP output or fixed-latent interpretation differs from the requested task.")
    budget = native_background if native else {"permutation": 30, "linear": 100, "tree_path_dependent": None}.get(kind)
    if sampling is not None:
        if (sampling.get("policy") != policy or sampling.get("seed") != seed
                or sampling.get("requested_background_rows") != budget
                or (kind == "permutation" and scientific.get("explainer_seed") != seed)):
            raise ValueError("SHAP sampling policy, budget or seed is incompatible with the current task.")
    elif not (native and historical_neural is not None):
        raise ValueError("Historical SHAP has no verified current sampling policy.")
    rows = read_protein_evidence(source)
    if "FeatureRole" not in rows or not rows["FeatureRole"].isin(("BIOMARKER", "COVARIATE")).all():
        raise ValueError("SHAP reuse requires verified feature roles.")
    expected_top = rows.loc[rows["FeatureRole"].eq("BIOMARKER")].head(top_n)
    stem = source.name.removesuffix("_shap_values.csv")
    top = read_protein_evidence(source.with_name(f"{stem}_top_shap_biomarkers.csv"))
    if (top["Feature"].tolist() != expected_top["Feature"].tolist()
            or not np.array_equal(top["Rank"], np.arange(1, len(expected_top) + 1))
            or not np.array_equal(top["ImportanceValue"], expected_top["ImportanceValue"])):
        raise ValueError("SHAP Top Biomarkers do not match the requested presentation.")
    if sampling is None:
        historical_neural(source.with_name(cohort["name"]), scope, rows, budget)
    elif scope.get("display_features") != "biomarkers_only":
        raise ValueError("SHAP reuse requires the protein-only presentation contract.")
    if "display_name" in binding:
        display = source.with_name(binding["display_name"])
        figure = source.with_name(f"{stem}_shap_summary_beeswarm.png")
        _, _, proteins, _, plot_seed = read_beeswarm_evidence(display, figure)
        if plot_seed != task_seed or not set(proteins) <= set(rows.loc[rows["FeatureRole"].eq("BIOMARKER"), "Feature"]):
            raise ValueError("SHAP display roles or plot seed do not match the current task.")
        if record.get("contract") != "three-format-v1" or any(
                record["sha256"].get(ext) != hashlib.sha256(figure.with_suffix(f".{ext}").read_bytes()).hexdigest()
                for ext in PLOT_FORMATS):
            raise ValueError("SHAP reuse requires verified PNG, PDF and TIFF companions.")
    return source


def _verify_beeswarm_cohort(figure, stem, table, binding, scope, display, display_features, proteins, *,
                            check_classes=True, statistics_only=False, class_errors=None):
    from core.data_contracts import file_sha256
    record = binding["cohort"]
    archive_path = figure.with_name(f"{stem}_shap_cohort_evidence.npz")
    if (scope is None or not isinstance(record, dict)
            or record.get("contract") != "mean-abs-over-explained-rows-and-outputs-v1"
            or record.get("name") != archive_path.name or not archive_path.is_file()
            or file_sha256(archive_path) != record.get("sha256")):
        raise ValueError(f"Missing or changed full SHAP explanation cohort: {archive_path}")
    archive = np.load(archive_path, allow_pickle=False)
    if not hasattr(archive, "files"):
        raise ValueError(f"Invalid scientific SHAP cohort archive: {archive_path}")
    with archive:
        if not {"values", "features", "feature_names"}.issubset(archive.files):
            raise ValueError(f"Incomplete scientific SHAP cohort: {archive_path}")
        arrays, features = archive["values"], archive["features"]
        names = archive["feature_names"].tolist()
        traced = {name: archive[name] for name in ("base_values", "evaluated_output", "background", "background_positions",
                                                  "background_requested_positions", "background_sample_ids",
                                                  "fitted_sampling_targets", "positive_class_probability") if name in archive}
        identities = {name: archive[name] for name in ("sample_positions", "fitted_sample_ids", "sample_ids") if name in archive}
    classification = scope["task"] == "classification"
    labels = scope["class_axis"] if classification else [None]
    if (not isinstance(names, list) or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names) or set(names) != set(table["Feature"])
            or arrays.dtype.kind not in "fiub" or features.dtype.kind not in "fiub"
            or arrays.ndim != 3 or (arrays.shape[0] != len(labels) and not (len(labels) == 2 and arrays.shape[0] == 1))
            or not arrays.shape[1] or features.shape != arrays.shape[1:] or arrays.shape[2] != len(names)
            or not np.isfinite(arrays).all() or np.isinf(features).any()):
        raise ValueError(f"Invalid scientific SHAP cohort axes or values: {archive_path}")
    labels = labels if arrays.shape[0] != 1 else labels[-1:]
    if "sample_axis" in record or identities:
        _verify_shap_cohort_samples(record.get("sample_axis"), identities, arrays.shape[1],
                                    binding.get("fitted_manifest"))
    metadata = record.get("explainer")
    if metadata is not None or traced:
        if (not isinstance(metadata, dict) or metadata.get("kind") not in {"permutation", "linear", "tree_path_dependent"}
                or metadata.get("link") != "identity" or metadata.get("base_axis") not in {"output", "sample_output"}
                or not {"base_values", "evaluated_output"}.issubset(traced)):
            raise ValueError(f"Invalid SHAP output reconstruction evidence: {archive_path}")
        if "background" in traced:
            background = traced["background"]
            if background.ndim != 2 or background.shape != (metadata.get("background_rows"), len(names)) or np.isinf(background).any():
                raise ValueError(f"Invalid SHAP effective background axes: {archive_path}")
        elif "background_rows" in metadata:
            raise ValueError(f"Missing SHAP effective background evidence: {archive_path}")
        _verify_shap_background_samples(metadata, traced, record.get("sample_axis"), identities, archive_path,
                                        features=features)
        verify_shap_additivity(list(arrays), traced["base_values"], traced["evaluated_output"],
                               sample_bases=metadata["base_axis"] == "sample_output", context=scope["model"])
        _verify_shap_sampling(metadata, traced, record.get("sample_axis"), identities, scope)
        verify_binary_direction(scope, metadata, arrays, traced)
        if scope["output"] in {"classification_probability", "classification_probability_conditional_latent"}:
            from core.classification_metrics import validate_class_probabilities

            prediction = traced["evaluated_output"]
            if arrays.shape[0] > 1:
                validate_class_probabilities(prediction, arrays.shape[0], "SHAP explained probabilities",
                                             source_dtype=prediction.dtype)
            elif ((prediction < 0) | (prediction > 1)).any():
                raise ValueError("Invalid SHAP explained positive-class probability.")
    means = np.mean(np.abs(arrays), axis=1, dtype=np.float64)
    global_mean = means.mean(axis=0)
    ordered = table.set_index("Feature").loc[names]
    for column in ("MeanAbsSHAP", "ImportanceValue"):
        # Compare means over all explained rows and actual outputs, not a
        # selected-output display subset. Permit decimal CSV roundoff only.
        if column not in ordered or not np.allclose(ordered[column].to_numpy(dtype=float), global_mean,
                                                  rtol=1e-12, atol=0):
            raise ValueError(f"SHAP {column} does not match the scientific explanation cohort: {archive_path}")
    selected = labels.index(scope["class"]) if scope["class"] in labels else None
    if selected is None or (classification and scope["class"] != scope["class_axis"][-1]):
        raise ValueError(f"SHAP displayed output does not match its declared class: {figure}")
    roles = None
    if scope.get("display_features") == "biomarkers_only":
        if "FeatureRole" not in ordered or not ordered["FeatureRole"].isin(("BIOMARKER", "COVARIATE")).all():
            raise ValueError(f"Missing or invalid SHAP feature roles: {archive_path}")
        roles = ordered["FeatureRole"].to_dict()
    kept = np.flatnonzero(shap_display_mask(global_mean, names, roles))
    if display is None and not statistics_only:
        if len(kept):
            raise ValueError(f"A scientific-only SHAP cohort cannot omit displayable attributions: {figure}")
    elif display is not None:
        rank = np.argsort(np.sum(np.abs(arrays[selected][:, kept]), axis=0))[-20:][::-1]
        columns = kept[rank]
        if ([names[i] for i in columns] != proteins or not np.array_equal(arrays[selected][:, columns], display)
                or not np.array_equal(features[:, columns], display_features, equal_nan=True)):
            raise ValueError(f"SHAP figure subset does not match its scientific explanation cohort: {figure}")
    if classification and check_classes:
        try:
            _verify_class_statistics(figure.with_name(f"{stem}_per_class_shap.csv"), binding, scope,
                                     labels, names, arrays, means)
        except (ValueError, OSError) as exc:
            if class_errors is None:
                raise
            class_errors.append(str(exc))


def _verify_class_statistics(path, binding, scope, labels, names, arrays, means):
    from core.data_contracts import file_sha256, read_per_class_shap_evidence

    if not path.is_file() or file_sha256(path) != binding.get("per_class_sha256"):
        raise ValueError(f"Missing or changed per-class SHAP table: {path}")
    classes = read_per_class_shap_evidence(path)
    if (not {"AttributionScale", "MeanAbsSHAP"}.issubset(classes)
            or set(classes["ClassName"]) != set(labels)
            or not classes["AttributionScale"].eq(scope["output"]).fillna(False).all()):
        raise ValueError(f"Per-class SHAP output identity disagrees with its explanation cohort: {path}")
    for index, label in enumerate(labels):
        evidence = classes.loc[classes["ClassName"].eq(label)].set_index("Feature")
        if not evidence.index.is_unique or set(evidence.index) != set(names):
            raise ValueError(f"Per-class SHAP features disagree with their explanation cohort: {path}")
        evidence = evidence.loc[names]
        signed_error = np.abs(evidence["MeanSHAP"].to_numpy() - arrays[index].mean(axis=0, dtype=np.float64))
        # Reduction order can change cancellation of signed values; bound
        # the effect relative to the actual sum of absolute contributions.
        signed_bound = 1e-12 + 4 * arrays.shape[1] * np.finfo(np.float64).eps
        if (not np.allclose(evidence["MeanAbsSHAP"], means[index], rtol=1e-12, atol=0)
                or (signed_error > signed_bound * means[index]).any()):
            raise ValueError(f"Per-class SHAP means disagree with their explanation cohort: {path}")


def _verify_shap_cohort_samples(metadata, arrays, n, fitted_manifest):
    if not isinstance(metadata, dict):
        raise ValueError("Missing SHAP sample-axis declaration.")
    status, population = metadata.get("status"), metadata.get("development_rows")
    positions = arrays.get("sample_positions")
    if (status not in {"unrecoverable_historical", "source_has_no_sample_id", "recorded_source_sample_ids"}
            or type(population) is not int or population < n or positions is None or positions.shape != (n,)
            or positions.dtype.kind not in "iu" or ((positions < 0) | (positions >= population)).any()
            or len(set(positions)) != n):
        raise ValueError("Invalid SHAP explanation row positions or development sample count.")
    digest = metadata.get("input_sha256")
    if status != "unrecoverable_historical":
        if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or not fitted_manifest or fitted_manifest.get("input_sha256") != digest):
            raise ValueError("SHAP fitted sample provenance disagrees with its input dataset.")
    elif digest is not None:
        raise ValueError("Historical SHAP sample provenance cannot attest an input dataset.")
    if status == "recorded_source_sample_ids":
        fitted, selected = arrays.get("fitted_sample_ids"), arrays.get("sample_ids")
        if (fitted is None or selected is None or fitted.shape != (population,)
                or fitted.dtype.kind != "U" or selected.dtype.kind != "U"
                or any(not value.strip() for value in fitted) or len(set(fitted)) != population
                or not np.array_equal(fitted[positions], selected)):
            raise ValueError("Missing, duplicate or reordered original SampleIDs in the SHAP cohort.")
    elif {"fitted_sample_ids", "sample_ids"} & arrays.keys():
        raise ValueError("Unverified SHAP sample evidence cannot claim original SampleIDs.")


def _verify_shap_background_samples(metadata, traced, sample_axis, identities, archive_path, *, features=None):
    requested, positions = (traced.get(key) for key in ("background_requested_positions", "background_positions"))
    ids = traced.get("background_sample_ids")
    if requested is None and positions is None and ids is None and metadata.get("background_source") != "development_rows":
        return  # Historical explanation artifacts did not attest original masker rows.
    limit = metadata.get("background_max_samples")
    if (metadata.get("background_source") != "development_rows" or metadata["kind"] not in {"linear", "permutation"}
            or type(limit) is not int or limit < 1
            or requested is None or requested.ndim != 1 or requested.dtype.kind not in "iu"
            or not len(requested) or len(set(requested)) != len(requested) or (requested < 0).any()
            or positions is None or positions.dtype.kind not in "iu"
            or positions.shape != (min(limit, len(requested)),)
            or len(set(positions)) != len(positions)
            or len(positions) != metadata.get("background_rows")
            or not np.isin(positions, requested).all()
            or (len(requested) <= limit and not np.array_equal(positions, requested))
            or (sample_axis is not None and (requested >= sample_axis["development_rows"]).any())):
        raise ValueError(f"Invalid SHAP background sample positions: {archive_path}")
    fitted = identities.get("fitted_sample_ids")
    if ((fitted is None and ids is not None)
            or (fitted is not None and (ids is None or ids.dtype.kind != "U" or not np.array_equal(fitted[positions], ids)))):
        raise ValueError(f"SHAP background SampleIDs do not match their fitted row positions: {archive_path}")
    if features is not None and "sample_positions" in identities:
        # Only rows common to both cohorts can be checked against the explained matrix.
        _, bg_rows, explained_rows = np.intersect1d(
            positions, identities["sample_positions"], assume_unique=True, return_indices=True,
        )
        if not np.array_equal(traced["background"][bg_rows], features[explained_rows], equal_nan=True):
            raise ValueError(f"SHAP background features disagree with explained rows: {archive_path}")


def _shap_fit_manifest(path, output):
    from core.data_contracts import file_sha256

    info = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(info, dict) or info.get("task") != output["task"] or info.get("model") != output["model"]:
        raise ValueError(f"Wrong fitted model or task in SHAP manifest: {path}")
    final_fit, source = info.get("final_fit", {}), info.get("input", {})
    if (not isinstance(final_fit, dict) or not isinstance(source, dict)
            or ("final_fit" in info and final_fit.get("status") != "available")):
        raise ValueError(f"Invalid fitted-model provenance in SHAP manifest: {path}")
    return {"name": path.name, "sha256": file_sha256(path), "input_sha256": source.get("sha256")}


def validate_beeswarm_output(output):
    allowed = {
        "classification": {"classification_raw_margin", "classification_decision_logit",
                           "classification_probability", "classification_probability_conditional_latent"},
        "regression": {"regression_prediction", "regression_prediction_conditional_latent"},
    }
    if (not isinstance(output, dict) or not all(isinstance(output.get(k), str) and output[k]
                                               for k in ("task", "prefix", "model", "output", "scope"))
            or output["output"] not in allowed.get(output["task"], set())):
        raise ValueError("Invalid SHAP explained-output identity.")
    if output["output"].endswith("_conditional_latent") and (
        type(output.get("latent_seed")) is not int or output["latent_seed"] < 0
    ):
        raise ValueError("Conditional SHAP evidence requires a fixed latent draw seed.")
    if output.get("evidence_scope") not in (None, "complete_explanation_cohort"):
        raise ValueError("Invalid scientific SHAP evidence scope.")
    if output.get("display_features") not in (None, "biomarkers_only"):
        raise ValueError("Invalid SHAP display feature scope.")
    if output["task"] == "classification":
        classes = output.get("class_axis")
        if (not isinstance(classes, list) or len(classes) < 2
                or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes)
                or output["scope"] != "one_class" or output.get("class") not in classes):
            raise ValueError("Invalid SHAP selected class and class axis.")
    elif output["scope"] != "scalar_prediction" or output.get("class") is not None:
        raise ValueError("Regression SHAP evidence must describe a scalar prediction.")


def redraw_beeswarm_if_changed(source, figure, output, display_names):
    import matplotlib.pyplot as plt
    import shap
    from core.publication_utils import configure_publication_plots

    values, features, proteins, old_labels, seed = read_beeswarm_evidence(source, figure)
    names = [display_names[protein] if display_names.get(protein, protein) != protein else old
             for protein, old in zip(proteins, old_labels, strict=True)]
    if names == old_labels:
        return False
    configure_publication_plots()
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        summary_plot_with_rng(shap.summary_plot, values, features, feature_names=names,
                              max_display=len(names), sort=False, show=False, seed=seed)
        plt.savefig(target)
    finally:
        plt.close()
    return True
