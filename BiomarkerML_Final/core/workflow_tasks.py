from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from core.sample_feasibility import MODEL_FIT_STATES, RegressionLossOutOfRange, StructuralInfeasibility, fit_unavailability
from joblib._parallel_backends import LokyBackend

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
for path in [
    ROOT,
    SCRIPT_DIR,
    ROOT / "engines",
    ROOT / "engines" / "classification",
    ROOT / "engines" / "regression",
    ROOT / "engines" / "deep_learning",
    ROOT / "engines" / "reliability",
]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from .task_interfaces import model_input_with_label, require_directory, require_file, resolve_models, validate_tabular_input
    from .publication_utils import (
        add_common_cli_arguments,
        build_output_prefix,
        ensure_publication_report_alias,
        set_global_seed,
        stage_task_inputs,
        task_output_dir,
        task_run_context,
        write_artifact_alias,
    )
    from .execution_profile import cleanup_execution_cache, prepare_execution_profile
except ImportError:
    from task_interfaces import model_input_with_label, require_directory, require_file, resolve_models, validate_tabular_input
    from publication_utils import (
        add_common_cli_arguments,
        build_output_prefix,
        ensure_publication_report_alias,
        set_global_seed,
        stage_task_inputs,
        task_output_dir,
        task_run_context,
        write_artifact_alias,
    )
    from execution_profile import cleanup_execution_cache, prepare_execution_profile


class _WorkflowLokyBackend(LokyBackend):
    def configure(self, n_jobs=1, parallel=None, prefer=None, require=None, **kwargs):
        kwargs["idle_worker_timeout"] = None
        # Loky workers start fresh Python interpreters, so the model-worker warning
        # filter must be installed by the executor rather than only by its parent.
        kwargs.setdefault("initializer", _install_sklearn_parallel_delayed_warning_filter)
        return super().configure(
            n_jobs=n_jobs,
            parallel=parallel,
            prefer=prefer,
            require=require,
            **kwargs,
        )

SKLEARN_PARALLEL_DELAYED_WARNING = (
    r".*(?:"
    r"`sklearn\.utils\.parallel\.Parallel` needs to be used in conjunction with "
    r"`sklearn\.utils\.parallel\.delayed` instead of `joblib\.delayed`"
    r"|"
    r"`sklearn\.utils\.parallel\.delayed` should be used with "
    r"`sklearn\.utils\.parallel\.Parallel` to make it possible to propagate the "
    r"scikit-learn configuration of the current thread to the joblib workers"
    r").*"
)

SKLEARN_PARALLEL_DELAYED_PYTHONWARNINGS = ",".join(
    (
        "ignore:`sklearn.utils.parallel.Parallel` needs to be used in conjunction with "
        "`sklearn.utils.parallel.delayed` instead of `joblib.delayed`:UserWarning",
        "ignore:`sklearn.utils.parallel.delayed` should be used with "
        "`sklearn.utils.parallel.Parallel` to make it possible to propagate the "
        "scikit-learn configuration of the current thread to the joblib workers:UserWarning",
    )
)


def _install_sklearn_parallel_delayed_warning_filter() -> None:
    """Install the exact sklearn nested-parallel warning filter in each loky worker."""
    warnings.filterwarnings(
        "ignore",
        message=SKLEARN_PARALLEL_DELAYED_WARNING,
        category=UserWarning,
    )


@contextmanager
def _suppress_nested_sklearn_parallel_delayed_warning():
    previous = os.environ.get("PYTHONWARNINGS")
    os.environ["PYTHONWARNINGS"] = (
        SKLEARN_PARALLEL_DELAYED_PYTHONWARNINGS
        if not previous
        else f"{previous},{SKLEARN_PARALLEL_DELAYED_PYTHONWARNINGS}"
    )
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=SKLEARN_PARALLEL_DELAYED_WARNING,
                category=UserWarning,
            )
            yield
    finally:
        if previous is None:
            os.environ.pop("PYTHONWARNINGS", None)
        else:
            os.environ["PYTHONWARNINGS"] = previous


LOKY_REPLACED_WORKER_WARNING = (
    r"^A worker stopped while some jobs were given to the executor\. "
    r"This can be caused by a too short worker timeout or by a memory leak\.$"
)


@contextmanager
def _suppress_benign_loky_worker_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=LOKY_REPLACED_WORKER_WARNING,
            category=UserWarning,
            module=r"^joblib\.externals\.loky\.process_executor$",
        )
        yield


def common_parser(description: str, *, require_input: bool = True, input_help: str = "Input CSV file or task input directory.") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_common_cli_arguments(parser, require_input=require_input, input_help=input_help)
    return parser


@contextmanager
def task_execution_profile(
    args,
    task: str,
    *,
    models: list[str] | None = None,
    task_type: str | None = None,
    shap_enabled: bool = False,
    ppi_enabled: bool = False,
    benchmark_enabled: bool = False,
    original_analysis=None,
):
    report_dir = task_output_dir(args.outdir, "resource_report")
    report = prepare_execution_profile(
        input_path=getattr(args, "input", None),
        outdir=getattr(args, "outdir", "."),
        report_dir=report_dir,
        task_name=task,
        profile=getattr(args, "profile", "balanced"),
        requested_jobs=getattr(args, "jobs", None),
        models=models or [],
        task_type=task_type or task,
        shap_enabled=shap_enabled,
        ppi_enabled=ppi_enabled,
        benchmark_enabled=benchmark_enabled,
        **({"original_analysis": original_analysis} if original_analysis is not None else {}),
    )
    args.jobs = report.settings.joblib_workers
    completed = False
    try:
        yield report
        completed = True
    finally:
        if completed:
            cleanup_execution_cache(report.settings)


def run_preprocess(args) -> None:
    require_file(args.input, "Preprocessing input CSV")
    prefix = build_output_prefix(args.input, args.prefix)
    methods = args.methods or ["pca", "kpca", "umap", "tsne", "pls"]
    with task_execution_profile(args, "preprocess", models=methods, task_type="preprocess"):
        set_global_seed(args.seed)
        env = dict(os.environ)
        pythonpath = ":".join([str(ROOT), str(SCRIPT_DIR)])
        env["PYTHONPATH"] = pythonpath + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        role_arguments = []
        role_arguments.extend(["--label", getattr(args, "label", "Label")])
        if getattr(args, "task", None) is not None:
            role_arguments.extend(["--task-type", args.task])
        if getattr(args, "covariates", None):
            role_arguments.extend(["--covariates", *args.covariates])
        if getattr(args, "categorical_covariates", None):
            role_arguments.extend(["--categorical-covariates", *args.categorical_covariates])
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "engines" / "preprocessing" / "Step1_Preprocessing.py"),
                "--input",
                str(Path(args.input).resolve()),
                "--prefix",
                prefix,
                "--outdir",
                str(Path(args.outdir).resolve()),
                "--jobs",
                str(args.jobs),
                "--methods",
                *methods,
                "--dimensions",
                str(args.dimensions),
                "--seed",
                str(args.seed),
                *role_arguments,
            ],
            env=env,
        )


def run_classification(args) -> list[str]:
    from engines.classification import run_model

    models = resolve_models("classification", args.models)
    if len(models) != len(set(models)):
        raise SystemExit("ERROR: Cannot schedule duplicate classification model identities or case aliases.")
    label = getattr(args, "label", "Label")
    input_path = validate_tabular_input(args.input, label, getattr(args, "covariates", None), getattr(args, "categorical_covariates", None), task="classification")
    prefix = build_output_prefix(input_path, args.prefix)
    input_path = model_input_with_label(input_path, label, args.outdir, "classification", prefix)
    with task_execution_profile(args, "classification", models=models, task_type="classification"):
        set_global_seed(args.seed)
        with task_run_context(args.outdir, "classification") as outdir:
            print(f"Classification models queued: {', '.join(models)}")
            return _run_isolated_model_tasks(run_model, args, outdir, input_path, prefix, models, "classification")


def run_regression(args) -> list[str]:
    from engines.regression import run_model

    models = resolve_models("regression", args.models)
    if len(models) != len(set(models)):
        raise SystemExit("ERROR: Cannot schedule duplicate regression model identities or case aliases.")
    label = getattr(args, "label", "Label")
    input_path = validate_tabular_input(args.input, label, getattr(args, "covariates", None), getattr(args, "categorical_covariates", None))
    prefix = build_output_prefix(input_path, args.prefix)
    input_path = model_input_with_label(input_path, label, args.outdir, "regression", prefix)
    with task_execution_profile(args, "regression", models=models, task_type="regression"):
        set_global_seed(args.seed)
        with task_run_context(args.outdir, "regression") as outdir:
            print(f"Regression models queued: {', '.join(models)}")
            return _run_isolated_model_tasks(run_model, args, outdir, input_path, prefix, models, "regression")


def _model_artifact(source: Path, model_folder: str, filename: str, *, required: bool = True) -> Path | None:
    candidates = [path for path in (source / filename, source / model_folder / filename) if path.is_file()]
    if len(candidates) > 1 and not os.path.samefile(*candidates):
        def digest(path: Path) -> bytes:
            value = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(chunk)
            return value.digest()

        if digest(candidates[0]) != digest(candidates[1]):
            raise SystemExit(f"ERROR: Ambiguous model artifact '{filename}': {', '.join(map(str, candidates))}")
    if candidates:
        return candidates[0]
    if required:
        raise SystemExit(f"ERROR: Required fitted-model artifact '{filename}' not found in {source} or {source / model_folder}.")
    return None


def _shap_artifacts(source: Path, prefix: str, models: list[str], task: str, aliases: dict[str, str]) -> list[Path]:
    selected: list[Path] = []
    for model in models:
        key = aliases[model]
        optional = ()
        manifest_name = f"{prefix}_vae_reg_manifest.json" if model == "VAE_reg" else f"{prefix}_{key}_manifest.json"
        manifest = _model_artifact(source, model, manifest_name)
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"ERROR: Cannot read model manifest '{manifest}': {exc}") from exc
        if not isinstance(metadata, dict) or metadata.get("task") != task or metadata.get("model") != key:
            raise SystemExit(f"ERROR: Model manifest '{manifest}' does not match {task}/{key} and its fitted artifact.")
        historical_neural = (model in {"VAE", "MLPVAE", "VAE_reg", "MLPVAE_reg"}
                             and not {"artifacts", "final_fit", "fitted_artifact_sha256"} & metadata.keys())
        declared = metadata.get("artifacts")
        if not historical_neural and not isinstance(declared, list):
            raise SystemExit(f"ERROR: Model manifest '{manifest}' does not match {task}/{key} and its fitted artifact.")
        declared = declared or ()
        if task == "classification":
            bundle = f"{prefix}_{key}_final_artifact.pkl"
            if model == "MLPVAE" and (
                (historical_neural and _model_artifact(source, model, bundle, required=False) is not None)
                or (not historical_neural and bundle in declared)
            ):
                names = [bundle]
                names.extend(name for part in ("model", "scaler", "data")
                             if (name := f"{prefix}_{key}_{part}.pkl") in declared)
            else:
                names = [f"{prefix}_{key}_model.pkl", f"{prefix}_{key}_data.pkl"]
                if model in {"VAE", "MLPVAE"}:
                    names.append(f"{prefix}_{key}_scaler.pkl")
                if model == "VAE":
                    optional = (f"{prefix}_{key}_final_artifact.pkl",)
        elif model == "MLPVAE_reg":
            names = [f"{prefix}_{key}_final_artifact.pkl"]
            if (companion := f"{prefix}_{key}_best_model.pkl") in declared:
                names.append(companion)
        elif model == "VAE_reg":
            names = [f"{prefix}_vae_reg_model.pkl", f"{prefix}_vae_reg_scaler.pkl", f"{prefix}_vae_reg_data.pkl"]
            optional = (f"{prefix}_{key}_final_artifact.pkl",)
        else:
            names = [f"{prefix}_{key}_best_model.pkl"]
            data_name = f"{prefix}_{key}_data.pkl"
            data = _model_artifact(source, model, data_name, required=data_name in declared)
            if data is None:
                names.extend((f"{prefix}_{key}_X.npy", f"{prefix}_{key}_feature_names.npy"))
            else:
                names.append(data.name)
            optional = (f"{prefix}_{key}_final_artifact.pkl",)
        if not historical_neural and names[0] not in declared:
            raise SystemExit(f"ERROR: Model manifest '{manifest}' does not match {task}/{key} and its fitted artifact.")
        required_paths = [_model_artifact(source, model, name) for name in names]
        from core.data_contracts import verify_fitted_artifacts

        extra = [path for name in optional
                 if (path := _model_artifact(source, model, name, required=name in declared)) is not None]
        verify_fitted_artifacts(manifest, task, key, [*required_paths, *extra], metadata=metadata)
        selected.append(manifest)
        selected.extend(required_paths)
        selected.extend(extra)
    return list(dict.fromkeys(selected))


def _models_with_final_fit(source: Path, prefix: str, models: list[str], task: str) -> list[str]:
    keys = _classification_model_keys(models) if task == "classification" else _regression_model_keys(models)
    fitted = []
    for model, key in zip(models, keys):
        manifest_name, _, _, fitted_name = _model_completion_files(prefix, task, model, key)
        path = _model_artifact(source, model, manifest_name, required=False)
        if path is not None:
            evidence = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(evidence, dict) or evidence.get("task") != task or evidence.get("model") != key:
                raise ValueError(f"{model}: incompatible SHAP model manifest '{path}'.")
            state = evidence.get("final_fit")
            if state is not None:
                if not isinstance(state, dict) or state.get("status") not in MODEL_FIT_STATES:
                    raise ValueError(f"{model}: invalid final fit state in '{path}'.")
                if state["status"] != "available":
                    declared = evidence.get("artifacts", [])
                    stems = {f"{prefix}_{key}"}
                    if model == "VAE_reg":
                        stems.add(f"{prefix}_vae_reg")
                    fitted_names = {fitted_name, *(f"{stem}_{suffix}.pkl" for stem in stems
                                                   for suffix in ("model", "best_model", "data", "scaler", "final_artifact"))}
                    if (not isinstance(state.get("reason"), str) or not state["reason"].strip()
                            or not isinstance(declared, list) or any(not isinstance(name, str) for name in declared)
                            or fitted_names.intersection(declared)
                            or any(_model_artifact(source, model, name, required=False) is not None
                                   for name in fitted_names)):
                        raise ValueError(f"{model}: inconsistent unavailable final fit in '{path}'.")
                    continue
        fitted.append(model)
    return fitted


def _record_unavailable_shap_model(outdir, prefix, model, key, exc, *, reason, task=None,
                                   task_seed=42, top_n=20):
    from core.publication_utils import NeuralArtifactDeviceUnavailable

    if isinstance(exc, NeuralArtifactDeviceUnavailable):
        from core.shap_plotting import write_shap_device_record
        from engines.report.publication_export import _device_shap_reuse_available
        if task == "classification":
            from engines.classification.Step4_Classification_SHAP import (
                VAE_SHAP_DEFAULT_BACKGROUND_SIZE as default_background, _configured_positive_int,
            )
        else:
            from engines.regression.Step3_Regression_SHAP import (
                REGRESSION_VAE_SHAP_DEFAULT_BACKGROUND_SIZE as default_background, _configured_positive_int,
            )

        write_shap_device_record(outdir, prefix, key, task, str(exc))
        reuse = _device_shap_reuse_available(
            outdir, prefix, task, model, key, task_seed=task_seed, top_n=top_n,
            native_background=_configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE", default_background),
        )
        write_shap_device_record(outdir, prefix, key, task, str(exc), current_task_reuse=reuse)
        detail = "reusing independently verified attribution (not recomputed)" if reuse else "no verified attribution reused"
        warnings.warn(f"{model}: SHAP {reason}; {detail}: {exc}", RuntimeWarning, stacklevel=2)
        return reuse
    # Never adopt a prior SHAP generation for a model that could not be reloaded or explained.
    if any(path for folder in (outdir, outdir / model) for path in folder.glob(f"{prefix}_{key}_*shap*")):
        raise RuntimeError(f"{model}: prior SHAP outputs conflict with {reason}.") from exc
    warnings.warn(f"{model}: SHAP {reason}: {exc}", RuntimeWarning, stacklevel=2)


def run_classification_shap(args) -> list[str]:
    from core.publication_utils import NeuralArtifactDeviceUnavailable
    from core.runtime_warnings import shap_model_diagnostics
    from engines.ppi.protein_network import publication_annotation_run
    from engines.classification.Step4_Classification_SHAP import MODEL_ALIASES, _resolve_model_name, process_model

    models = resolve_models("classification", args.models)
    source = require_directory(args.input, "Classification model artifacts")
    prefix = build_output_prefix(args.input, args.prefix)
    models = _models_with_final_fit(source, prefix, models, "classification")
    if not models:
        return []
    artifacts = _shap_artifacts(source, prefix, models, "classification", MODEL_ALIASES)
    with task_execution_profile(args, "classification_shap", models=models, task_type="classification", shap_enabled=True):
        set_global_seed(args.seed)
        outdir = task_output_dir(args.outdir, "classification_shap")
        for artifact in artifacts:
            stage_task_inputs(artifact, outdir, prefix)
        with task_run_context(args.outdir, "classification_shap"), publication_annotation_run(outdir, prefix):
            total = len(models)
            completed, reused = [], []
            for index, model in enumerate(models, start=1):
                print(f"SHAP model: {model} ({index}/{total})")
                try:
                    with shap_model_diagnostics(outdir, prefix, "classification", model):
                        process_model(
                            prefix, model, args.num_features, species=getattr(args, "species", 9606),
                            offline=getattr(args, "offline", False), plot_seed=args.seed, task_seed=args.seed,
                        )
                except NeuralArtifactDeviceUnavailable as exc:
                    if _record_unavailable_shap_model(outdir, prefix, model, _resolve_model_name(model), exc,
                                                      reason="fitted device unavailable", task="classification",
                                                      task_seed=args.seed, top_n=args.num_features):
                        reused.append(model)
                    continue
                completed.append(model)
            _organize_model_outputs(prefix, outdir, completed, [_resolve_model_name(m) for m in completed], "classification_shap")
    return [model for model in models if model in completed or model in reused]


def run_regression_shap(args) -> list[str]:
    from core.publication_utils import NeuralArtifactDeviceUnavailable
    from core.runtime_warnings import shap_model_diagnostics
    from engines.ppi.protein_network import publication_annotation_run
    from engines.regression.Step3_Regression_SHAP import MODEL_ALIASES, _resolve_model_name, calculate_shap_values

    models = resolve_models("regression", args.models)
    source = require_directory(args.input, "Regression model artifacts")
    prefix = build_output_prefix(args.input, args.prefix)
    models = _models_with_final_fit(source, prefix, models, "regression")
    if not models:
        return []
    artifacts = _shap_artifacts(source, prefix, models, "regression", MODEL_ALIASES)
    with task_execution_profile(args, "regression_shap", models=models, task_type="regression", shap_enabled=True):
        set_global_seed(args.seed)
        outdir = task_output_dir(args.outdir, "regression_shap")
        for artifact in artifacts:
            stage_task_inputs(artifact, outdir, prefix)
        with task_run_context(args.outdir, "regression_shap"), publication_annotation_run(outdir, prefix):
            total = len(models)
            completed, reused = [], []
            for index, model in enumerate(models, start=1):
                print(f"SHAP model: {model} ({index}/{total})")
                try:
                    with shap_model_diagnostics(outdir, prefix, "regression", model):
                        calculate_shap_values(
                            model, args.num_features, prefix, species=getattr(args, "species", 9606),
                            offline=getattr(args, "offline", False), plot_seed=args.seed, task_seed=args.seed,
                        )
                except NeuralArtifactDeviceUnavailable as exc:
                    if _record_unavailable_shap_model(outdir, prefix, model, _resolve_model_name(model), exc,
                                                      reason="fitted device unavailable", task="regression",
                                                      task_seed=args.seed, top_n=args.num_features):
                        reused.append(model)
                    continue
                except RegressionLossOutOfRange as exc:
                    _record_unavailable_shap_model(outdir, prefix, model, _resolve_model_name(model), exc,
                                                   reason="numerically unavailable")
                    continue
                completed.append(model)
            _organize_model_outputs(prefix, outdir, completed, [_resolve_model_name(m) for m in completed], "regression_shap")
    return [model for model in models if model in completed or model in reused]


def run_biomarker_reliability(args) -> None:
    from core.overall_benchmark import benchmark_evidence_filenames
    from core.publication_utils import stage_shap_evidence
    from engines.reliability.biomarker_reliability import (
        run_consensus, run_publication_biomarker_analysis, run_recommended,
        run_stability, write_publication_summary,
    )

    source = require_directory(args.input, "Biomarker evidence")
    dataset = str(require_file(args.dataset, "Publication input CSV")) if args.dataset else None
    prefix = build_output_prefix(args.input, args.prefix)
    stage = getattr(args, "stage", "all")
    organized = (source / args.task).is_dir()
    inputs = (source / args.task, source / "overall_benchmark", source / "biomarker_reliability") if organized else (source,)
    roots = tuple(directory for root in inputs if root.is_dir()
                  for directory in (root, *(child for child in root.iterdir() if child.is_dir())))
    has_sample_aware_evidence = any(
        "evaluation_coverage" in json.loads(path.read_text(encoding="utf-8"))
        for directory in roots for path in directory.glob(f"{prefix}_*_manifest.json")
    )
    input_patterns = {
        "all": (f"{prefix}_*_fold*_biomarkers.csv", f"{prefix}_*_outer_fold_metrics.csv", f"{prefix}_*_predictions.csv",
                f"{prefix}_*_final_validation_metrics.csv", f"{prefix}_*_shap_values.csv"),
        "stability": (f"{prefix}_*_fold*_biomarkers.csv", f"{prefix}_*_outer_fold_metrics.csv"),
        "consensus": (
            f"{prefix}_*_outer_fold_metrics.csv", f"{prefix}_*_predictions.csv", f"{prefix}_*_fold*_biomarkers.csv",
            f"{prefix}_*_shap_values.csv", f"{prefix}_*_final_validation_metrics.csv", f"{prefix}_biomarker_frequency.csv",
        ),
        "recommended": (
            f"{prefix}_consensus_biomarkers.csv", f"{prefix}_consensus_biomarker_summary.csv",
            f"{prefix}_consensus_model_candidates.csv", f"{prefix}_biomarker_frequency.csv",
            f"{prefix}_consensus_comparative_metrics.csv",
            f"{prefix}_consensus_group_biomarkers.csv", f"{prefix}_consensus_group_summary.csv",
            f"{prefix}_biomarker_stability_summary.csv", f"{prefix}_*_shap_values.csv",
            f"{prefix}_*_fold*_biomarkers.csv",
        ),
    }[stage]
    benchmark_selection = benchmark_evidence_filenames(prefix, args.task) if stage in {"all", "consensus"} else ()
    stage_evidence = ((f"{prefix}_*_outer_fold_metrics.csv",) if stage == "consensus" else input_patterns) + benchmark_selection
    if not has_sample_aware_evidence and not any(
            any(directory.glob(pattern)) for directory in roots for pattern in stage_evidence):
        raise SystemExit(f"ERROR: No applicable upstream biomarker evidence for {stage} in {source}.")
    with task_execution_profile(args, "biomarker_reliability", task_type=args.task):
        set_global_seed(args.seed)
        outdir = task_output_dir(args.outdir, "biomarker_reliability")
        for directory in inputs:
            stage_task_inputs(directory, outdir, prefix, patterns=(*(pattern for pattern in input_patterns
                                                                  if not pattern.endswith("_shap_values.csv")),
                                                                 *benchmark_selection, f"{prefix}_*_manifest.json"))
        if stage != "stability":
            stage_shap_evidence(source / f"{args.task}_shap" if organized else source, outdir, prefix, args.task)
        if organized:
            normalized = source / "workflow" / "input" / f"{prefix}_input.csv"
            if normalized.is_file():
                stage_task_inputs(normalized, outdir, prefix)
        with task_run_context(args.outdir, "biomarker_reliability") as workdir:
            if stage == "all":
                run_publication_biomarker_analysis(prefix, task=args.task, input_csv=dataset)
            elif stage == "stability":
                run_stability(prefix)
            elif stage == "consensus":
                run_consensus(prefix, task=args.task)
            else:
                run_recommended(prefix, task=args.task)
                write_publication_summary(prefix, task=args.task, input_csv=dataset)
            _alias_reliability_outputs(prefix, workdir)



def _resolve_recommended_ppi_input(source: Path, prefix: str) -> Path | None:
    # Explicit precedence avoids recursive basename collisions.
    candidates = [
        source / "biomarker_reliability" / f"{prefix}_recommended_biomarkers.csv",
        source / f"{prefix}_recommended_biomarkers.csv",
        source / "biomarker_reliability" / "recommended_biomarkers.csv",
        source / "recommended_biomarkers.csv",
    ]
    for canonical in candidates[:2]:
        if canonical.is_file():
            return canonical
    available = [path for path in candidates[2:] if path.is_file()]
    if len(available) > 1:
        raise SystemExit(f"ERROR: Ambiguous recommended-biomarker inputs: {', '.join(map(str, available))}")
    return available[0] if available else None


def run_ppi(args) -> None:
    from engines.ppi.protein_network import _prepare_recommended_ppi_importance, run_network

    source = Path(args.input).resolve()
    if not source.is_file() and not source.is_dir():
        raise SystemExit(f"ERROR: Recommended-biomarker input not found: {source}")
    if not args.protein_expression:
        raise SystemExit("ERROR: --protein_expression must identify the original measured expression CSV.")
    expression = require_file(args.protein_expression, "Original expression CSV")
    validate_tabular_input(
        expression, getattr(args, "label", "Label"),
        getattr(args, "covariates", None), getattr(args, "categorical_covariates", None),
    )
    prefix = build_output_prefix(args.input, args.prefix)
    if source.is_dir() and _resolve_recommended_ppi_input(source, prefix) is None:
        raise SystemExit("ERROR: Explicit recommended-biomarker input was not found for PPI.")
    with task_execution_profile(args, "ppi", task_type="ppi", ppi_enabled=True):
        set_global_seed(args.seed)
        if source.is_dir():
            recommended = _resolve_recommended_ppi_input(source, prefix)
            if recommended is None:
                raise SystemExit("Explicit recommended-biomarker input was not found for PPI.")
        else:
            recommended = source
        with task_run_context(args.outdir, "ppi") as workdir:
            ns = SimpleNamespace(
                score_thresholdHere=args.score_threshold,
                combined_score_thresholdHere=args.combined_score_threshold,
                SHAPthresh=args.top_n,
                patternChosen="recommended_biomarkers.csv",
                converProId="TRUE",
                proteinExpFile=str(expression),
                recommended_path=str(recommended),
                annotation_root=str(workdir.parent),
                label=getattr(args, "label", "Label"),
                identifiers=getattr(args, "identifiers", ["SampleID"]),
                CorMethod=args.correlation_method,
                CorThreshold=args.correlation_threshold,
                prefix=prefix,
                species=args.species,
                offline=args.offline,
                expanded_limit=args.expanded_limit,
                covariates=getattr(args, "covariates", None) or [],
                _ppi_aliases=True,
            )
            ns._prepare_ppi_stage = lambda stage: _prepare_recommended_ppi_importance(stage, ns, "PPI")
            run_network(ns)


def run_pdf_report(args) -> None:
    from core.recovery import verify_recovery_for_report
    from engines.report.Step5_PDF_summary_analysis import _archived_report_task, _original_analysis_metadata, build_report

    source = require_directory(args.input, "Localized report inputs")
    prefix = build_output_prefix(args.input, args.prefix)
    verify_recovery_for_report(source, prefix)
    report_sources = [source / task for task in ("preprocess", "classification", "regression", "overall_benchmark",
                                                 "classification_shap", "regression_shap", "biomarker_reliability",
                                                 "coexpression", "ppi")]
    if not any(
        item.is_file() and item.name.startswith(f"{prefix}_")
        for task_dir in report_sources if task_dir.is_dir()
        for root in (task_dir, *(child for child in task_dir.iterdir() if child.is_dir()))
        for item in root.iterdir()
    ) and _archived_report_task(source, prefix) is None:
        raise SystemExit(f"ERROR: Report input contains no task artifact for prefix '{prefix}'.")
    localized = Path(args.outdir).resolve() / "pdf_report" / "_localized_inputs"
    if source == localized or source in localized.parents:
        raise SystemExit("ERROR: Report input must not contain its output directory.")
    if localized.exists():
        raise SystemExit(f"ERROR: Report localized-input directory already exists: {localized}")
    with task_execution_profile(args, "pdf_report", task_type="report",
                                original_analysis=_original_analysis_metadata(source, prefix)):
        set_global_seed(args.seed)
        outdir = task_output_dir(args.outdir, "pdf_report")
        shutil.copytree(source, localized)
        previous = Path.cwd()
        os.chdir(localized)
        try:
            canonical_report = outdir / "Publication_Report.pdf"
            started = time.perf_counter()
            options = {"refresh_ppi_layout": True} if getattr(args, "refresh_ppi_layout", False) else {}
            build_report(
                prefix,
                str(canonical_report),
                offline=getattr(args, "offline", False),
                **options,
            )
            ensure_publication_report_alias(canonical_report)
            pd.DataFrame([{"RunPrefix": prefix, "Stage": "Standalone report recovery",
                           "ElapsedSeconds": time.perf_counter() - started}]).to_csv(
                outdir / "Report_Recovery_Timing.csv", index=False)
        finally:
            os.chdir(previous)


def _format_seconds(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _run_logged_model(
    runner,
    model: str,
    input_path: str,
    prefix: str,
    feature_selection: str,
    total: int,
    index: int,
    imputation: str = "median",
    covariates=None,
    categorical_covariates=None,
) -> str:
    start = time.perf_counter()
    print("\n" + "=" * 56)
    print("BiomarkerML Model Progress")
    print("=" * 56)
    print(f"Current model: {model} ({index}/{total})")
    print("=" * 56)
    with _suppress_nested_sklearn_parallel_delayed_warning():
        runner(model, input_path, prefix, feature_selection, imputation, covariates, categorical_covariates)
    elapsed = _format_seconds(time.perf_counter() - start)
    print(f"Model runner returned: {model} ({index}/{total}) in {elapsed}")
    return model


def _run_isolated_model(stage, runner, model, input_path, prefix, feature_selection, total, index,
                        imputation, covariates, categorical_covariates):
    from core.preprocessing_cache import cache_diagnostic_target

    previous = Path.cwd()
    stage = Path(stage).resolve()
    try:
        os.chdir(stage)
        try:
            with cache_diagnostic_target(stage.parents[1], prefix):
                _run_logged_model(runner, model, input_path, prefix, feature_selection, total, index,
                                  imputation, covariates, categorical_covariates)
        except (StructuralInfeasibility, RegressionLossOutOfRange) as exc:
            status = fit_unavailability(exc)
            return {"Model": model, "Status": status, "Reason": str(exc),
                    "OOFStatus": "UNAVAILABLE_OOF", "FinalFitStatus": status,
                    "FinalFitReason": str(exc), "EvaluatedSamples": 0, "EvaluatedFolds": 0}
        return {"Model": model, "Status": "available", "Reason": ""}
    finally:
        os.chdir(previous)


def _commit_model_artifacts(outdir: Path, staged: list[tuple[Path, Path]]) -> None:
    """Publish a validated set, restoring previous files if a replacement fails."""
    destinations = [destination for _, destination in staged]
    if len(destinations) != len(set(destinations)):
        raise RuntimeError("Duplicate model artifact destinations in commit.")
    for source, destination in staged:
        if not source.is_file() or source.is_symlink():
            raise RuntimeError(f"Invalid staged model artifact '{source}'.")
        if destination.is_symlink() or destination.parent.is_symlink():
            raise RuntimeError(f"Refusing to replace symlink '{destination}'.")
        if destination.exists() and not destination.is_file():
            raise RuntimeError(f"Model artifact destination is not a file: '{destination}'.")
    backup_dir = Path(tempfile.mkdtemp(prefix=".model-backup-", dir=outdir))
    changes = []
    created_dirs = []
    try:
        for index, (source, destination) in enumerate(staged):
            if not destination.parent.exists():
                destination.parent.mkdir()
                created_dirs.append(destination.parent)
            backup = backup_dir / str(index)
            had_previous = destination.exists()
            changes.append((destination, backup, had_previous))
            if had_previous:
                os.replace(destination, backup)
            os.replace(source, destination)
    except BaseException as error:
        failures = []
        for destination, backup, had_previous in reversed(changes):
            try:
                if backup.exists():
                    os.replace(backup, destination)
                elif not had_previous and destination.exists():
                    destination.unlink()
                elif had_previous and not destination.exists():
                    failures.append(f"{destination}: previous artifact and backup are both missing")
            except OSError as rollback_error:
                failures.append(f"{destination}: {rollback_error}")
        for directory in reversed(created_dirs):
            try:
                directory.rmdir()
            except OSError:
                pass
        if failures:
            raise RuntimeError(f"Model artifact rollback failed; retained backup at {backup_dir}: {failures}") from error
        shutil.rmtree(backup_dir)
        raise
    shutil.rmtree(backup_dir)


def _run_isolated_model_tasks(runner, args, outdir, input_path, prefix, models, task):
    from sklearn.utils.parallel import Parallel, delayed
    from core.data_contracts import file_sha256

    outdir, input_path = Path(outdir).resolve(), Path(input_path).resolve()
    key_function = _classification_model_keys if task == "classification" else _regression_model_keys
    keys = dict(zip(models, key_function(models)))
    with tempfile.TemporaryDirectory(prefix=".model-staging-", dir=outdir) as staging:
        stages = {model: Path(staging) / model for model in models}
        for stage in stages.values():
            stage.mkdir()
        with _suppress_nested_sklearn_parallel_delayed_warning():
            with _suppress_benign_loky_worker_warning():
                results = Parallel(n_jobs=args.jobs, verbose=0, backend=_WorkflowLokyBackend())(
                    delayed(_run_isolated_model)(
                        str(stages[model]), runner, model, str(input_path), prefix, args.feature_selection,
                        len(models), index, getattr(args, "imputation", "median"),
                        getattr(args, "covariates", None), getattr(args, "categorical_covariates", None),
                    )
                    for index, model in enumerate(models, start=1)
                )
        if [item.get("Model") for item in results] != models:
            raise RuntimeError(f"{task}: model worker results do not match the submitted models.")
        available = [item["Model"] for item in results if item.get("Status") == "available"]
        publishable = list(available)
        if any(item.get("Status") not in MODEL_FIT_STATES for item in results):
            raise RuntimeError(f"{task}: invalid model worker status.")
        for model in models:
            stage = stages[model]
            if model in available:
                availability = _validate_completed_model_outputs(stage, prefix, [model], task, input_path, {}, [model])[model]
                result = next(item for item in results if item["Model"] == model)
                result.update(availability)
                if availability["OOFStatus"] == "UNAVAILABLE_OOF" and availability["FinalFitStatus"] != "available":
                    available.remove(model)
                    result.update(Status=availability["FinalFitStatus"], Reason=availability["FinalFitReason"])
                if any(not path.is_file() or path.is_symlink() for path in stage.iterdir()):
                    raise RuntimeError(f"{model}: isolated model output contains an unsupported directory or symlink.")
            old_dir = outdir / model
            if old_dir.is_symlink():
                raise RuntimeError(f"{model}: model output directory is a symlink.")
            previous = set(old_dir.glob(f"{prefix}_*")) if old_dir.is_dir() else set()
            current_names = {path.name for path in stage.iterdir()} if model in publishable else set()
            stale = [path for path in previous if path.name not in current_names]
            root_stale = list(outdir.glob(f"{prefix}_{keys[model]}_*"))
            if stale or root_stale:
                raise RuntimeError(f"{model}: stale prior artifacts cannot be adopted: {stale + root_stale}")
        supported = set(resolve_models(task, None))
        for old_dir in outdir.iterdir():
            if old_dir.is_dir() and old_dir.name in supported - set(models) and any(old_dir.glob(f"{prefix}_*")):
                raise RuntimeError(f"{task}: stale unrequested model artifacts cannot be adopted: {old_dir}")
        status = pd.DataFrame(results)
        status["Task"] = task
        status["InputSHA256"] = file_sha256(input_path)
        status_path = Path(staging) / f"{prefix}_model_execution_status.csv"
        status.to_csv(status_path, index=False)
        staged = [(path, outdir / model / path.name)
                  for model in publishable for path in sorted(stages[model].iterdir())]
        staged.append((status_path, outdir / status_path.name))
        _commit_model_artifacts(outdir, staged)
        for model in available:
            print(f"Completed model: {model} (validated)")
        for result in results:
            if result["Status"] != "available":
                print(f"Model unavailable: {result['Model']}: {result['Reason']}")
        return available


def _model_completion_files(prefix: str, task: str, model: str, key: str) -> tuple[str, str, str, str]:
    manifest = f"{prefix}_vae_reg_manifest.json" if model == "VAE_reg" else f"{prefix}_{key}_manifest.json"
    folds = f"{prefix}_{key}_outer_fold_metrics.csv"
    if model == "VAE_reg":
        return manifest, f"{prefix}_vae_reg_predictions.csv", folds, f"{prefix}_vae_reg_model.pkl"
    if model == "MLPVAE_reg":
        return manifest, f"{prefix}_vaemlp_reg_predictions.csv", folds, f"{prefix}_{key}_final_artifact.pkl"
    predictions = f"{prefix}_{key}_predictions.csv"
    if model == "MLPVAE":
        fitted = f"{prefix}_{key}_final_artifact.pkl"
    elif task == "classification":
        fitted = f"{prefix}_{key}_model.pkl"
    else:
        fitted = f"{prefix}_{key}_best_model.pkl"
    return manifest, predictions, folds, fitted


def _snapshot_model_manifests(outdir: Path, prefix: str, models: list[str], task: str) -> dict[str, dict]:
    keys = _classification_model_keys(models) if task == "classification" else _regression_model_keys(models)
    before = {}
    for model, key in zip(models, keys):
        names = _model_completion_files(prefix, task, model, key)
        for name in names:
            if (outdir / name).is_symlink():
                raise RuntimeError(f"{model}: task-owned output '{outdir / name}' is a symlink; refusing to overwrite it.")
        manifest = outdir / names[0]
        before[model] = {
            "manifest_digest": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None,
            "files": {
                name: (path.stat().st_mtime_ns, path.stat().st_ctime_ns, path.stat().st_size)
                for name in names if (path := outdir / name).is_file()
            },
        }
    return before


def _validated_fold_ids(values: pd.Series, model: str, artifact: Path) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any() or not numeric.mod(1).eq(0).all():
        raise RuntimeError(f"{model}: invalid fold identifiers in '{artifact}'.")
    return numeric.astype(int)


def _validate_model_oof_values(predictions, fold_metrics, source, sample_ids, model, task, manifest, prediction_path):
    from core.classification_metrics import encode_class_labels, validate_class_probabilities, validate_oof_probabilities
    from core.data_contracts import file_sha256

    predicted_column = "Predicted Value" if model == "MLPVAE_reg" else "Predicted Label"
    labels = predictions[["Original Label", predicted_column]]
    if source["Label"].isna().any() or labels.isna().any().any():
        raise RuntimeError(f"{model}: OOF target or predicted Label values are missing.")
    expected = pd.Series(source["Label"].to_numpy(), index=sample_ids).reindex(predictions["SampleID"].astype(str))
    if task == "classification":
        classes = set(source["Label"].astype(str))
        if not np.array_equal(labels["Original Label"].astype(str).to_numpy(), expected.astype(str).to_numpy()):
            raise RuntimeError(f"{model}: OOF Original Label values do not match input targets by SampleID.")
        if not labels[predicted_column].astype(str).isin(classes).all():
            raise RuntimeError(f"{model}: OOF Predicted Label contains an unknown class.")
        columns = [column for column in predictions if column.startswith("Probability_")]
        if len(classes) < 2 or len(columns) != len(classes) or set(columns) != {f"Probability_{label}" for label in classes}:
            raise RuntimeError(f"{model}: OOF probability columns do not match the input classes.")
        probabilities = predictions[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        provenance = manifest.get("probability_provenance")
        try:
            if provenance is None:
                validate_class_probabilities(probabilities, len(classes), f"{model}: OOF probabilities")
            else:
                folds = _validated_fold_ids(predictions["Fold"], model, prediction_path).astype(str)
                if (
                    not isinstance(provenance, dict)
                    or provenance.get("prediction_file") != prediction_path.name
                    or provenance.get("sha256") != file_sha256(prediction_path)
                    or provenance.get("class_columns") != columns
                    or not isinstance(provenance.get("fold_dtypes"), dict)
                    or set(provenance["fold_dtypes"]) != set(folds)
                ):
                    raise ValueError("incompatible probability provenance")
                if provenance.get("encoding") == "float64_roundtrip":
                    _, encoder = encode_class_labels(source["Label"])
                    if columns != [f"Probability_{label}" for label in encoder.classes_]:
                        raise ValueError("probability class order does not match the encoded input class axis")
                validate_oof_probabilities(probabilities, len(classes), f"{model}: OOF probabilities",
                                           folds=folds, fold_dtypes=provenance["fold_dtypes"],
                                           encoding=provenance.get("encoding"))
        except ValueError as exc:
            raise RuntimeError(f"{model}: invalid OOF probabilities/provenance: {exc}") from exc
    else:
        numeric = labels.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        targets = pd.to_numeric(expected, errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(numeric).all() or not np.isfinite(targets).all():
            raise RuntimeError(f"{model}: OOF target and predicted values must be finite numeric values.")
        target_dtype = (manifest.get("evaluation_coverage") or {}).get("target_evidence_dtype")
        if target_dtype not in {None, "float64"}:
            raise RuntimeError(f"{model}: unsupported regression target evidence dtype.")
        if model == "VAE_reg" and target_dtype is None:
            # Older VAE writers stored the training representation in held-out artifacts.
            original, targets = numeric[:, 0].astype(np.float32), targets.astype(np.float32)
            aligned = np.isfinite(targets).all() and np.array_equal(original, targets)
        else:
            aligned = np.allclose(numeric[:, 0], targets, rtol=8 * np.finfo(float).eps, atol=0)
        if not aligned:
            raise RuntimeError(f"{model}: OOF Original Label values do not match input targets by SampleID.")

    metric_names = ["Accuracy", "weighted_F1", "AUC"] if task == "classification" else ["MSE", "RMSE", "MAE", "R2"]
    missing = {"Model", *metric_names} - set(fold_metrics)
    if missing:
        raise RuntimeError(f"{model}: fold metric schema is missing required columns: {', '.join(sorted(missing))}.")
    if not fold_metrics["Model"].astype(str).str.casefold().isin({model.casefold(), manifest["model"].casefold()}).all():
        raise RuntimeError(f"{model}: fold metric Model identity does not match the requested model.")
    counts = predictions.groupby("Fold").size()
    class_counts = predictions.groupby("Fold")["Original Label"].nunique()
    # NA is legitimate only when the actual held-out vectors establish it.
    unavailable = {}
    if task == "regression" and fold_metrics[metric_names].isna().any().any():
        from core.sample_feasibility import regression_oof_scores

        for fold, rows in predictions.groupby("Fold"):
            scores = regression_oof_scores(rows["Original Label"], rows[predicted_column], include_mse=True)
            unavailable[fold] = {key for key, value in scores.items() if np.isnan(value)}
    for name in metric_names:
        values = pd.to_numeric(fold_metrics[name], errors="coerce")
        allowed_missing = pd.Series(False, index=fold_metrics.index)
        if name == "R2":
            allowed_missing = fold_metrics["Fold"].map(counts).lt(2) | fold_metrics["Fold"].map(class_counts).lt(2)
        elif name == "AUC":
            allowed_missing = fold_metrics["Fold"].map(class_counts).lt(len(classes))
        if unavailable:
            allowed_missing |= fold_metrics["Fold"].map(lambda fold: name in unavailable[fold])
        valid = (np.isfinite(values) & ~allowed_missing) | (values.isna() & fold_metrics[name].isna() & allowed_missing)
        if not valid.all():
            raise RuntimeError(f"{model}: fold metric '{name}' contains invalid or non-finite values.")


def _validate_completed_model_outputs(
    outdir: Path,
    prefix: str,
    models: list[str],
    task: str,
    input_path: Path,
    before: dict[str, dict],
    completed: list[str],
) -> dict[str, dict]:
    from core.data_contracts import file_sha256, model_sample_ids, read_identity_csv, verify_fitted_artifacts
    from core.overall_benchmark import _model_identity

    if completed != models:
        raise RuntimeError(f"{task}: Parallel returned {completed!r}, expected completed models {models!r}.")
    keys = ("SampleID", "Label") if task == "classification" else ("SampleID",)
    source = read_identity_csv(input_path, keys, usecols=lambda name: name in {"SampleID", "Label"})
    if "Label" not in source:
        raise RuntimeError(f"{task}: input '{input_path}' has no Label column for OOF verification.")
    try:
        sample_ids = model_sample_ids(source)
    except ValueError as exc:
        raise RuntimeError(f"{task}: {exc} OOF completeness cannot be verified.") from exc
    input_hash = file_sha256(input_path)
    keys = _classification_model_keys(models) if task == "classification" else _regression_model_keys(models)
    availability = {}
    for model, key in zip(models, keys):
        manifest_name, predictions_name, folds_name, fitted_name = _model_completion_files(prefix, task, model, key)
        artifacts = {name: outdir / name for name in (manifest_name, predictions_name, folds_name, fitted_name)}
        def require_artifact(name):
            path = outdir / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"{model}: required model artifact '{path}' is missing, empty, or a symlink.")
            previous = before.get(model, {}).get("files", {}).get(name)
            current = (path.stat().st_mtime_ns, path.stat().st_ctime_ns, path.stat().st_size)
            if previous is not None and current == previous:
                raise RuntimeError(f"{model}: required model artifact '{path}' was not produced by the current run.")
        require_artifact(manifest_name)
        manifest_path = artifacts[manifest_name]
        if hashlib.sha256(manifest_path.read_bytes()).hexdigest() == before.get(model, {}).get("manifest_digest"):
            raise RuntimeError(f"{model}: manifest '{manifest_path}' was not produced by the current run.")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{model}: cannot read manifest '{manifest_path}': {exc}") from exc
        if (
            not isinstance(manifest, dict)
            or manifest.get("task") != task
            or manifest.get("model") != key
            or not isinstance(manifest.get("input"), dict)
            or manifest["input"].get("name") != input_path.name
            or manifest["input"].get("sha256") != input_hash
            or not isinstance(manifest.get("artifacts"), list)
        ):
            raise RuntimeError(f"{model}: manifest '{manifest_path}' has incompatible task/model/input/artifact identity.")
        final_fit = manifest.get("final_fit", {"status": "available", "reason": ""})
        if (not isinstance(final_fit, dict) or final_fit.get("status") not in MODEL_FIT_STATES
                or not isinstance(final_fit.get("reason"), str)
                or (final_fit["status"] != "available" and not final_fit["reason"].strip())):
            raise RuntimeError(f"{model}: invalid final fit availability in '{manifest_path}'.")
        coverage = manifest.get("evaluation_coverage")
        oof_status = coverage.get("status") if isinstance(coverage, dict) else "COMPLETE_OOF"
        oof_available = oof_status != "UNAVAILABLE_OOF"
        fitted_available = final_fit["status"] == "available"
        required = ({predictions_name, folds_name} if oof_available else set()) | ({fitted_name} if fitted_available else set())
        declared_names = manifest["artifacts"]
        for name in declared_names:
            if not isinstance(name, str) or not name or Path(name).name != name:
                raise RuntimeError(f"{model}: manifest declares invalid artifact name {name!r}.")
            path = outdir / name
            if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"{model}: required model artifact '{path}' is missing, empty, or a symlink.")
        declared = set(declared_names)
        if fitted_available and "fitted_artifact_sha256" in manifest and model not in {"MLPVAE", "MLPVAE_reg"}:
            paired_stem = f"{prefix}_vae_reg" if model == "VAE_reg" else f"{prefix}_{key}"
            paired = {f"{paired_stem}_data.pkl"}
            if model in {"VAE", "VAE_reg"}:
                paired.add(f"{paired_stem}_scaler.pkl")
            if missing := paired - declared:
                raise RuntimeError(f"{model}: manifest '{manifest_path}' omits required fitted evidence: {', '.join(sorted(missing))}.")
            required.update(paired)
        if not (required - {folds_name}).issubset(declared):
            raise RuntimeError(f"{model}: manifest '{manifest_path}' has incompatible task/model/input/artifact identity.")
        for name in required:
            require_artifact(name)
        if fitted_available:
            verify_fitted_artifacts(manifest_path, task, key,
                                    (outdir / name for name in declared_names if name.endswith(".pkl")),
                                    metadata=manifest)
        for name in {predictions_name, folds_name, fitted_name} - required:
            if name in declared or artifacts[name].exists() or artifacts[name].is_symlink():
                raise RuntimeError(f"{model}: unavailable artifact '{name}' was produced or declared.")
        if isinstance(coverage, dict):
            from core.data_contracts import verify_aggregate_oof_provenance

            verify_aggregate_oof_provenance(coverage, artifacts[predictions_name])
        availability[model] = {"OOFStatus": oof_status, "FinalFitStatus": final_fit["status"],
                               "FinalFitReason": final_fit["reason"], "EvaluatedSamples": 0, "EvaluatedFolds": 0}
        for diagnostic, suffix in (("TrainingSize", "training_size"), ("LearningCurve", "learning_curve")):
            for status_path in outdir.glob(f"{prefix}_*_{suffix}_status.csv"):
                stem = status_path.name[len(prefix) + 1:-len(f"_{suffix}_status.csv")]
                if _model_identity(stem) != _model_identity(model):
                    continue
                table = pd.read_csv(status_path)
                if len(table) != 1 or "Status" not in table or "Reason" not in table:
                    raise RuntimeError(f"{model}: invalid diagnostic status '{status_path}'.")
                status = table["Status"].iloc[0]
                curve = outdir / f"{prefix}_{stem}_{'training_size_curve' if suffix == 'training_size' else suffix}.csv"
                if status in {"available", "single_point"}:
                    if not curve.is_file() or pd.read_csv(curve).empty:
                        raise RuntimeError(f"{model}: available diagnostic has no evidence at '{curve}'.")
                elif (status not in {"unavailable", "structurally_unavailable"} or curve.exists()
                      or not isinstance(table["Reason"].iloc[0], str) or not table["Reason"].iloc[0].strip()):
                    raise RuntimeError(f"{model}: inconsistent diagnostic availability '{status_path}'.")
                availability[model][f"{diagnostic}Status"] = status
        if task == "classification":
            min_class_count = int(source["Label"].astype(str).value_counts().min()) if len(source) else 0
            expected_folds = min(5, min_class_count) if source["Label"].nunique() >= 2 and min_class_count >= 2 else 0
        else:
            expected_folds = min(5, len(source)) if len(source) >= 2 else 0
        expected = set(range(1, expected_folds + 1))
        if not oof_available:
            if "probability_provenance" in manifest:
                raise RuntimeError(f"{model}: unavailable OOF declares probability evidence.")
            _validate_evaluation_coverage(coverage, sample_ids, pd.DataFrame(columns=["SampleID"]),
                                          pd.Series(dtype=int), expected, model, outdir, prefix, task)
            continue
        try:
            keys = ("SampleID", "Original Label", "Predicted Label") if task == "classification" else ("SampleID",)
            predictions = read_identity_csv(artifacts[predictions_name], keys, float_precision="round_trip")
            fold_metrics = pd.read_csv(artifacts[folds_name])
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"{model}: cannot read required OOF artifact: {exc}") from exc
        predicted_column = "Predicted Value" if model == "MLPVAE_reg" else "Predicted Label"
        missing = {"SampleID", "Fold", "Original Label", predicted_column} - set(predictions)
        if missing or "Fold" not in fold_metrics:
            raise RuntimeError(f"{model}: OOF schema is missing required prediction or metric columns: {', '.join(sorted(missing | ({'Fold'} - set(fold_metrics))))}.")
        predicted_ids = predictions["SampleID"]
        if predicted_ids.isna().any() or not predicted_ids.is_unique:
            raise RuntimeError(f"{model}: OOF SampleID values in '{artifacts[predictions_name]}' are missing or duplicated.")
        prediction_folds = _validated_fold_ids(predictions["Fold"], model, artifacts[predictions_name])
        metric_folds = _validated_fold_ids(fold_metrics["Fold"], model, artifacts[folds_name])
        probability = manifest.get("probability_provenance")
        if task == "classification" and isinstance(probability, dict) and probability.get("encoding") == "float64_roundtrip":
            predictions.attrs["probability_encoding"] = "float64_roundtrip"
        coverage = manifest.get("evaluation_coverage")
        if coverage is None:
            if len(predicted_ids) != len(sample_ids) or set(predicted_ids.astype(str)) != set(sample_ids):
                raise RuntimeError(f"{model}: OOF SampleID values in '{artifacts[predictions_name]}' are missing or duplicated.")
        else:
            expected = _validate_evaluation_coverage(coverage, sample_ids, predictions, prediction_folds, expected, model,
                                                     outdir, prefix, task)
            from core.data_contracts import biomarker_fold_available

            availability[model]["BiomarkerFolds"] = sum(map(biomarker_fold_available, coverage["folds"]))
        if set(prediction_folds) != expected or set(metric_folds) != expected or not metric_folds.is_unique:
            raise RuntimeError(f"{model}: OOF fold coverage in '{artifacts[predictions_name]}' or '{artifacts[folds_name]}' is incomplete.")
        predictions["Fold"], fold_metrics["Fold"] = prediction_folds, metric_folds
        _validate_model_oof_values(predictions, fold_metrics, source, sample_ids, model, task, manifest, artifacts[predictions_name])
        availability[model].update(EvaluatedSamples=len(predictions), EvaluatedFolds=len(metric_folds))
    return availability


def _validate_evaluation_coverage(coverage, sample_ids, predictions, prediction_folds, requested_folds, model,
                                  outdir, prefix, task, *, staged=False):
    from core.data_contracts import biomarker_fold_available, file_sha256, outer_training_memberships, read_identity_csv
    from core.overall_benchmark import _model_identity, _validate_aggregate_fold_agreement
    from engines.reliability.biomarker_reliability import _standardize_fold_table
    if not isinstance(coverage, dict) or not isinstance(coverage.get("folds"), list):
        raise RuntimeError(f"{model}: invalid OOF evaluation coverage metadata.")
    plan = coverage["folds"]
    seen_folds, planned_samples, available, fold_tables = set(), set(), set(), []
    declared_fold_files = set()
    for record in plan:
        if not isinstance(record, dict) or type(record.get("fold")) is not int or record["fold"] < 1:
            raise RuntimeError(f"{model}: invalid OOF fold coverage identity.")
        fold = record["fold"]
        ids, state, reason = record.get("test_sample_ids"), record.get("status"), record.get("reason")
        if fold in seen_folds or not isinstance(ids, list) or not ids or any(not isinstance(value, str) or not value for value in ids):
            raise RuntimeError(f"{model}: invalid or duplicate OOF fold/sample coverage.")
        if len(set(ids)) != len(ids) or planned_samples.intersection(ids):
            raise RuntimeError(f"{model}: duplicate OOF sample identity in fold coverage.")
        if state not in MODEL_FIT_STATES or not isinstance(reason, str):
            raise RuntimeError(f"{model}: invalid OOF fold availability metadata.")
        if state != "available" and not reason.strip():
            raise RuntimeError(f"{model}: unavailable OOF fold lacks a reason ({state}).")
        try:
            has_biomarkers = biomarker_fold_available(record)
        except ValueError as exc:
            raise RuntimeError(f"{model}: invalid biomarker fold {fold} availability: {exc}") from exc
        if state == "available":
            available.add(fold)
            actual = set(predictions.loc[prediction_folds.eq(fold), "SampleID"].astype(str))
            if actual != set(ids):
                raise RuntimeError(f"{model}: OOF samples do not match planned fold {fold}.")
            artifacts = record.get("artifacts")
            required = ("predictions", "biomarkers") if has_biomarkers else ("predictions",)
            if not isinstance(artifacts, dict) or set(artifacts) != set(required):
                raise RuntimeError(f"{model}: missing OOF fold {fold} artifact provenance.")
            paths = {}
            for kind in required:
                evidence = artifacts[kind]
                if not isinstance(evidence, dict):
                    raise RuntimeError(f"{model}: invalid OOF fold {fold} {kind} provenance.")
                name, digest = evidence.get("name"), evidence.get("sha256")
                ending = f"_fold{fold}_{kind}.csv"
                if (not isinstance(name, str) or Path(name).name != name
                        or not name.startswith(prefix + "_") or not name.endswith(ending)
                        or _model_identity(name[len(prefix) + 1:-len(ending)]) != _model_identity(model)
                        or not isinstance(digest, str) or len(digest) != 64):
                    raise RuntimeError(f"{model}: invalid OOF fold {fold} {kind} identity.")
                path = Path(outdir) / name
                if (not path.is_file() or (path.is_symlink() and (not staged or path.resolve().name != name))
                        or file_sha256(path) != digest):
                    raise RuntimeError(f"{model}: missing or altered OOF fold {fold} {kind} artifact '{path}'.")
                paths[kind] = path
                declared_fold_files.add(name)
            try:
                keys = ("SampleID", "Original Label", "Predicted Label") if task == "classification" else ("SampleID",)
                table = read_identity_csv(paths["predictions"], keys, float_precision="round_trip")
                if "Fold" not in table or not _validated_fold_ids(table["Fold"], model, paths["predictions"]).eq(fold).all():
                    raise ValueError("fold prediction identity does not match its filename")
                if has_biomarkers:
                    _standardize_fold_table(str(paths["biomarkers"]), str(Path(outdir) / prefix), 2147483647, "EstimatorImportance")
                fold_tables.append(table)
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"{model}: invalid OOF fold {fold} artifact: {exc}") from exc
        else:
            if record.get("artifacts"):
                raise RuntimeError(f"{model}: unavailable OOF fold {fold} declares successful artifacts.")
            for kind in ("predictions", "biomarkers"):
                ending = f"_fold{fold}_{kind}.csv"
                for path in Path(outdir).glob(f"{prefix}_*{ending}"):
                    stem = path.name[len(prefix) + 1:-len(ending)]
                    if _model_identity(stem) == _model_identity(model):
                        raise RuntimeError(f"{model}: unavailable OOF fold {fold} has unexpected {kind} artifact '{path}'.")
        seen_folds.add(fold)
        planned_samples.update(ids)
    for path in Path(outdir).glob(f"{prefix}_*_fold*.csv"):
        match = re.fullmatch(r"(.+)_fold\d+_(?:predictions|biomarkers)\.csv", path.name[len(prefix) + 1:])
        if match and _model_identity(match.group(1)) == _model_identity(model) and path.name not in declared_fold_files:
            raise RuntimeError(f"{model}: unexpected undeclared fold artifact '{path}'.")
    if not plan and not requested_folds and coverage.get("status") == "UNAVAILABLE_OOF":
        if not isinstance(coverage.get("reason"), str) or not coverage["reason"].strip():
            raise RuntimeError(f"{model}: unavailable OOF plan lacks a structural reason.")
        return set()
    if seen_folds != requested_folds or planned_samples != set(sample_ids.astype(str)):
        raise RuntimeError(f"{model}: incomplete or invalid OOF fold/sample coverage plan.")
    try:
        outer_training_memberships(coverage, model)
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    expected_status = "UNAVAILABLE_OOF" if not available else "COMPLETE_OOF" if available == seen_folds else "PARTIAL_VALID_OOF"
    if coverage.get("status") != expected_status:
        raise RuntimeError(f"{model}: OOF coverage status does not match available folds.")
    if not available:
        if len(predictions) or len(prediction_folds):
            raise RuntimeError(f"{model}: unavailable OOF contains unexpected predictions.")
        return available
    try:
        _validate_aggregate_fold_agreement(predictions, pd.concat(fold_tables, ignore_index=True), f"{model} OOF")
    except ValueError as exc:
        raise RuntimeError(f"{model}: invalid aggregate/fold OOF evidence: {exc}") from exc
    return available


def _organize_model_outputs(prefix: str, outdir: Path, requested_models: list[str], model_keys: list[str], task: str) -> None:
    for requested, key in zip(requested_models, model_keys):
        model_dir = outdir / str(requested)
        model_dir.mkdir(parents=True, exist_ok=True)
        patterns = {f"{prefix}_{key}_*", f"{task}_{key}_*", f"{task}_{key.lower()}_*"}
        writer_key = {"VAE_reg": "vae_reg", "MLPVAE_reg": "vaemlp_reg"}.get(requested)
        if writer_key is not None:
            patterns.add(f"{prefix}_{writer_key}_*")
        if task.endswith("_shap"):
            from core.publication_utils import commit_figure_files
            from core.shap_plotting import owns_shap_artifact, shap_device_record_path

            base_task = task.removesuffix("_shap")
            patterns.update({f"{base_task}_{key}_*", f"{base_task}_{key.lower()}_*"})
            stem = f"{prefix}_{key}"
            if shap_device_record_path(outdir, prefix, key).is_file() and (outdir / f"{stem}_shap_values.csv").is_file():
                replacements = {model_dir / path.name: path for path in outdir.iterdir() if owns_shap_artifact(path, stem)}
                obsolete = tuple(path for path in model_dir.iterdir() if owns_shap_artifact(path, stem) and path not in replacements)
                commit_figure_files(replacements, remove=obsolete)
        for pattern in sorted(patterns):
            for path in sorted(outdir.glob(pattern)):
                if path.is_file():
                    target = model_dir / path.name
                    if target.exists():
                        target.unlink()
                    shutil.move(str(path), str(target))


def _alias_reliability_outputs(prefix: str, outdir: Path) -> None:
    for suffix in [
        "stability_matrix.csv",
        "biomarker_frequency.csv",
        "biomarker_stability_summary.csv",
        "consensus_biomarkers.csv",
        "consensus_biomarker_summary.csv",
        "recommended_biomarkers.csv",
        "publication_summary.xlsx",
        "publication_summary.csv",
        "stability_heatmap.png",
        "jaccard_matrix.png",
        "rank_correlation_matrix.png",
        "biomarker_frequency_plot.png",
        "consensus_biomarker_ranking.png",
        "consensus_frequency_plot.png",
        "recommended_biomarkers.png",
    ]:
        write_artifact_alias(outdir / f"{prefix}_{suffix}", outdir / suffix)


def _alias_ppi_outputs(prefix: str, outdir: Path) -> None:
    for suffix in [
        "ppi_network.png",
        "ppi_expanded_network.png",
        "ppi_network_nodes.csv",
        "ppi_network_edges.csv",
        "ppi_expanded_network_nodes.csv",
        "ppi_expanded_network_edges.csv",
        "hub_proteins.csv",
        "ppi_report.csv",
        "ppi_report.md",
    ]:
        write_artifact_alias(outdir / f"{prefix}_{suffix}", outdir / suffix)


def _classification_model_keys(models: list[str]) -> list[str]:
    aliases = {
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
    return [aliases.get(model, model) for model in models]


def _regression_model_keys(models: list[str]) -> list[str]:
    aliases = {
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
    return [aliases.get(model, model) for model in models]
