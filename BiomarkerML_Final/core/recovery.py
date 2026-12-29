"""Recover downstream classification evidence without repeating model fitting."""

import json
import shutil
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from core.data_contracts import file_sha256, read_fitted_sample_identity, read_identity_csv, resolve_feature_roles
from core.task_interfaces import GROUP_RECOMMENDATION_RECORD, resolve_models


CONTRACT = "classification-scientific-recovery-v1"
STAGES = ("SHAP", "BiomarkerStability", "Consensus", "RecommendedBiomarkers", "Coexpression", "PPI", "PDF")


@contextmanager
def _manifest_read(path):
    try:
        yield
    except (OSError, UnicodeError, json.JSONDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"Cannot read recovery manifest '{path}': {exc}") from exc


def _json(path):
    with _manifest_read(path):
        return json.loads(path.read_text(encoding="utf-8"))


def _snapshot(root, paths):
    evidence = {}
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing recovery evidence: {path}")
        evidence[path.relative_to(root).as_posix()] = file_sha256(path)
    if not evidence:
        raise ValueError("Recovery stage has no verified outputs.")
    return evidence


def _check_hashes(root, evidence):
    if not evidence:
        raise ValueError("Missing recovery evidence binding.")
    for name, digest in evidence.items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts
                or not path.resolve().is_relative_to(root.resolve()) or not path.is_file()
                or file_sha256(path) != digest):
            raise ValueError(f"Missing, changed or unlocalized recovery evidence: {name}")


class RecoveryLedger:
    def __init__(self, root, prefix, history, parameters, upstream, input_hashes):
        self.root, self.prefix = root, prefix
        self.parameters = dict(parameters)
        self.parameters.pop("CoexpressionManifest", None)
        self.parameters.update(RecoveryContract=CONTRACT, WorkflowInput=str(root / "workflow" / "input" / f"{prefix}_input.csv"))
        self.record = {"contract": CONTRACT, "prefix": prefix, "source_manifest": str(history),
                       "source_manifest_sha256": file_sha256(history), "input_hashes": input_hashes,
                       "upstream": upstream, "stages": {name: {"status": "PENDING"} for name in STAGES}}
        self.save()

    def save(self):
        work = self.root / "workflow"
        path = work / f"{self.prefix}_recovery.json"
        rows = [dict(RecordType="Parameter", Name=k, Value=v, Status="", Detail="") for k, v in self.parameters.items()]
        rows += [dict(RecordType="Stage", Name=k, Value="", Status=r["status"], Detail=r.get("detail", ""))
                 for k, r in self.record["stages"].items()]
        with NamedTemporaryFile(dir=work, mode="w", delete=False, encoding="utf-8") as handle:
            json.dump(self.record, handle, indent=2)
        Path(handle.name).replace(path)
        pd.DataFrame(rows).to_csv(work / f"{self.prefix}_workflow_manifest.csv", index=False)

    def run(self, stage, inputs, action):
        row = self.record["stages"][stage]
        if row["status"] != "PENDING":
            raise ValueError(f"Recovery is not an in-place resume: {stage}")
        row.update(status="RUNNING", inputs=inputs)
        self.save()
        try:
            _check_hashes(self.root, inputs)
            paths, detail = action()
            row["outputs"] = _snapshot(self.root, paths)
            _check_hashes(self.root, inputs)
        except (Exception, SystemExit, KeyboardInterrupt) as exc:
            row.update(status="FAIL", detail=str(exc) or type(exc).__name__)
            self.save()
            raise
        row.update(status="PASS", detail=detail)
        self.save()
        return row["outputs"]


def verify_recovery_for_report(root, prefix):
    if not prefix:
        return
    root = Path(root)
    manifest = root / "workflow" / f"{prefix}_workflow_manifest.csv"
    receipt = root / "workflow" / f"{prefix}_recovery.json"
    with _manifest_read(receipt):
        has_receipt = receipt.is_file()
    with _manifest_read(manifest):
        has_manifest = manifest.is_file()
        if not has_receipt and (not has_manifest or CONTRACT not in manifest.read_text(encoding="utf-8")):
            return
    if not has_receipt or not has_manifest:
        raise ValueError(f"Missing recovery provenance for {prefix}.")
    data = _json(receipt)
    stages = data["stages"]
    with _manifest_read(manifest):
        rows = read_identity_csv(manifest, ("Name", "Status"))
    if not {"RecordType", "Name", "Status"}.issubset(rows):
        raise ValueError(f"Invalid recovery status columns: {manifest}.")
    statuses = rows.loc[rows["RecordType"].eq("Stage")].set_index("Name")["Status"]
    if (data.get("contract") != CONTRACT or data.get("prefix") != prefix or set(stages) != set(STAGES)
            or not statuses.index.is_unique or statuses.to_dict() != {k: v["status"] for k, v in stages.items()}):
        raise ValueError(f"Conflicting recovery status for {prefix}.")
    _check_hashes(root, data["upstream"])
    for stage in STAGES[:-1]:
        row = stages[stage]
        if row["status"] != "PASS":
            raise ValueError(f"Recovery stage {stage} is not complete: {row['status']}.")
        _check_hashes(root, row["inputs"])
        _check_hashes(root, row["outputs"])
    pdf = stages["PDF"]
    if pdf["status"] not in {"RUNNING", "PASS"}:
        raise ValueError(f"Recovered report is not authorized by its PDF stage: {pdf['status']}.")
    if pdf["status"] == "PASS":
        _check_hashes(root, pdf["outputs"])


def _legacy_neural_check(frame, transformed, y, classes, names, roles):
    from core.publication_utils import DEFAULT_RANDOM_STATE
    from core.shap_plotting import _representative_row_positions

    def verify(path, scope, rows, budget):
        fitted = read_fitted_sample_identity(frame)
        if not fitted or scope["class_axis"] != classes or rows.set_index("Feature")["FeatureRole"].to_dict() != roles:
            raise ValueError("Historical neural feature, sample or class identities could not be verified.")
        rng = np.random.RandomState(DEFAULT_RANDOM_STATE)
        explain = _representative_row_positions(y, len(frame), 100, rng)
        bg = _representative_row_positions(y, len(frame), budget, rng)
        with np.load(path, allow_pickle=False) as z:
            checks = {"sample_positions": explain, "background_requested_positions": bg, "background_positions": bg,
                      "features": np.asarray(transformed)[explain], "background": np.asarray(transformed)[bg],
                      "feature_names": names}
            if fitted["ids"] is not None:
                checks["fitted_sample_ids"] = fitted["ids"]
            if (not {"base_values", "evaluated_output"}.issubset(z.files)
                    or any(key not in z.files or not np.array_equal(z[key], want, equal_nan=z[key].dtype.kind == "f")
                           for key, want in checks.items())):
                raise ValueError("Historical neural cohort or effective masker is incompatible.")
    return verify


def recover_classification_run(source, destination, report_destination, prefix):
    """Use new output roots and run the existing downstream task CLIs."""
    from unittest.mock import patch
    from core.shap_plotting import require_shap_task_reuse
    from core.overall_benchmark import read_benchmark_fallback
    from core.workflow import parse_args
    from core.workflow_tasks import _shap_artifacts, _validate_completed_model_outputs
    from engines.classification import Step4_Classification_SHAP as engine
    from engines.coexpression import COEXPRESSION_MATRIX_CONTRACT
    from engines.report.Step5_PDF_summary_analysis import _coexpression_report_item
    from engines.report.publication_export import (
        read_group_recommendations, resolve_group_recommendation_source, validate_final_directory,
    )

    src, root, report = (Path(p).resolve() for p in (source, destination, report_destination))
    if (not prefix or Path(prefix).name != prefix or prefix in {".", ".."} or root.exists() or report.exists()
            or root == report or root in report.parents or report in root.parents
            or any(src == p or src in p.parents for p in (root, report))):
        raise ValueError("Recovery requires a safe prefix and separate new destinations outside the source run.")
    manifest = src / "workflow" / f"{prefix}_workflow_manifest.csv"
    with _manifest_read(manifest):
        hist = pd.read_csv(manifest, dtype=str, keep_default_na=False)
    if not {"RecordType", "Name", "Value"}.issubset(hist):
        raise ValueError(f"Invalid recovery parameter columns: {manifest}.")
    params = hist.loc[hist["RecordType"].eq("Parameter")].set_index("Name")["Value"].to_dict()
    training = _json(manifest.with_suffix(".json"))
    with patch.object(sys, "argv", training["command"]):
        cfg = parse_args()
    models = resolve_models("classification", cfg.models)
    expected_config = {
        "Task": cfg.task, "Label": cfg.label, "Models": ";".join(models), "Seed": str(cfg.seed),
        "FeatureSelection": cfg.feature_selection, "Imputation": cfg.imputation,
        "Covariates": ";".join(cfg.covariates or []), "CategoricalCovariates": ";".join(cfg.categorical_covariates or []),
        "AnnotationSpecies": str(cfg.species), "PPICorrelationMethod": cfg.correlation_method,
    }
    if any(name in params and params[name] != value for name, value in expected_config.items()):
        raise ValueError("Original workflow manifest and recorded execution configuration disagree.")
    norm = src / "workflow" / "input" / f"{prefix}_input.csv"
    raw = Path(params.get("Input") or cfg.input).resolve(strict=True)
    old = _json(src / "coexpression" / f"{prefix}_selected_coexpression_manifest.json")
    norm_hash, raw_hash = file_sha256(norm), file_sha256(raw)
    parsed = resolve_feature_roles(read_identity_csv(norm, ("SampleID", "Label")), target="Label", identifier="SampleID",
                                   covariates=cfg.covariates, categorical_covariates=cfg.categorical_covariates)
    roles = json.loads(json.dumps(asdict(parsed)))
    if (cfg.task != "classification" or params.get("Prefix") != prefix or old.get("Prefix") != prefix
            or training["input"]["sha256"] != norm_hash or old["InputSHA256"] != raw_hash
            or training["preprocessing"]["feature_roles"] != roles):
        raise ValueError("Original input, configuration or role provenance mismatch.")
    _shap_artifacts(src / "classification", prefix, models, "classification", engine.MODEL_ALIASES)
    read_benchmark_fallback(src / "overall_benchmark", prefix, "classification", input_sha256=norm_hash)
    native = {}
    for public in models:
        fit = src / "classification" / public
        _validate_completed_model_outputs(fit, prefix, [public], "classification", norm, {}, [public])
        key = engine.MODEL_ALIASES[public]
        if _json(fit / f"{prefix}_{key}_manifest.json")["preprocessing"]["feature_roles"] != roles:
            raise ValueError(f"{public}: fitted roles disagree with workflow roles.")
        model, X, y, enc = engine._load_artifact(str(fit / prefix), key)
        values, names, terminal, _ = engine._prepare_features(model, X)
        classes = engine._class_names(enc, terminal, len(np.unique(y)))
        if not np.isin(y, terminal.classes_).all():
            raise ValueError(f"{public}: training labels disagree with the fitted class axis.")
        if public in {"VAE", "MLPVAE"}:
            native[public] = _legacy_neural_check(X, values, y, classes, names, X.attrs.get("biomarkerml_feature_roles", {}))
    files = [norm, manifest.with_suffix(".json")]
    for area in ("preprocess", "classification", "overall_benchmark"):
        files.extend(p for p in (src / area).rglob("*") if p.is_file())
    upstream = _snapshot(src, files)
    root.mkdir(parents=True, exist_ok=False)
    for name in upstream:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / name, target)
    historical_copy = root / "workflow" / "history" / manifest.name
    historical_copy.parent.mkdir()
    shutil.copy2(manifest, historical_copy)
    upstream.update(_snapshot(root, [historical_copy]))
    _check_hashes(root, upstream)
    ledger = RecoveryLedger(root, prefix, manifest, params, upstream, {"original": raw_hash, "normalized": norm_hash})
    entry = Path(__file__).resolve().parents[1] / "biomarkerml.py"

    def cli(task, inp, out, *args):
        subprocess.run([sys.executable, str(entry), task, "--input", str(inp), "--outdir", str(out),
                        "--prefix", prefix, *map(str, args)], check=True)

    def owned(folder):
        return [p for p in folder.rglob(f"{prefix}_*") if p.is_file()]

    def shap():
        reused = []
        bg = engine._configured_positive_int("BIOMARKERML_SHAP_BACKGROUND_SIZE", engine.VAE_SHAP_DEFAULT_BACKGROUND_SIZE)

        def verify(folder, public, legacy):
            key = engine.MODEL_ALIASES[public]
            require_shap_task_reuse(folder / f"{prefix}_{key}_shap_values.csv",
                                    root / "classification" / public / f"{prefix}_{key}_manifest.json",
                                    task="classification", model=key, prefix=prefix, task_seed=cfg.seed,
                                    top_n=cfg.num_features, native_background=bg, historical_neural=legacy)

        for public, legacy in native.items():
            prior = src / "classification_shap" / public
            try:
                verify(prior, public, legacy)
            except (OSError, ValueError, KeyError, BadZipFile, EOFError) as exc:
                print(f"{public}: recomputing SHAP only; snapshot not reusable: {exc}")
            else:
                shutil.copytree(prior, root / "classification_shap" / public)
                reused.append(public)
        compute = [m for m in models if m not in reused]
        if compute:
            cli("shap-classification", root / "classification", root, "--models", *compute, "--offline",
                "--seed", cfg.seed, "--species", cfg.species, "--num_features", cfg.num_features)
        directory = root / "classification_shap"
        for public in models:
            verify(directory / public, public, native[public] if public in reused else None)
        return owned(directory), f"Computed: {', '.join(compute)}; verified reuse: {', '.join(reused) or 'none'}."

    attributed = ledger.run("SHAP", upstream, shap)
    rel = root / "biomarker_reliability"
    recommended = rel / f"{prefix}_recommended_biomarkers.csv"

    def reliability(stage, required, output_families):
        cli("reliability", root, root, "--task", "classification", "--stage", stage,
            "--seed", cfg.seed, "--dataset", root / norm.relative_to(src))
        read_identity_csv(rel / f"{prefix}_{required}.csv", ("Protein",))
        if stage == "recommended":
            group, digest = resolve_group_recommendation_source(root, prefix, task="classification")
            if group is None or digest is None or not (rel / f"{prefix}_{GROUP_RECOMMENDATION_RECORD}").is_file():
                raise ValueError("Recovery did not publish scoped Recommendation evidence.")
            read_group_recommendations(group)
        return [p for p in owned(rel) if p.name.startswith(tuple(f"{prefix}_{name}" for name in output_families))], f"Computed {stage}."

    stability = ledger.run("BiomarkerStability", upstream, lambda: reliability(
        "stability", "biomarker_stability_summary", ("biomarker_", "stability_")))
    consensus = ledger.run("Consensus", {**upstream, **attributed, **stability}, lambda: reliability(
        "consensus", "consensus_biomarkers", ("consensus_", "model_attribution_")))
    recommendation = ledger.run("RecommendedBiomarkers", {**attributed, **stability, **consensus}, lambda: reliability(
        "recommended", "recommended_biomarkers", ("recommended_",)))
    cov = ("--covariates", *parsed.covariates, "--categorical-covariates", *parsed.categorical_covariates)

    def biological(task):
        if file_sha256(raw) != raw_hash:
            raise ValueError("Verified original expression changed during recovery.")
        directory = root / task
        if task == "coexpression":
            cli(task, raw, directory, "--recommended", recommended, "--label", cfg.label,
                "--correlation-threshold", cfg.correlation_threshold, *cov)
            record = _json(directory / f"{prefix}_selected_coexpression_manifest.json")
            if record["MatrixEvidenceContract"] != COEXPRESSION_MATRIX_CONTRACT or record["InputSHA256"] != raw_hash:
                raise ValueError("Unexpected Coexpression policy or expression input.")
            _coexpression_report_item(prefix, run_root=root, prefer_final=False)
            detail = record["ResultStatus"]
        else:
            cli("ppi", recommended, root, "--protein_expression", raw, "--label", cfg.label, "--species", cfg.species,
                "--top_n", cfg.top_n, "--score_threshold", cfg.score_threshold, "--combined_score_threshold",
                cfg.combined_score_threshold, "--correlation_method", cfg.correlation_method, "--correlation_threshold",
                cfg.correlation_threshold, "--seed", cfg.seed, *cov, *(["--offline"] if cfg.offline else []))
            status = pd.read_csv(directory / f"{prefix}_ppi_expansion_diagnostics.csv")
            if len(status) != 1 or status["ExpansionRetrievalStatus"].iloc[0] == "failed":
                raise ValueError("Missing or failed PPI retrieval evidence.")
            detail = f"Standard: {status['StandardRetrievalStatus'].iloc[0]}; expanded: {status['ExpansionRetrievalStatus'].iloc[0]}."
        if file_sha256(raw) != raw_hash:
            raise ValueError("Verified original expression changed during recovery.")
        return owned(directory), detail

    coexpression = ledger.run("Coexpression", recommendation, lambda: biological("coexpression"))
    ppi = ledger.run("PPI", recommendation, lambda: biological("ppi"))

    def pdf():
        cli("report", root, report, "--offline", "--seed", cfg.seed)
        folder = report / "pdf_report"
        document, final = folder / "Publication_Report.pdf", folder / "_localized_inputs" / "Final"
        with document.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                raise ValueError("Invalid recovered report.")
        validate_final_directory(final)
        shutil.copytree(final, root / "Final")
        delivered = root / document.name
        shutil.copy2(document, delivered)
        return [delivered, *(p for p in (root / "Final").rglob("*") if p.is_file())], "Verified standalone PDF and Final."

    ledger.run("PDF", {**upstream, **attributed, **stability, **consensus, **recommendation, **coexpression, **ppi}, pdf)
