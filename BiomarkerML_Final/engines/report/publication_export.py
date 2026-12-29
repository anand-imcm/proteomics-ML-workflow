from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import textwrap
import warnings
from zipfile import BadZipFile
from pathlib import Path

import numpy as np
import pandas as pd
from core.publication_display import publication_figures, record_figure_proteins

from core.publication_utils import (
    bind_metric_figure,
    class_shap_display_rows,
    classification_colors,
    configure_publication_plots,
    POOLED_OOF_SCOPE,
    format_effect_value,
    meaningful_display_mask,
    plot_metric_bars,
    plot_pooled_evaluation,
    pooled_regression_available,
    regression_fold_summary,
    publication_annotation_species,
    style_publication_axis,
)
from core.task_interfaces import (
    GROUP_RECOMMENDATION_CONTRACT, GROUP_RECOMMENDATION_RECORD, GROUP_RECOMMENDATION_SUFFIX, supported_models,
)
from engines.ppi.protein_network import annotation_rows_for_species, publication_annotation_run, publication_gene_symbol_map
from engines.reliability.biomarker_reliability import (
    read_biomarker_analysis,
    _validate_supplied_identity,
    recommendation_score_definition,
    recommendation_score_mathtext,
    stability_artifact_key,
)


MODEL_EXPORT_NAMES = {
    "RF": "RandomForest",
    "XGB": "XGBoost",
    "LGBM": "LightGBM",
    "LR": "LogisticRegression",
    "SVM": "SVM",
    "KNN": "KNN",
    "GNB": "GaussianNaiveBayes",
    "NN": "NeuralNetwork",
    "PLSDA": "PLSDA",
    "VAE": "VAE",
    "MLPVAE": "MLPInVAE",
}

MODEL_DIAGNOSTIC_SUFFIXES = (
    *(f"_{kind}_curve.{extension}" for kind in ("learning", "training_size")
      for extension in ("csv", "png", "pdf", "tiff")),
    "_learning_curve_status.csv",
    "_training_size_status.csv",
)
AGGREGATE_DIAGNOSTIC_SUFFIXES = ("_learning_curves.csv", "_training_size_curves.csv")
FIGURE_SUFFIXES = (".png", ".pdf", ".tiff")
FIGURE_HASH_FIELDS = {f"{suffix[1:].upper()}SHA256": suffix for suffix in FIGURE_SUFFIXES}
FIGURE_SOURCE_FIELDS = ("metric_table_sha256", "phase_source", "class_source", "shap_output", "shap_evidence", "roc_source")

FORBIDDEN_FINAL_PATTERNS = (
    r"optuna",
    r"(?:^|[/_])fold\d+",
    r"(?:^|/)cache(?:/|$)",
    r"(?:^|/)temp(?:/|$)",
    r"\.log$",
    r"training[_ -]?history",
    r"epoch",
    r"\.pkl$",
    r"\.npy$",
    r"intermediate",
)


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _source_file(
    directory: Path, prefix: str, suffixes: tuple[str, ...], *, exact_run: bool = False, model: str | None = None,
    figure_aliases: list[Path] | None = None, figure_candidates: list[Path] | None = None,
    table_candidates: list[Path] | None = None,
) -> Path | None:
    if not directory.exists():
        return None
    if model is not None:
        from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

        model_aliases = _model_aliases_for_report(model)
        owned_directory = (
            directory.parent.name in {"classification", "regression", "classification_shap", "regression_shap"}
            and _normalize_model_name(directory.name) in model_aliases
        )
    for suffix in suffixes:
        scoped_suffix = "_" + suffix.lstrip("_")
        canonical = directory / f"{prefix}{scoped_suffix}"
        if canonical.suffix == ".png":
            declarations = set(directory.glob(f"*{scoped_suffix.removesuffix('.png')}.figure-formats.json"))
            for declaration in sorted(declarations):
                name = declaration.name.removesuffix(".figure-formats.json") + ".png"
                if not name.startswith(prefix + "_"):
                    applicable = False
                elif model is not None and (not owned_directory or name != canonical.name or scoped_suffix in MODEL_DIAGNOSTIC_SUFFIXES):
                    applicable = _normalize_model_name(name[len(prefix) + 1:-len(scoped_suffix)]) in model_aliases
                else:
                    applicable = not exact_run or name == canonical.name
                if (applicable and not (directory / name).is_file()
                        and _shap_owner_matches(directory, name.removesuffix(scoped_suffix), prefix)):
                    if figure_candidates is not None:
                        figure_candidates.append(directory / name)
                        continue
                    raise ValueError(f"Missing or damaged declared scientific figure format png: {declaration}")
        if scoped_suffix in AGGREGATE_DIAGNOSTIC_SUFFIXES:
            if model is None and canonical.is_file():
                return canonical
            continue
        if scoped_suffix in MODEL_DIAGNOSTIC_SUFFIXES:
            if model is None:
                # The run-level name never stands in for a model diagnostic.
                if canonical.is_file():
                    if canonical.suffix == ".png":
                        _merge_figure_members(canonical, ())
                    return canonical
                continue
            candidates = [
                path for path in directory.glob(f"*{scoped_suffix}")
                if path.is_file() and path.name.startswith(prefix + "_")
                and _normalize_model_name(path.name[len(prefix) + 1:-len(scoped_suffix)]) in model_aliases
            ]
            candidates.sort()
            if len(candidates) > 1 and (canonical.suffix == ".csv" or
                                       len({_file_digest(path) for path in candidates}) != 1):
                raise ValueError(f"Ambiguous report artifact for {prefix}/{model}{suffix}: {candidates}")
            if candidates:
                if canonical.suffix == ".png":
                    _merge_figure_members(candidates[0], tuple(candidates[1:]))
                if figure_aliases is not None:
                    figure_aliases.extend(candidates[1:])
                return candidates[0]
            continue
        candidates = ([canonical] if canonical.is_file() else []) if exact_run else sorted(
            (path for path in directory.glob(f"*{scoped_suffix}") if path.is_file() and path.name.startswith(prefix + "_")),
            key=lambda path: path.name,
        )
        if model is not None:
            candidates = [
                path for path in candidates
                if (path == canonical and owned_directory)
                or _normalize_model_name(path.name[len(prefix) + 1:-len(scoped_suffix)]) in model_aliases
            ]
            if directory.name in {"classification_shap", "regression_shap"}:
                candidates = [p for p in candidates if _shap_owner_matches(
                    directory, p.name.removesuffix(scoped_suffix), prefix)]
        if canonical.suffix == ".png" and figure_candidates is not None:
            figure_candidates.extend(candidates)
            continue
        if canonical.suffix == ".csv" and table_candidates is not None:
            table_candidates.extend(candidates)
            continue
        if len(candidates) > 1 and (model is None or canonical.suffix != ".png"
                                   or len({_file_digest(path) for path in candidates}) != 1):
            raise ValueError(f"Ambiguous report artifact for {prefix}{suffix}: {', '.join(map(str, candidates))}")
        if candidates:
            if canonical.suffix == ".png":
                peers = tuple(candidates[1:])
                alias = directory / suffix.lstrip("_")
                # Prefix-free historical aliases cannot establish ownership by
                # uniqueness or PNG bytes alone. A copied declaration binds formats
                # to the same scoped generation, including any scientific binding.
                if (model is None or owned_directory) and _same_figure_declaration(candidates[0], alias):
                    peers += (alias,)
                _merge_figure_members(candidates[0], peers)
                if figure_aliases is not None:
                    figure_aliases.extend(peers)
            return candidates[0]
    return None


def _export(source: Path | None, destination: Path) -> bool:
    if source is None or not source.is_file():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return True


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meaningful_rows(table: pd.DataFrame, value_columns: tuple[str, ...]) -> pd.DataFrame:
    if table.empty:
        return table.copy()
    available = [column for column in value_columns if column in table.columns]
    if not available:
        return table.copy()
    keep = np.zeros(len(table), dtype=bool)
    for column in available:
        keep |= meaningful_display_mask(table[column])
    return table.loc[keep].copy()


def audit_diagnostic_separation(model_dir: Path, prefix: str, target: Path | None = None, *, directories=None) -> None:
    """Reject publication diagnostics that reuse one source or one rendered figure."""
    def source(suffix):
        return _performance_source(directories or (model_dir,), model_dir.name, prefix, (suffix,))

    learning_csv = source("_learning_curve.csv")
    training_csv = source("_training_size_curve.csv")
    learning_png = source("_learning_curve.png")
    training_png = source("_training_size_curve.png")
    for kind, table, image in (("learning_curve", learning_csv, learning_png),
                               ("training_size", training_csv, training_png)):
        declaration = source(f"_{kind}_status.csv")
        if declaration is None:
            continue  # Legacy diagnostics did not declare availability.
        status = _read_csv(declaration)
        if len(status) != 1 or "Status" not in status:
            raise ValueError(f"Invalid diagnostic availability: {declaration}")
        state = status["Status"].iat[0]
        if state in {"structurally_unavailable", "unavailable"}:
            if table is not None or image is not None:
                raise ValueError(f"Unavailable diagnostic conflicts with existing evidence: {declaration}")
        elif state not in {"available", "single_point"} or table is None or _read_csv(table).empty:
            raise ValueError(f"Invalid or missing declared diagnostic evidence: {declaration}")

    pairs = [
        ("CSV", learning_csv, training_csv),
        ("figure", learning_png, training_png),
    ]
    for artifact_type, learning, training in pairs:
        if learning is None or training is None:
            continue
        if learning.resolve() == training.resolve():
            raise RuntimeError(
                f"{model_dir.name}: Learning Curve and Training Size {artifact_type} share one source."
            )
        if _file_digest(learning) == _file_digest(training):
            raise RuntimeError(
                f"{model_dir.name}: Learning Curve and Training Size {artifact_type} are byte-identical."
            )

    learning_columns = {"ProgressionStep", "ProgressionValue", "TrainingLoss", "ValidationLoss"}
    if learning_csv is not None and not learning_columns.issubset(_read_csv(learning_csv).columns):
        raise RuntimeError(f"{model_dir.name}: Learning Curve is missing progression-specific data.")
    if training_csv is not None:
        training_columns = _read_csv(training_csv).columns
        training_schemas = (
            {"Training_Size", "Training_Score_Loss", "Validation_Score_Loss"},
            {"TrainingFraction", "TrainingSamples", "TrainingScore", "ValidationScore"},
        )
        if not any(schema.issubset(training_columns) for schema in training_schemas):
            raise RuntimeError(f"{model_dir.name}: Training Size is missing sample-size data.")

    if target is not None:
        learning_final = target / "Learning_Curve.png"
        training_final = target / "Training_Size_Diagnostic.png"
        if learning_final.exists() and training_final.exists():
            if _file_digest(learning_final) == _file_digest(training_final):
                raise RuntimeError(
                    f"{model_dir.name}: Final Learning Curve and Training Size figures are identical."
                )


def _figure_members(png: Path, *, complete: bool = False) -> dict[str, Path]:
    if png.suffix.lower() != ".png":
        raise ValueError(f"Scientific figure must resolve through its PNG identity: {png}")
    members = {}
    for suffix in FIGURE_SUFFIXES:
        path = png if suffix == ".png" else png.with_suffix(suffix)
        if suffix == ".tiff":
            short = path.with_suffix(".tif")
            if short.exists() or short.is_symlink():
                if not short.is_file():
                    raise RuntimeError(f"Invalid scientific figure artifact: {short}")
                if path.is_file() and _file_digest(path) != _file_digest(short):
                    raise ValueError(f"Ambiguous TIFF figure artifacts: {path}, {short}")
                if not path.exists() and not path.is_symlink():
                    path = short
        if path.is_file():
            if path.stat().st_size == 0:
                raise RuntimeError(f"Empty scientific figure artifact: {path}")
            members[suffix] = path
        elif path.exists() or path.is_symlink():
            raise RuntimeError(f"Invalid scientific figure artifact: {path}")
    missing = [suffix for suffix in FIGURE_SUFFIXES if suffix not in members]
    if ".png" in missing or (complete and missing):
        raise RuntimeError(f"Incomplete scientific figure {png}: missing {', '.join(missing)}")
    return members


def _figure_provenance(png: Path, members: dict[str, Path]) -> str | None:
    path = png.with_suffix(".figure-formats.json")
    if not path.exists() and not path.is_symlink():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    contract = record.get("contract") if isinstance(record, dict) else None
    hashes = record.get("sha256") if isinstance(record, dict) else None
    if (contract not in ("three-format-v1", "legacy-figure-formats-v1") or not isinstance(hashes, dict)
            or "png" not in hashes or not hashes.keys() <= {"png", "pdf", "tiff"}
            or (contract == "three-format-v1" and set(hashes) != {"png", "pdf", "tiff"})):
        raise ValueError(f"Invalid figure format provenance: {path}")
    for fmt, digest in hashes.items():
        member = members.get(f".{fmt}")
        if member is None or _file_digest(member) != digest:
            raise ValueError(f"Missing or damaged declared scientific figure format {fmt}: {path}")
    return contract


def _same_figure_declaration(first: Path, second: Path) -> bool:
    a, b = [path.with_suffix(".figure-formats.json") for path in (first, second)]
    return a.is_file() and b.is_file() and _file_digest(a) == _file_digest(b)


def _merge_figure_members(source: Path, aliases: tuple[Path, ...], *, complete: bool = False):
    merged = {}
    provenance = None
    bindings = {}
    for png in (source, *aliases):
        members = _figure_members(png)
        contract = _figure_provenance(png, members)
        if png == source:
            provenance = contract
        if png.name.endswith("_roc_curve.png"):
            from core.classification_metrics import verify_roc_figure_binding

            verify_roc_figure_binding(png)
        if contract:
            declaration = json.loads(png.with_suffix(".figure-formats.json").read_text(encoding="utf-8"))
            if "roc_source" in declaration and not png.name.endswith("_roc_curve.png"):
                raise ValueError(f"ROC source binding on a non-ROC figure: {png}")
            if "shap_evidence" in declaration:
                from core.shap_plotting import verify_beeswarm_binding

                verify_beeswarm_binding(png, declaration, check_classes=False)
            if "shap_table_source" in declaration:
                from core.shap_plotting import verify_shap_table_figure

                verify_shap_table_figure(png, declaration["shap_table_source"])
            for key in FIGURE_SOURCE_FIELDS:
                if key in declaration and bindings.setdefault(key, declaration[key]) != declaration[key]:
                    raise ValueError(f"Conflicting scientific figure binding {key}: {source}, {png}")
        for suffix, member in members.items():
            if png != source and suffix not in merged and not _same_figure_declaration(source, png):
                continue  # No cross-generation borrowing of an otherwise missing format.
            prior = merged.setdefault(suffix, member)
            if prior != member and _file_digest(prior) != _file_digest(member):
                raise ValueError(f"Ambiguous report artifact for figure format {suffix}: {prior}, {member}")
    if complete and set(merged) != set(FIGURE_SUFFIXES):
        raise RuntimeError(f"Incomplete scientific figure {source}: missing {', '.join(sorted(set(FIGURE_SUFFIXES) - merged.keys()))}")
    return merged, provenance


def _record_figure_provenance(destination: Path, members: dict[str, Path], contract: str) -> None:
    destination.with_suffix(".figure-formats.json").write_text(json.dumps({
        "contract": contract,
        "sha256": {suffix[1:]: _file_digest(member) for suffix, member in members.items()},
    }), encoding="utf-8")


def _export_figure(
    source: Path | None, destination: Path, *, complete: bool = False, aliases: tuple[Path, ...] = (),
    roc_title: str | None = None,
) -> None:
    if source is None:
        return
    declaration = source.with_suffix(".figure-formats.json")
    declaration_text = declaration.read_text(encoding="utf-8") if declaration.is_file() else None
    members, provenance = _merge_figure_members(source, aliases, complete=complete)
    if (declaration.read_text(encoding="utf-8") if declaration.is_file() else None) != declaration_text:
        raise ValueError(f"Scientific figure declaration changed during publication: {source}")
    scientific = json.loads(declaration_text) if declaration_text is not None else {}
    if roc_title and (binding := scientific.get("roc_source")):
        from core.classification_metrics import read_roc_payload, roc_plot_curves
        from core.publication_utils import plot_roc_curves

        coordinates = source.with_name(binding["name"])
        evidence = read_roc_payload(coordinates)
        if _file_digest(coordinates) != binding["sha256"]:
            raise ValueError(f"ROC coordinates changed during publication: {coordinates}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        plot_roc_curves(roc_plot_curves(evidence, binding["class_names"]), roc_title, destination)
        _figure_members(destination, complete=True)
        record_path = destination.with_suffix(".figure-formats.json")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record["roc_source"] = binding
        record_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return
    for suffix, member in members.items():
        target = destination.with_suffix(suffix)
        if not _export(member, target) or not target.is_file() or _file_digest(member) != _file_digest(target):
            raise RuntimeError(f"Scientific figure copy failed: {member} -> {target}")
    if complete or provenance:
        _record_figure_provenance(destination, members, "three-format-v1" if complete else provenance)
        target_record = destination.with_suffix(".figure-formats.json")
        record = json.loads(target_record.read_text(encoding="utf-8"))
        for key in FIGURE_SOURCE_FIELDS:
            if key in scientific:
                record[key] = scientific[key]
        target_record.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _write_figure_format_availability(final_root: Path) -> None:
    rows = []
    integrity = []
    for png in sorted(final_root.rglob("*.png")):
        members = _figure_members(png)
        provenance = _figure_provenance(png, members)
        missing = [suffix[1:].upper() for suffix in FIGURE_SUFFIXES if suffix not in members]
        if missing:
            rows.append({"Figure": png.relative_to(final_root).as_posix(),
                         "Status": "historical_incomplete" if provenance else "unverified_incomplete",
                         "AvailableFormats": ";".join(suffix[1:].upper() for suffix in members),
                         "MissingFormats": ";".join(missing)})
        record = {}
        if provenance:
            record = json.loads(png.with_suffix(".figure-formats.json").read_text(encoding="utf-8"))
        metric_digest = record.get("metric_table_sha256")
        if metric_digest is not None and (not png.with_suffix(".csv").is_file()
                                          or _file_digest(png.with_suffix(".csv")) != metric_digest):
            raise ValueError(f"Missing or altered metric CSV for '{png}'.")
        class_source = record.get("class_source")
        if class_source:
            _verify_class_figure_source(png, class_source)
        grouped_source = record.get("grouped_shap_source")
        if grouped_source or png.name == "Grouped_Average_SHAP.png":
            _verify_grouped_shap_snapshot(png, grouped_source)
        integrity.append({
            "Figure": png.relative_to(final_root).as_posix(),
            "Provenance": provenance or "unverified",
            "MetricCSVSHA256": metric_digest or "",
            "PhaseSource": json.dumps(record["phase_source"], sort_keys=True) if "phase_source" in record else "",
            "ClassSource": json.dumps(class_source, sort_keys=True) if class_source else "",
            "GroupedSHAPSource": json.dumps(grouped_source, sort_keys=True) if grouped_source else "",
            "SHAPOutput": json.dumps(record["shap_output"], sort_keys=True) if "shap_output" in record else "",
            "SHAPEvidence": json.dumps(record["shap_evidence"], sort_keys=True) if "shap_evidence" in record else "",
            "ROCSource": json.dumps(record["roc_source"], sort_keys=True) if "roc_source" in record else "",
            **{key: _file_digest(members[suffix]) if suffix in members else ""
               for key, suffix in FIGURE_HASH_FIELDS.items()},
        })
        if provenance:
            png.with_suffix(".figure-formats.json").unlink()
    if rows:
        pd.DataFrame(rows).to_csv(final_root / "Figure_Format_Availability.csv", index=False)
    pd.DataFrame(
        integrity, columns=["Figure", "Provenance", "MetricCSVSHA256", "PhaseSource", "ClassSource", "GroupedSHAPSource", "SHAPOutput", "SHAPEvidence",
                            "ROCSource", *FIGURE_HASH_FIELDS],
    ).to_csv(final_root / "Figure_Format_Integrity.csv", index=False)


def _read_final_figure_index(final_root: Path, *, expected_hash: str = "") -> pd.DataFrame | None:
    path = final_root / "Figure_Format_Integrity.csv"
    if expected_hash and (not path.is_file() or _file_digest(path) != expected_hash):
        raise ValueError(f"Missing or damaged Final figure integrity index: {path}")
    if not path.is_file():
        return None
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"Figure", *FIGURE_HASH_FIELDS}.issubset(table) or not table["Figure"].is_unique:
        raise ValueError(f"Invalid Final figure integrity index: {path}")
    for name in table["Figure"]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or relative.suffix != ".png" or name != relative.as_posix():
            raise ValueError(f"Invalid Final figure identity: {relative}")
    return table.set_index("Figure")


def _write_final_run_identity(final_root: Path, prefix: str, task: str | None, *, original_analysis=None) -> None:
    coexpression = final_root / "Coexpression" / "Analysis_Availability.csv"
    pd.DataFrame([{
        "RunPrefix": prefix, "Task": task or "",
        "FigureIndexSHA256": _file_digest(final_root / "Figure_Format_Integrity.csv"),
        "CoexpressionEvidenceSHA256": _file_digest(coexpression) if coexpression.is_file() else "",
        **({"OriginalSamples": original_analysis.samples, "OriginalMeasuredFeatures": original_analysis.features,
            "OriginalCovariates": original_analysis.covariates,
            "OriginalModels": ";".join(original_analysis.models)} if original_analysis is not None else {}),
    }]).to_csv(final_root / "Run_Identity.csv", index=False)


def _final_figure_errors(final_root: Path, relative: Path, record, *, prefix=None, task=None, phase_input=None) -> list[str]:
    errors = []
    if record.get("GroupedSHAPSource") or relative.name == "Grouped_Average_SHAP.png":
        try:
            _verify_grouped_shap_snapshot(final_root / relative, json.loads(record.get("GroupedSHAPSource") or "null"),
                                          prefix=prefix, task=task)
        except (ValueError, OSError) as exc:
            errors.append(str(exc))
    for field, suffix in FIGURE_HASH_FIELDS.items():
        name = relative.with_suffix(suffix)
        member = final_root / name
        digest = record[field]
        if not digest and suffix != ".png" and record.get("Provenance") in {"unverified", "legacy-figure-formats-v1"}:
            if member.exists() or member.is_symlink():
                errors.append(f"undeclared figure format: {name}")
        elif not digest or not member.is_file() or _file_digest(member) != digest:
            errors.append(f"missing or damaged declared figure format: {name}")
    digest = record.get("MetricCSVSHA256")
    if digest:
        name = relative.with_suffix(".csv")
        member = final_root / name
        if not member.is_file() or _file_digest(member) != digest:
            errors.append(f"missing or damaged bound metric CSV: {name}")
    if record.get("ClassSource"):
        try:
            _verify_class_figure_source(final_root / relative, json.loads(record["ClassSource"]), prefix=prefix, task=task)
        except ValueError as exc:
            errors.append(str(exc))
    if record.get("PhaseSource"):
        try:
            _verify_phase_figure_source(relative, json.loads(record["PhaseSource"]),
                                        prefix=prefix, task=task, phase_input=phase_input)
        except ValueError as exc:
            errors.append(str(exc))
    if record.get("ROCSource"):
        from core.classification_metrics import validate_roc_identity
        from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

        try:
            source = json.loads(record["ROCSource"])
            name = source.get("name") if isinstance(source, dict) else None
            validate_roc_identity(source, name, prefix=prefix)
            from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES

            exported_models = {_model_export_name(Path(name), "classification")
                               for key in supported_models("classification")
                               if _normalize_model_name(source["model"]) in _model_aliases_for_report(key)
                               for name in REPORT_MODEL_ALIASES[key] | {key}}
            if (relative.name != "ROC.png" or task not in (None, "classification")
                    or relative.parent.name not in exported_models
                    or not isinstance(source.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", source["sha256"])):
                raise ValueError(f"Invalid Final ROC source binding: {relative}")
        except ValueError as exc:
            errors.append(str(exc))
    if record.get("SHAPEvidence"):
        try:
            _verify_shap_snapshot(relative, record, prefix, task)
        except ValueError as exc:
            errors.append(str(exc))
    elif record.get("SHAPOutput"):
        output = json.loads(record["SHAPOutput"])
        if isinstance(output, dict) and output.get("evidence_scope") == "complete_explanation_cohort":
            errors.append(f"Missing Final scientific SHAP cohort binding: {relative}")
    return errors


def _verify_grouped_shap_snapshot(png, binding, *, prefix=None, task=None):
    from core.data_contracts import read_identity_csv
    from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES

    fields = ("top_sha256", "table_sha256", "cohort_sha256", "fit_sha256", "summary_sha256")
    if not isinstance(binding, dict):
        raise ValueError(f"Missing grouped SHAP binding: {png}")
    model = _report_model_key(binding.get("model", ""), "classification")
    folders = {_model_export_name(Path(name), "classification") for name in REPORT_MODEL_ALIASES.get(model, ())}
    axes = binding.get("class_axis")
    space = binding.get("output")
    summary = png.with_suffix(".csv")
    if (task not in (None, "classification") or png.name != "Grouped_Average_SHAP.png" or model is None
            or png.parent.name not in folders
            or not isinstance(binding.get("prefix"), str) or not binding["prefix"]
            or (prefix is not None and binding["prefix"] != prefix)
            or not isinstance(space, str) or space not in _SIGNED_SHAP_UNITS or not space.startswith("classification_")
            or not isinstance(axes, list) or len(axes) < 2 or not all(isinstance(label, str) and label for label in axes)
            or len(set(axes)) != len(axes) or any(not re.fullmatch(r"[0-9a-f]{64}", str(binding.get(key))) for key in fields)
            or not summary.is_file() or _file_digest(summary) != binding["summary_sha256"]):
        raise ValueError(f"Invalid or altered grouped SHAP snapshot: {png}")
    table = read_identity_csv(summary, ("Protein", "ClassName"))
    if (not {"GlobalRank", "Protein", "ClassName", "MeanSHAP", "AttributionScale"}.issubset(table)
            or table.empty or table[["Protein", "ClassName", "GlobalRank"]].isna().any().any()
            or table.duplicated(["Protein", "ClassName"]).any()
            or not table["AttributionScale"].eq(binding["output"]).all()
            or np.isinf(pd.to_numeric(table["MeanSHAP"], errors="raise")).any()):
        raise ValueError(f"Invalid grouped SHAP axes or statistics: {summary}")
    proteins = table["Protein"].drop_duplicates().tolist()
    expected = [(rank, protein, label) for rank, protein in enumerate(proteins, 1) for label in axes]
    if len(proteins) > 30 or list(table[["GlobalRank", "Protein", "ClassName"]].itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Invalid grouped SHAP protein order or class axis: {summary}")
    derived = binding.get("derived_decision_classes")
    if derived is not None:
        if ("AttributionBasis" not in table or derived not in ([], axes[:1])
                or (derived and (len(axes) != 2 or space not in
                                 {"classification_raw_margin", "classification_decision_logit"}))):
            raise ValueError(f"Invalid grouped SHAP directional provenance: {summary}")
        basis = np.where(table["MeanSHAP"].isna(), "unavailable", np.where(
            table["ClassName"].isin(derived), "derived_complementary_decision_attribution", "computed"))
        if not np.array_equal(table["AttributionBasis"], basis):
            raise ValueError(f"Grouped SHAP directional provenance disagrees with the class rows: {summary}")
        if derived:
            first, second = (table.loc[table["ClassName"].eq(label), "MeanSHAP"].to_numpy(dtype=float) for label in axes)
            if not np.array_equal(first, -second, equal_nan=True):
                raise ValueError(f"Complementary grouped SHAP decision contributions disagree: {summary}")


def _verify_shap_snapshot(relative, record, prefix, task):
    from core.shap_plotting import validate_beeswarm_output
    from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES, _normalize_model_name

    output = json.loads(record.get("SHAPOutput") or "null")
    binding = json.loads(record["SHAPEvidence"])
    if output is None:
        # Historical displays can bind a table without claiming a full cohort
        # or an explained output. Verify exactly the identities they recorded.
        if (not isinstance(binding, dict) or {"cohort", "fitted_manifest"} & binding.keys()
                or not prefix or task not in ("classification", "regression")
                or relative.name != "Official_SHAP_Beeswarm.png"):
            raise ValueError(f"Invalid historical SHAP snapshot: {relative}")
        display = binding.get("display_name")
        suffix = "_shap_beeswarm_evidence.npz"
        if not isinstance(display, str) or not display.startswith(prefix + "_") or not display.endswith(suffix):
            raise ValueError(f"Invalid historical SHAP display identity: {relative}")
        stem = display.removesuffix(suffix)
        key = stem[len(prefix) + 1:]
        from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report

        roots = {_model_export_name(Path(alias), task) for model in supported_models(task)
                 if _normalize_model_name(key) in _model_aliases_for_report(model)
                 for alias in REPORT_MODEL_ALIASES[model] | {model}}
        if (relative.parent.name not in roots or Path(display).name != display
                or not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("display_sha256", "")))
                or (binding.get("table_name") is not None or binding.get("table_sha256") is not None)
                and (binding.get("table_name") != stem + "_shap_values.csv"
                     or not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("table_sha256", ""))))):
            raise ValueError(f"Invalid historical SHAP source binding: {relative}")
        return
    validate_beeswarm_output(output)
    model_key = _normalize_model_name(output["model"])
    owners = {name for key in supported_models(output["task"])
              if model_key in {_normalize_model_name(value) for value in REPORT_MODEL_ALIASES[key] | {key}}
              for name in REPORT_MODEL_ALIASES[key] | {key}}
    roots = {_model_export_name(Path(name), output["task"]) for name in owners}
    stem = f"{output['prefix']}_{output['model']}"
    complete = output.get("evidence_scope") == "complete_explanation_cohort"
    has_table_binding = isinstance(binding, dict) and ("table_name" in binding or "table_sha256" in binding)
    if (relative.name != "Official_SHAP_Beeswarm.png" or relative.parent.name not in roots
            or (prefix is not None and output["prefix"] != prefix) or (task is not None and output["task"] != task)
            or not isinstance(binding, dict) or binding.get("display_name") != f"{stem}_shap_beeswarm_evidence.npz"
            or not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("display_sha256", "")))
            or ((complete or has_table_binding)
                and (binding.get("table_name") != f"{stem}_shap_values.csv"
                     or not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("table_sha256", "")))))):
        raise ValueError(f"Invalid Final SHAP source binding: {relative}")
    manifest = binding.get("fitted_manifest")
    if not has_table_binding and manifest is None:
        raise ValueError(f"Missing archived SHAP fitted or tabular source: {relative}")
    if manifest is not None:
        key = "vae_reg" if output["model"] == "VAE_MLP_reg" else output["model"]
        if (not isinstance(manifest, dict)
                or manifest.get("name") != f"{output['prefix']}_{key}_manifest.json"
                or not isinstance(manifest.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", manifest["sha256"])):
            raise ValueError(f"Invalid archived SHAP fitted manifest: {relative}")
    cohort = binding.get("cohort")
    if complete:
        if (not isinstance(cohort, dict) or cohort.get("name") != f"{stem}_shap_cohort_evidence.npz"
                or cohort.get("contract") != "mean-abs-over-explained-rows-and-outputs-v1"
                or not re.fullmatch(r"[0-9a-f]{64}", str(cohort.get("sha256", "")))
                or (output["task"] == "classification" and not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("per_class_sha256", ""))))):
            raise ValueError(f"Invalid archived SHAP cohort identity: {relative}")
        explainer = cohort.get("explainer")
        if isinstance(explainer, dict) and explainer.get("background_source") == "development_rows":
            rows, limit = explainer.get("background_rows"), explainer.get("background_max_samples")
            if (explainer.get("kind") not in {"linear", "permutation"}
                    or type(rows) is not int or type(limit) is not int or not 1 <= rows <= limit):
                raise ValueError(f"Invalid archived SHAP masker provenance: {relative}")
        if "sample_axis" in cohort:
            axis = cohort["sample_axis"]
            if (not isinstance(axis, dict) or axis.get("status") not in {
                    "unrecoverable_historical", "source_has_no_sample_id", "recorded_source_sample_ids"}
                    or type(axis.get("development_rows")) is not int or axis["development_rows"] < 1
                    or (axis["status"] != "unrecoverable_historical" and (
                        not re.fullmatch(r"[0-9a-f]{64}", str(axis.get("input_sha256", "")))
                        or not isinstance(manifest, dict) or manifest.get("input_sha256") != axis["input_sha256"]
                    )) or (axis["status"] == "unrecoverable_historical" and "input_sha256" in axis)):
                raise ValueError(f"Invalid archived SHAP sample-axis provenance: {relative}")
    elif cohort:
        raise ValueError(f"Undeclared archived SHAP cohort scope: {relative}")


def _verify_phase_figure_source(relative, source, *, prefix, task, phase_input=None):
    from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES, _model_aliases_for_report, _normalize_model_name

    required = {"task", "figure", "history", "figure_sha256", "history_sha256"}
    if not isinstance(source, dict) or not required.issubset(source):
        raise ValueError(f"Invalid phase source declaration: {relative}")
    figure, history = source["figure"], source["history"]
    if (not isinstance(figure, str) or Path(figure).name != figure or not figure.endswith("_learning_curve.png")
            or history != figure.removesuffix("_learning_curve.png") + "_training_history.csv"
            or source["task"] not in ("classification", "regression")
            or (task is not None and task != source["task"]) or relative.name != "Learning_Curve.png"
            or any(value is not None and (not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value))
                   for value in (source["figure_sha256"], source["history_sha256"]))):
        raise ValueError(f"Invalid phase source identity: {relative}")
    if prefix is not None:
        if not figure.startswith(prefix + "_"):
            raise ValueError(f"Wrong phase source run prefix: {figure}")
        key = _normalize_model_name(figure[len(prefix) + 1:].removesuffix("_learning_curve.png"))
        models = ("VAE",) if source["task"] == "classification" else ("VAE_reg", "MLPVAE_reg")
        if not any(key in _model_aliases_for_report(model)
                   and relative.parent.name in {_model_export_name(Path(alias), source["task"])
                                                for alias in REPORT_MODEL_ALIASES[model] | {model}}
                   for model in models):
            raise ValueError(f"Wrong phase source model identity: {relative}, {figure}")
    if phase_input is not None:
        if phase_input.name != figure:
            raise ValueError(f"Wrong current phase source figure: {phase_input}")
        for path, field in ((phase_input, "figure_sha256"), (phase_input.with_name(history), "history_sha256")):
            digest = _file_digest(path) if path.is_file() else None
            if digest != source[field]:
                raise ValueError(f"Stale or damaged phase source: {path}")


def _verify_class_figure_source(figure: Path, source: dict, *, prefix=None, task=None) -> None:
    from core.data_contracts import read_per_class_shap_evidence

    table = source.get("table") if isinstance(source, dict) else None
    key = source.get("key") if isinstance(source, dict) else None
    if (not isinstance(table, str) or Path(table).name != table or not table.endswith("_per_class_shap.csv")
            or not isinstance(key, str) or key in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", key)
            or figure.name != f"{table.removesuffix('.csv')}_{key}.png"
            or not isinstance(source.get("label"), str)
            or ("source_sha256" in source and not re.fullmatch(r"[0-9a-f]{64}", str(source["source_sha256"])))):
        raise ValueError(f"Invalid scientific class binding for {figure}")
    if task not in (None, "classification") or (prefix is not None and not table.startswith(prefix + "_")):
        raise ValueError(f"Wrong run or task for per-class SHAP evidence: {figure}")
    if prefix is not None and figure.parent.name == "Per_Class_SHAP":
        from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES, _model_aliases_for_report, _normalize_model_name

        key_model = table.removeprefix(prefix + "_").removesuffix("_per_class_shap.csv")
        recognized = {
            _model_export_name(Path(alias), "classification")
            for registered in supported_models("classification")
            if _normalize_model_name(key_model) in _model_aliases_for_report(registered)
            for alias in REPORT_MODEL_ALIASES[registered] | {registered}
        }
        if figure.parent.parent.name not in recognized:
            raise ValueError(f"Wrong model for per-class SHAP evidence: {figure}")
    path = figure.with_name(source["table"])
    if not path.is_file() or _file_digest(path) != source.get("sha256"):
        raise ValueError(f"Missing or damaged bound per-class SHAP table: {path}")
    table = read_per_class_shap_evidence(path)
    if ("ClassFigureKey" not in table
            or set(table.loc[table["ClassFigureKey"].eq(key), "ClassName"]) != {source["label"]}):
        raise ValueError(f"Inconsistent class identity for {figure}")


def _model_export_name(model_dir: Path, task: str) -> str:
    base = MODEL_EXPORT_NAMES.get(model_dir.name, model_dir.name.replace("_", ""))
    return f"{base}Regression" if task == "regression" and not base.lower().endswith("regression") else base


def _model_sources(run_root: Path, task: str, prefix: str) -> list[Path]:
    """Include model-scoped explanations even without a performance directory."""
    directory = run_root / task
    suffixes = (".png", ".figure-formats.json", "_learning_curve_status.csv", "_training_size_status.csv",
                "_predictions.csv", "_final_validation_metrics.csv", "_outer_fold_metrics.csv", "_publication_metrics.csv")
    sources = {path for path in directory.glob("*/") if not path.name.startswith(".")
               and any(p.name.startswith(prefix + "_") and p.name.endswith(suffixes) for p in path.iterdir())}
    identifiers = {_report_model_key(path.name, task) for path in sources}
    sources.update(directory / name for name in _shap_model_names(run_root, prefix, task)
                   if name not in identifiers)
    return sorted(sources, key=lambda path: path.name)


def _report_model_key(name, task):
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

    key = _normalize_model_name(name)
    return next((model for model in supported_models(task) if key in _model_aliases_for_report(model)), None)


def _archived_model_folder(index, model, task, *, include_tables=False):
    from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES

    key = _report_model_key(model, task)
    if key is None:
        return None
    names = {_model_export_name(Path(alias), task) for alias in REPORT_MODEL_ALIASES[key] | {key, model}}
    folders = {Path(path).parts[0] for path in index.index if len(Path(path).parts) > 1} & names
    if include_tables:
        folders |= {name for name in names
                    if any((Path("Final") / name / file).is_file()
                           for file in ("Evaluation_Metrics.csv", "Mean_Fold_Metrics.csv",
                                        "Learning_Curve_Availability.csv", "Training_Size_Availability.csv"))}
    if len(folders) > 1:
        raise ValueError(f"Ambiguous archived model identity for {model}: {sorted(folders)}")
    return Path(next(iter(folders))) if folders else None


def _group_model_sources(paths, task, prefix):
    groups = {}
    for directory in paths:
        key = _report_model_key(directory.name, task) or directory.name
        groups.setdefault(key, []).append(directory)
    for key, members in groups.items():
        if len(members) > 1:
            manifests = [p for folder in members for p in folder.glob(f"{prefix}_*_manifest.json")
                         if _report_model_key(p.name[len(prefix) + 1:-len("_manifest.json")], task) == key]
            if len({_file_digest(p) for p in manifests}) > 1:
                raise ValueError(f"Conflicting fitted generations for {prefix}/{key}: {manifests}")
    return {(members[0] if len(members) == 1 else members[0].parent / key): members for key, members in groups.items()}


def _performance_source(directories, model, prefix, suffixes, *, figure_aliases=None):
    sources = [p for folder in directories if (p := _source_file(
        folder, prefix, suffixes, model=model, figure_aliases=figure_aliases)) is not None]
    if len(sources) > 1:
        raise ValueError(f"Ambiguous report artifact for {prefix}/{model}{suffixes}: {sources}")
    return sources[0] if sources else None


def _shap_model_names(run_root, prefix, task):
    root = run_root / f"{task}_shap"
    names = set()
    for folder in (root, *root.glob("*/")):
        for path in folder.glob(f"{prefix}_*"):
            if not path.is_file() or not path.name.startswith(prefix + "_"):
                continue
            for suffix in ("_shap_values.csv", "_top_shap_biomarkers.csv",
                           "_per_class_shap.csv", "_shap_summary_beeswarm.png"):
                if path.name.endswith(suffix):
                    model = _report_model_key(path.name[len(prefix) + 1:-len(suffix)], task)
                    if folder != root and path.name == prefix + suffix:
                        model = _report_model_key(folder.name, task)
                    if (model and (folder == root or _report_model_key(folder.name, task) == model)
                            and _shap_owner_matches(folder, path.name.removesuffix(suffix), prefix)):
                        names.add(model)
                    break
    return sorted(names)


def _model_shap_source(directory, prefix, suffixes, *, figure_aliases=None):
    root = directory.parent
    task = root.name.removesuffix("_shap")
    if root.name not in {"classification_shap", "regression_shap"}:
        return _source_file(directory, prefix, suffixes, model=directory.name, figure_aliases=figure_aliases)
    model = _report_model_key(directory.name, task)
    if model is None:
        return None
    locations = [root, *(p for p in sorted(root.glob("*/")) if _report_model_key(p.name, task) == model)]
    if suffixes == ("_shap_summary_beeswarm.png",):
        return _resolve_beeswarm_source(root, locations, prefix, model, task, figure_aliases)
    paths = None
    if suffixes == ("_shap_values.csv",):
        from core.shap_plotting import read_shap_device_record
        from engines.reliability.biomarker_reliability import _read_final_importance

        guard = read_shap_device_record(root, prefix, model)
        if guard is not None:
            candidates, paths = [], []
            for location in locations:
                _source_file(location, prefix, suffixes, model=model, table_candidates=candidates)
            for path in candidates:
                try:
                    _read_final_importance(path, model, task, class_errors=[], run_prefix=prefix, device_record=guard)
                except ValueError:
                    continue  # Already diagnosed by the component validator.
                paths.append(path)
    if paths is None:
        paths = [p for location in locations if (p := _source_file(location, prefix, suffixes, model=model)) is not None]
    if not paths:
        return None
    if len(paths) > 1 and len({_file_digest(p) for p in paths}) != 1:
        raise ValueError(f"Ambiguous report artifact: conflicting SHAP sources for {prefix}/{model}: {paths}")
    return paths[0]


def _resolve_beeswarm_source(root, locations, prefix, model, task, figure_aliases):
    from core.shap_plotting import read_shap_device_record, require_shap_device_binding
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report

    figures = []
    for folder in locations:
        _source_file(folder, prefix, ("_shap_summary_beeswarm.png",), model=model, figure_candidates=figures)
    if not figures:
        return None
    figures = list(dict.fromkeys(figures))
    valid, invalid = {}, {}
    guard = read_shap_device_record(root, prefix, model)
    for figure in figures:
        binding = None
        try:
            declaration = figure.with_suffix(".figure-formats.json")
            record = json.loads(declaration.read_text(encoding="utf-8")) if declaration.is_file() else {}
            evidence = record.get("shap_evidence") if isinstance(record, dict) else None
            binding = evidence.get("fitted_manifest") if isinstance(evidence, dict) else None
            _merge_figure_members(figure, ())
            require_shap_device_binding(guard, binding, figure, table_digest=evidence.get("table_sha256")
                                        if isinstance(evidence, dict) else None)
            valid[figure] = (binding, 2 if evidence else int(declaration.is_file()))
        except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
            invalid[figure] = (binding, exc)
    if len(figures) > 1:
        current = _validate_report_shap_fit(root.parent, prefix, task, model, _model_aliases_for_report(model),
                                            [], requires_binding=False)
        if current is None and guard is not None:
            current = guard["fitted_manifest"]
        qualified = {path: value for path, value in valid.items() if current is not None and value[0] == current}
        if qualified:
            # A separately verified current generation can supersede unrelated alias evidence.
            for path, (binding, exc) in invalid.items():
                if binding == current:
                    raise exc
                warnings.warn(f"Ignored incompatible historical SHAP figure {path}: {exc}", RuntimeWarning, stacklevel=2)
            valid = qualified
            invalid = {}
    if invalid:
        raise next(iter(invalid.values()))[1]
    if len(valid) > 1 and len({_file_digest(path) for path in valid}) != 1:
        raise ValueError(f"Ambiguous report artifact: conflicting SHAP sources for {prefix}/{model}: {list(valid)}")
    source = max(valid, key=lambda path: valid[path][1])
    peers = [path for path in valid if path != source]
    if peers:
        _merge_figure_members(source, tuple(peers))
    if figure_aliases is not None:
        figure_aliases.extend(peers)
    return source


def _beeswarm_display_source(directory, prefix, figure):
    if figure is not None:
        stem = figure.name.removesuffix("_shap_summary_beeswarm.png")
        display = figure.with_name(stem + "_shap_beeswarm_evidence.npz")
        if display.is_file():
            return display
        return None
    return _model_shap_source(directory, prefix, ("_shap_beeswarm_evidence.npz",))


def _model_diagnostic_sources(model_dirs: list[Path], prefix: str, suffix: str) -> dict[Path, Path]:
    """Resolve diagnostics without letting two model directories claim one identity."""
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report

    sources = {}
    seen = {}
    for directory in model_dirs:
        source = _source_file(directory, prefix, (suffix,), model=directory.name)
        if source is None:
            continue
        identity = frozenset(_model_aliases_for_report(directory.name))
        if identity in seen:
            raise ValueError(f"Ambiguous report artifact for {prefix}/{directory.name}{suffix}: {seen[identity]}, {source}")
        seen[identity] = source
        sources[directory] = source
    return sources


def _biomarker_display_labels(
    table: pd.DataFrame,
    display_names: dict[str, str],
    protein_column: str = "Protein",
) -> list[str]:
    """Return canonical publication labels without altering source identifiers."""
    if protein_column not in table.columns:
        return []
    return [
        display_names.get(str(protein), str(protein))
        for protein in table[protein_column].astype(str)
    ]


def _plot_publication_biomarker_bars(
    table: pd.DataFrame,
    value_column: str,
    output: Path,
    display_names: dict[str, str],
    *,
    title: str,
    subtitle: str,
    x_label: str,
    top: int = 30,
    annotation_columns: tuple[str, str] | None = None,
    larger_labels: bool = False,
) -> None:
    """Render existing biomarker scores with publication-only display names."""
    if table.empty or not {"Protein", value_column}.issubset(table.columns):
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    view = table.copy()
    view[value_column] = pd.to_numeric(view[value_column], errors="coerce")
    view = view.dropna(subset=[value_column]).sort_values(value_column, ascending=False).head(top)
    if view.empty:
        return
    view = view.iloc[::-1]
    record_figure_proteins(output, view["Protein"])
    labels = _biomarker_display_labels(view, display_names)
    values = view[value_column].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(8.8 if larger_labels else 8.4, max(4.4, 0.30 * len(view) + 1.8)))
    bars = ax.barh(labels, values, color="#4C78A8", height=0.68)
    max_value = float(np.nanmax(np.abs(values))) if len(values) else 0.0
    offset = max(max_value * 0.012, 1e-9)
    for index, (bar, value) in enumerate(zip(bars, values)):
        annotation = format_effect_value(value)
        if annotation_columns is not None:
            count_column, frequency_column = annotation_columns
            count_value = pd.to_numeric(
                view.iloc[index].get(count_column, 0),
                errors="coerce",
            )
            frequency_value = pd.to_numeric(
                view.iloc[index].get(frequency_column, 0.0),
                errors="coerce",
            )
            count = 0 if pd.isna(count_value) else int(count_value)
            frequency = 0.0 if pd.isna(frequency_value) else float(frequency_value)
            annotation = f"{annotation} | {count} models ({frequency:.0%})"
        ax.text(
            value + offset,
            bar.get_y() + bar.get_height() / 2,
            annotation,
            va="center",
            fontsize=9.4 if larger_labels else 8.2,
            color="#374151",
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel("")
    ax.set_xlim(0, max_value * (1.49 if larger_labels and annotation_columns else
                               1.42 if annotation_columns else 1.20) if max_value > 0 else 1.0)
    fig.suptitle(title, y=0.985, fontsize=14, fontweight="bold")
    fig.text(0.125, 0.935, subtitle, ha="left", va="top", fontsize=9)
    style_publication_axis(ax)
    if larger_labels:
        ax.tick_params(axis="y", labelsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(output)
    plt.close(fig)
    _figure_members(output, complete=True)


def _model_stability_source(run_root: Path, prefix: str, model_dir: Path) -> Path | None:
    key = stability_artifact_key(model_dir.name)
    return _source_file(
        run_root / "biomarker_reliability",
        prefix,
        (f"_{key}_top_marker_stability.csv",),
        exact_run=True,
    )


def _export_evaluation_metrics(target: Path, task: str, model: str, table_path: Path | None,
                               figure: Path | None, aliases: tuple[Path, ...]) -> None:
    if figure is not None:
        _merge_figure_members(figure, aliases)
    if table_path is None:
        return  # A figure alone does not establish the underlying metric scope.
    table = _read_csv(table_path)
    _validate_supplied_identity(table, model, task, context=str(table_path))
    if "MetricScope" not in table or len(table) != 1 or table["MetricScope"].iat[0] != POOLED_OOF_SCOPE:
        if figure is not None:
            raise ValueError(f"Publication evaluation figure lacks matching pooled OOF evidence: {table_path}")
        return
    destination = target / "Evaluation_Metrics.png"
    _export(table_path, destination.with_suffix(".csv"))
    if task == "regression" and not pooled_regression_available(table, table_path):
        if figure is not None:
            raise ValueError(f"Unexpected pooled figure without representable metrics: {figure}")
        return
    binding = figure.with_suffix(".figure-formats.json") if figure is not None else None
    if binding is not None and binding.is_file():
        record = json.loads(binding.read_text(encoding="utf-8"))
        digest = record.get("metric_table_sha256")
        if digest is not None:
            if digest != _file_digest(table_path):
                raise ValueError(f"Pooled OOF figure does not match its metric CSV: {figure}, {table_path}")
            _export_figure(figure, destination, aliases=aliases)
            bind_metric_figure(destination, destination.with_suffix(".csv"))
            return
    plot_pooled_evaluation(table, task, destination)
    _figure_members(destination, complete=True)
    bind_metric_figure(destination, destination.with_suffix(".csv"))


def _export_model(
    run_root: Path,
    final_root: Path,
    prefix: str,
    task: str,
    model_dir: Path,
    display_names: dict[str, str],
    *,
    annotation_table: pd.DataFrame | None = None,
    rejected_shap=(),
    performance_dirs=None,
    directional_sources=(),
) -> None:
    target = final_root / _model_export_name(model_dir, task)
    shap_root = run_root / f"{task}_shap" / model_dir.name
    directories = performance_dirs or (model_dir,)

    def model_source(suffixes: tuple[str, ...], *, figure_aliases=None) -> Path | None:
        return _performance_source(directories, model_dir.name, prefix, suffixes, figure_aliases=figure_aliases)

    def model_figure(suffixes: tuple[str, ...]):
        aliases = []
        source = model_source(suffixes, figure_aliases=aliases)
        return source, tuple(aliases)

    audit_diagnostic_separation(model_dir, prefix, directories=directories)
    common = {
        "Nested_Cross_Validation.png": (
            "_nested_cv_f1_auc.png",
            "_metrics_line_plot.png",
            "_metrics_over_folds.png",
        ),
        "Learning_Curve.png": ("_learning_curve.png",),
        "Training_Size_Diagnostic.png": ("_training_size_curve.png",),
        "Missingness_Landscape.png": ("_missingness_landscape.png",),
        "Missingness_Retention_Stability.png": ("_missingness_retention_stability.png",),
    }
    if task == "regression":
        common.update({"Validation_Curve.png": ("_validation_curve.png",),
                       "Optuna_Optimization_History.png": ("_optuna_optimization_history.png",),
                       "Boosting_Iteration.png": ("_boosting_iteration.png",)})
    task_specific = (
        {
            "ROC.png": ("_roc_curve.png",),
            "Confusion_Matrix.png": ("_confusion_matrix.png",),
        }
        if task == "classification"
        else {
            "Observed_vs_Predicted.png": ("_overall_prediction.png", "_predictions.png"),
            "Residuals.png": ("_overall_residuals.png", "_residuals.png"),
        }
    )
    for destination, suffixes in {**common, **task_specific}.items():
        source, aliases = model_figure(suffixes)
        phased_neural = (task == "classification" and model_dir.name.upper() == "VAE") or (
            task == "regression" and _normalized(model_dir.name) in {"vaereg", "mlpvaereg", "vaemlpreg", "mlpinvaereg"}
        )
        if phased_neural and destination == "Learning_Curve.png" and source is not None:
            from engines.report.Step5_PDF_summary_analysis import _vae_phase_report_figure
            _merge_figure_members(source, aliases)
            output = target / destination
            _vae_phase_report_figure(str(source), output, task=task)
            if _figure_provenance(output, _figure_members(output, complete=True)) != "three-format-v1":
                raise ValueError(f"Phase diagnostic lacks its committed figure provenance: {output}")
            declaration = json.loads(output.with_suffix(".figure-formats.json").read_text(encoding="utf-8"))
            _verify_phase_figure_source(output.relative_to(final_root), declaration.get("phase_source"),
                                        prefix=prefix, task=task, phase_input=source)
        elif destination == "ROC.png":
            _export_figure(source, target / destination, aliases=aliases, roc_title=f"{target.name} ROC")
        else:
            _export_figure(source, target / destination, aliases=aliases)
    metrics_png, metrics_csv = (("_pooled_oof_metrics.png",), ("_final_validation_metrics.csv",)) if task == "regression" else (
        ("_publication_metrics.png",), ("_publication_metrics.csv", "_final_validation_metrics.csv"),
    )
    figure, aliases = model_figure(metrics_png)
    _export_evaluation_metrics(target, task, model_dir.name, model_source(metrics_csv), figure, aliases)
    outer_metrics = model_source(("_outer_fold_metrics.csv",))
    fold_figure, fold_aliases = model_figure(("_mean_fold_metrics.png",))
    fold_csv = model_source(("_mean_fold_metrics.csv",))
    summary = _read_csv(fold_csv)
    if task == "regression" and fold_csv is None:
        folds = _read_csv(outer_metrics)
        if {"MSE", "RMSE", "MAE", "R2"}.issubset(folds.columns) and not folds.empty:
            summary = regression_fold_summary(folds)
    if fold_figure is not None:
        _merge_figure_members(fold_figure, fold_aliases)
    if not summary.empty:
        output = target / "Mean_Fold_Metrics.png"
        target.mkdir(parents=True, exist_ok=True)
        if not {"Metric", "Score", "FoldSD", "ValidFolds", "MetricScope"}.issubset(summary.columns):
            raise ValueError(f"Invalid mean-fold metric evidence: {fold_csv}")
        if not summary["MetricScope"].eq("Arithmetic mean of valid outer-fold metrics").all():
            raise ValueError(f"Wrong mean-fold metric scope: {fold_csv}")
        record = fold_figure.with_suffix(".figure-formats.json") if fold_figure is not None else None
        bound = json.loads(record.read_text(encoding="utf-8")).get("metric_table_sha256") if record and record.is_file() else None
        if bound is not None:
            if fold_csv is None or bound != _file_digest(fold_csv):
                raise ValueError(f"Mean-fold evaluation figure does not match its metric CSV: {fold_figure}")
            _export_figure(fold_figure, output, aliases=fold_aliases)
            _export(fold_csv, output.with_suffix(".csv"))
        else:
            if fold_csv is not None:
                _export(fold_csv, output.with_suffix(".csv"))
            else:
                summary.to_csv(output.with_suffix(".csv"), index=False)
            if summary["Score"].notna().any():
                plot_metric_bars(summary["Metric"], summary["Score"], "Mean Outer-Fold Evaluation", output)
                _figure_members(output, complete=True)
        if output.is_file():
            bind_metric_figure(output, output.with_suffix(".csv"))
    _export(outer_metrics, target / "Outer_Fold_Metrics.csv")
    _export(model_source(("_missingness_qc.csv",)), target / "Missingness_QC.csv")
    _export(model_source(("_training_size_status.csv",)), target / "Training_Size_Availability.csv")
    _export(model_source(("_learning_curve_status.csv",)), target / "Learning_Curve_Availability.csv")
    audit_diagnostic_separation(model_dir, prefix, target, directories=directories)

    include_shap = not _shap_blocked(rejected_shap, model_dir.name, "beeswarm")
    beeswarm_aliases = []
    beeswarm_source = (_model_shap_source(shap_root, prefix, ("_shap_summary_beeswarm.png",),
                                         figure_aliases=beeswarm_aliases) if include_shap else None)
    beeswarm_evidence = _beeswarm_display_source(shap_root, prefix, beeswarm_source) if include_shap else None
    beeswarm_target = target / "Official_SHAP_Beeswarm.png"
    redrawn = False
    if beeswarm_source and beeswarm_evidence:
        from core.shap_plotting import read_beeswarm_evidence, redraw_beeswarm_if_changed

        ids = read_beeswarm_evidence(beeswarm_evidence, beeswarm_source)[2]
        roles = _read_csv(_model_shap_source(shap_root, prefix, ("_shap_values.csv",)))
        excluded = set(roles.loc[roles["FeatureRole"].eq("COVARIATE"), "Feature"]) if {"Feature", "FeatureRole"}.issubset(roles) else set()
        record_figure_proteins(beeswarm_target, (protein for protein in ids if protein not in excluded))
        redrawn = redraw_beeswarm_if_changed(beeswarm_evidence, beeswarm_source, beeswarm_target, display_names)
    if redrawn:
        _figure_members(beeswarm_target, complete=True)
        source_declaration = beeswarm_source.with_suffix(".figure-formats.json")
        if source_declaration.is_file():
            original = json.loads(source_declaration.read_text(encoding="utf-8"))
            bindings = {key: original[key] for key in ("shap_output", "shap_evidence") if key in original}
            if bindings:
                declaration = beeswarm_target.with_suffix(".figure-formats.json")
                record = json.loads(declaration.read_text(encoding="utf-8"))
                record.update(bindings)
                declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
    else:
        _export_figure(beeswarm_source, beeswarm_target, aliases=beeswarm_aliases)
    top_source = (_model_shap_source(shap_root, prefix, ("_top_shap_biomarkers.csv",))
                  if not _shap_blocked(rejected_shap, model_dir.name, "top") else None)
    top = _top_biomarker_rows(top_source)
    if not top.empty:
        target.mkdir(parents=True, exist_ok=True)
        stem = "Top_SHAP_Biomarkers" if _table_is_true_shap(top) else "Top_Biomarker_Importance"
        top.to_csv(target / f"{stem}.csv", index=False)
        _plot_top_shap(top, target / f"{stem}.png", task, display_names)
    if task == "classification" and not _shap_blocked(rejected_shap, model_dir.name, "class"):
        per_class = _model_shap_source(shap_root, prefix, ("_per_class_shap.csv",))
        if per_class is not None:
            _export_model_class_shap(per_class, target / "Per_Class_SHAP", display_names, model_dir.name,
                                     annotation_table=annotation_table)
    if task == "classification" and top_source is not None and directional_sources:
        _optional_publication_figure(_export_grouped_shap, target / "Grouped_Average_SHAP.png",
                                     top_source, directional_sources, display_names)
    stability = _read_csv(_model_stability_source(run_root, prefix, model_dir))
    if not stability.empty:
        target.mkdir(parents=True, exist_ok=True)
        key = stability_artifact_key(model_dir.name)
        _plot_publication_biomarker_bars(
            stability,
            "TopMarkerStabilityScore",
            target / f"{prefix}_{key}_top_marker_stability.png",
            display_names,
            title=f"{_model_export_name(model_dir, task)} Top-marker Stability",
            subtitle="Outer-fold support and rank stability for this model's top markers.",
            x_label="Top-marker stability score",
            top=20,
            larger_labels=True,
        )
    if target.exists() and not any(target.iterdir()):
        target.rmdir()


def _read_csv(path: Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    try:
        from core.data_contracts import read_protein_evidence

        return read_protein_evidence(path)
    except Exception as exc:
        raise ValueError(f"Cannot read publication CSV '{path}': {exc}") from exc


def read_group_recommendations(path: Path | None) -> pd.DataFrame:
    table = _read_csv(path)
    if path is None:
        return table
    scores = ("NormalizedImportance", "ConsensusScore", "StabilityScore", "RecommendedBiomarkerScore")
    required = {"ComparisonGroup", "Protein", *scores}
    if not required.issubset(table):
        raise ValueError(f"Invalid group Recommendation schema in '{path}': missing {sorted(required - set(table))}.")
    groups = pd.to_numeric(table["ComparisonGroup"], errors="raise")
    if (groups.isna().any() or not np.isfinite(groups).all() or groups.lt(1).any() or groups.mod(1).ne(0).any()
            or table["Protein"].isna().any() or table["Protein"].astype(str).str.strip().eq("").any()
            or table.assign(ComparisonGroup=groups).duplicated(["ComparisonGroup", "Protein"]).any()):
        raise ValueError(f"Invalid group Recommendation identities in '{path}'.")
    for column in scores:
        if np.isinf(pd.to_numeric(table[column], errors="raise").to_numpy(dtype=float)).any():
            raise ValueError(f"Invalid group Recommendation values in '{path}': {column}.")
    return table


def _group_recommendation_required(root: Path, prefix: str) -> bool:
    manifest = root / "workflow" / f"{prefix}_workflow_manifest.csv"
    if not manifest.exists() and not manifest.is_symlink():
        return False
    rows = _read_csv(manifest)
    if not {"RecordType", "Name"}.issubset(rows):
        return False  # Historical manifests did not declare this producer contract.
    parameters = rows.loc[rows["RecordType"].eq("Parameter")]
    contract_rows = parameters.loc[parameters["Name"].eq("GroupRecommendationContract")]
    if contract_rows.empty:
        return False
    if not {"Value", "Status"}.issubset(rows):
        raise ValueError(f"Incomplete group Recommendation contract in '{manifest}'.")
    recorded_prefix = parameters.loc[parameters["Name"].eq("Prefix"), "Value"]
    if (contract_rows["Value"].tolist() != [GROUP_RECOMMENDATION_CONTRACT] or
            len(recorded_prefix) != 1 or str(recorded_prefix.iloc[0]) != prefix):
        raise ValueError(f"Invalid group Recommendation contract for '{manifest}'.")
    status = rows.loc[rows["RecordType"].eq("Stage") & rows["Name"].eq("RecommendedBiomarkers"), "Status"]
    if len(status) != 1 or status.iloc[0] not in {"PASS", "FAIL", "SKIPPED", "PENDING", "RUNNING"}:
        raise ValueError(f"Invalid RecommendedBiomarkers stage status in '{manifest}'.")
    return status.iloc[0] == "PASS"


def resolve_group_recommendation_source(
    root: Path, prefix: str | None, *, task: str | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve applicable source evidence and return its verified byte digest."""
    directory = root / "biomarker_reliability"
    if prefix is None:
        # A prefix-free legacy report can only use explicitly unscoped files.
        candidates = [base / GROUP_RECOMMENDATION_SUFFIX for base in (directory, root)]
        present = [path for path in candidates if path.exists() or path.is_symlink()]
        if not present:
            return None, None
        if not all(path.is_file() for path in present):
            raise ValueError(f"Invalid unscoped group Recommendation artifact: {present}")
        digests = {_file_digest(path) for path in present}
        if len(digests) != 1:
            raise ValueError(f"Ambiguous unscoped group Recommendation artifacts: {present}")
        return present[0], digests.pop()

    canonical = directory / f"{prefix}_{GROUP_RECOMMENDATION_SUFFIX}"
    flat = root / canonical.name
    required = _group_recommendation_required(root, prefix)
    verified = {}
    declared_tasks = set()
    for expected in (canonical, flat):
        declaration = expected.with_name(f"{prefix}_{GROUP_RECOMMENDATION_RECORD}")
        if not declaration.exists() and not declaration.is_symlink():
            continue
        try:
            record = json.loads(declaration.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read group Recommendation artifact declaration: '{declaration}'.") from exc
        if task is None and isinstance(record, dict) and record.get("task") in ("classification", "regression"):
            task = _final_export_task(root, prefix)
        if (not isinstance(record, dict) or record.get("prefix") != prefix
                or record.get("name") != expected.name or record.get("status") != "available"
                or record.get("contract") != GROUP_RECOMMENDATION_CONTRACT
                or record.get("task") not in (None, "classification", "regression")
                or (task is not None and record.get("task") not in (None, task))
                or not re.fullmatch(r"[0-9a-f]{64}", str(record.get("sha256", "")))):
            raise ValueError(f"Invalid group Recommendation artifact declaration: '{declaration}'.")
        if record.get("task") is not None:
            declared_tasks.add(record["task"])
        if not expected.is_file():
            raise ValueError(f"Missing or invalid required group Recommendation artifact: '{expected}'.")
        actual = _file_digest(expected)
        if actual != record["sha256"]:
            raise ValueError(f"Group Recommendation artifact hash mismatch: '{expected}'.")
        verified[expected] = actual
    if len(declared_tasks) > 1:
        raise ValueError(f"Conflicting group Recommendation task declarations for '{prefix}'.")
    source = _source_file(directory, prefix, (GROUP_RECOMMENDATION_SUFFIX,), exact_run=True)
    if (required and source != canonical) or (not canonical.is_file() and (canonical.exists() or canonical.is_symlink())):
        raise ValueError(f"Missing or invalid required group Recommendation artifact: '{canonical}'.")
    # Flat evidence cannot substitute for the artifact of a completed workflow stage.
    if flat.exists() or flat.is_symlink():
        if not flat.is_file():
            raise ValueError(f"Invalid group Recommendation artifact: '{flat}'.")
        if source == canonical and (verified.get(flat) or _file_digest(flat)) != (
                verified.get(source) or _file_digest(source)):
            raise ValueError(f"Ambiguous group Recommendation artifacts: '{source}', '{flat}'.")
        if source != canonical and not required:
            source = flat
    if source is None or source.name == GROUP_RECOMMENDATION_SUFFIX:
        flat_alias = _source_file(root, prefix, (GROUP_RECOMMENDATION_SUFFIX,), exact_run=True)
        if source is not None and flat_alias is not None and _file_digest(source) != _file_digest(flat_alias):
            raise ValueError(f"Ambiguous group Recommendation artifacts: '{source}', '{flat_alias}'.")
        source = source or flat_alias
        if source is not None and source.name == GROUP_RECOMMENDATION_SUFFIX and any(
            path.is_file() and path.name != canonical.name
            for base in (directory, root)
            for path in base.glob(f"*_{GROUP_RECOMMENDATION_SUFFIX}")
        ):
            raise ValueError(f"Cannot bind unscoped group Recommendation artifact '{source}' to '{prefix}'.")
    if source is None:
        return None, None
    return source, verified.get(source) or _file_digest(source)


def _stage_group_recommendations(root: Path, final_root: Path, prefix: str, task: str | None) -> pd.DataFrame:
    source, digest = resolve_group_recommendation_source(root, prefix, task=task)
    if source is None:
        return read_group_recommendations(None)
    staged = final_root / "SHAP" / "Group_Recommendations.csv"
    if not _export(source, staged) or not staged.is_file():
        raise ValueError(f"Missing staged group Recommendation artifact: '{staged}' from '{source}'.")
    if _file_digest(staged) != digest:
        raise ValueError(f"Staged group Recommendation artifact hash mismatch: '{staged}' from '{source}'.")
    return read_group_recommendations(staged)


def _export_model_class_shap(source: Path, target: Path, display_names: dict[str, str], model: str,
                             *, annotation_table: pd.DataFrame | None = None) -> None:
    from core.publication_utils import plot_average_shap_per_class
    from engines.reliability.biomarker_reliability import _validate_supplied_identity

    scientific_hash = _file_digest(source)
    table = _report_per_class_shap_table(source)
    if _file_digest(source) != scientific_hash:
        raise ValueError(f"Per-class SHAP source changed while reading: {source}")
    _validate_supplied_identity(table, model, "classification", context=str(source))
    if table.empty or "ClassFigureKey" not in table:
        return  # A legacy plot may have a different, unverified class filename.
    _synchronize_per_class_annotations(table, annotation_table)
    table["DisplayFeature"] = table["Feature"].map(display_names).fillna(table["Feature"])
    target.mkdir(parents=True, exist_ok=True)
    published_table = target / source.name
    table.to_csv(published_table, index=False)
    table_hash = _file_digest(published_table)
    for (key, label), rows in table.groupby(["ClassFigureKey", "ClassName"], sort=False):
        figure = target / f"{source.stem}_{key}.png"
        plot_average_shap_per_class(rows, str(label), figure)
        if meaningful_display_mask(rows["MeanSHAP"]).any():
            _figure_members(figure, complete=True)
            declaration = figure.with_suffix(".figure-formats.json")
            record = json.loads(declaration.read_text(encoding="utf-8"))
            record["class_source"] = {"table": source.name, "sha256": table_hash, "source_sha256": scientific_hash,
                                      "key": str(key), "label": str(label)}
            declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")


def _verify_benchmark_tables(metadata, prefix, task, resolve):
    """Validate the actual files selected for presentation, including unranked runs."""
    if (not isinstance(metadata, dict) or metadata.get("Task", task) != task
            or (prefix and any(metadata.get(k, prefix) != prefix for k in ("Prefix", "RunPrefix")))):
        raise ValueError("Wrong Benchmark task or run identity in report evidence.")
    ranked = metadata.get("ComparisonScope") not in {"individual", "unavailable"}
    if not ranked and ("RankingSHA256" in metadata or metadata.get("BestModel")):
        raise ValueError("Contradictory Benchmark ranking availability in report evidence.")
    for field, suffix in (("RankingSHA256", "model_ranking.csv"), ("IndividualOOFSHA256", "individual_oof_metrics.csv")):
        if field in metadata:
            path = resolve(f"{task}_{suffix}")
            if not path or not Path(path).is_file() or _file_digest(Path(path)) != metadata[field]:
                raise ValueError(f"Missing or altered Benchmark {suffix} for {prefix}.")
    return ranked


def _benchmark_has_ranking(benchmark: Path, prefix: str, task: str) -> bool:
    summary = _source_file(benchmark, prefix, (f"{task}_best_model_summary.json",), exact_run=True)
    if summary is None:
        return True
    metadata = json.loads(summary.read_text(encoding="utf-8"))
    ranked = _verify_benchmark_tables(
        metadata, prefix, task, lambda name: _source_file(benchmark, prefix, (name,), exact_run=True),
    )
    if "RankingSHA256" in metadata:
        from core.overall_benchmark import read_benchmark_selection

        return read_benchmark_selection(benchmark, prefix, task) is not None
    return ranked


def _refresh_benchmark_roc(root, prefix, comparison, output, *, final_root):
    """Redraw the ranked run's ROC from its existing bound held-out curves."""
    from core.classification_metrics import read_roc_payload
    from core.overall_benchmark import _benchmark_roc_curves, _model_directories, _model_identity, _plot_all_model_roc

    columns = ["Model", "OOF AUC", "OOF Micro AUC"]
    if not set(columns).issubset(comparison) or comparison.empty:
        return False
    expected = {str(model): (macro, micro) for model, macro, micro in comparison[columns].itertuples(index=False, name=None)}
    if len(expected) != len(comparison):
        raise ValueError("Duplicate Benchmark ROC model identities.")
    # The individual publication stage has already validated these coordinates against
    # their held-out predictions. Use its bindings rather than recomputing ROC or AUC.
    bindings = {}
    for path in final_root.glob("*/ROC.figure-formats.json"):
        source = json.loads(path.read_text(encoding="utf-8")).get("roc_source")
        if source and source.get("predictions_sha256"):
            identity = _model_identity(source["model"])
            if bindings.setdefault(identity, source) != source:
                raise ValueError(f"Conflicting fitted ROC evidence for {source['model']}.")
    inputs = (root / "classification", root / "overall_benchmark" / "_localized_models")
    candidates = [[folder for folder in _model_directories(base) if folder.name in expected]
                  for base in inputs if base.is_dir()]
    candidates = [directories for directories in candidates if {folder.name for folder in directories} == set(expected)]
    if len(candidates) != 1:
        # Without a unique producer scope, the existing Overall ROC remains authoritative.
        return False
    directories, = candidates
    curves, sources = [], []
    for folder in directories:
        model = folder.name
        macro, micro = map(float, expected[model])
        binding = bindings.get(_model_identity(model))
        if binding is None:
            if np.isfinite([macro, micro]).any() or any(folder.glob(f"{prefix}_*_roc_data.npy")):
                return False
            continue
        coordinates = folder / binding["name"]
        if not coordinates.is_file() or binding["prefix"] != prefix or _file_digest(coordinates) != binding["sha256"]:
            return False
        evidence = read_roc_payload(coordinates)
        if _file_digest(coordinates) != binding["sha256"]:
            raise ValueError(f"{model}: Benchmark ROC evidence changed during publication.")
        checked = {key: (evidence["fpr"][key], evidence["tpr"][key], value)
                   for key, value in evidence["roc_auc"].items()}
        saved = _benchmark_roc_curves(model, checked, evidence["class_count"])
        by_type = {curve["roc_type"]: curve["auc"] for curve in saved}
        binary = by_type.get("binary", np.nan)
        observed = by_type.get("macro", binary), by_type.get("micro", binary)
        if not np.allclose(observed, [macro, micro], rtol=0, atol=1e-12, equal_nan=True):
            return False
        sources.append({"Model": model, "Prefix": prefix, "CoordinateFile": coordinates.name,
                        "CoordinateSHA256": binding["sha256"], "PredictionSHA256": binding["predictions_sha256"]})
        curves.extend(saved)
    if not curves:
        return False
    output.parent.mkdir(parents=True, exist_ok=True)
    _plot_all_model_roc(curves, "Descriptive ROC: model-specific held-out samples", output)
    _figure_members(output, complete=True)
    table = output.with_suffix(".csv")
    pd.DataFrame(sources).to_csv(table, index=False)
    bind_metric_figure(output, table)
    return True


def _best_model_shap_dir(run_root: Path, prefix: str, task: str, *, selected_model: str | None = None) -> Path | None:
    from core.overall_benchmark import read_benchmark_selection

    best_model = selected_model or read_benchmark_selection(run_root / "overall_benchmark", prefix, task)
    shap_root = run_root / f"{task}_shap"
    candidates = [path for path in shap_root.iterdir() if path.is_dir()] if shap_root.exists() else []
    applicable = set(_shap_model_names(run_root, prefix, task))
    if applicable:
        candidates = [path for path in candidates if _report_model_key(path.name, task) in applicable]
    scoped = {_report_model_key(path.name, task) for path in candidates}
    candidates.extend(shap_root / model for model in applicable - scoped)
    if best_model:
        from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name
        best_key = _normalize_model_name(best_model)
        matches = []
        for candidate in candidates:
            aliases = _model_aliases_for_report(candidate.name) | {
                _normalize_model_name(MODEL_EXPORT_NAMES.get(candidate.name, candidate.name))
            }
            if best_key in aliases:
                matches.append(candidate)
        if len(matches) > 1:
            model = _report_model_key(best_model, task)
            if model in applicable:
                return shap_root / model  # Artifact-level resolution checks every equivalent directory.
            raise ValueError(f"Ambiguous best-model SHAP directories for {best_model}: {matches}")
        return matches[0] if matches else None
    # A standalone single-model export is unambiguous without a benchmark.
    if len(candidates) == 1:
        return candidates[0]
    return shap_root / next(iter(applicable)) if len(applicable) == 1 else None


def _report_per_class_shap_table(path):
    from core.data_contracts import read_per_class_shap_evidence

    table = read_per_class_shap_evidence(path, allow_annotation_only=True)
    if "ClassFigureKey" in table:
        for key in table["ClassFigureKey"].unique():
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(key)) or key in {".", ".."}:
                raise ValueError(f"Invalid class figure key in {path}.")
    return table


def _top_biomarker_rows(path):
    table = _read_csv(path)
    if "FeatureRole" in table:
        table = table.loc[table["FeatureRole"].eq("BIOMARKER")]
    return _meaningful_rows(table, ("ImportanceValue", "MeanImportance", "MeanAbsSHAP", "MeanSHAP", "Importance"))


def _classification_signed_shap(shap_dir: Path | None, prefix: str, *, directional_sources=()) -> pd.DataFrame:
    source = _model_shap_source(shap_dir, prefix, ("_per_class_shap.csv",)) if shap_dir else None
    if source is None:
        return pd.DataFrame()
    digest = _file_digest(source) if directional_sources else None
    table = _report_per_class_shap_table(source)
    if "FeatureRole" in table:
        table = table.loc[table["FeatureRole"].eq("BIOMARKER")]
    table = _meaningful_rows(table, ("MeanSHAP",))
    if "GlobalRank" in table.columns:
        table = table.sort_values(["GlobalRank", "ClassName"])
    if digest is not None:
        if _file_digest(source) != digest:
            raise ValueError(f"Per-class SHAP source changed while reading: {source}")
        for _, record in directional_sources:
            if record["shap_evidence"].get("per_class_sha256") == digest:
                table.attrs["class_axis"] = record["shap_output"]["class_axis"]
                break
    return table.copy()


def _class_labels_for_plot(columns: pd.Index) -> tuple[list[object], list[str]]:
    class_labels = list(columns)
    display_labels = [str(label) for label in class_labels]
    if len(set(display_labels)) != len(display_labels):
        raise ValueError(
            "ClassName values must have unique display labels; distinct typed class labels "
            "cannot share the same string representation."
        )
    return class_labels, display_labels


def _class_plot_order(columns, class_axis=None):
    from core.classification_metrics import canonical_class_axis

    classes, names = _class_labels_for_plot(columns)
    by_name = dict(zip(names, classes, strict=True))
    colors = classification_colors(canonical_class_axis(names) if class_axis is None else class_axis)
    if not by_name.keys() <= colors.keys():
        raise ValueError("Plotted classes do not match the verified class axis.")
    return [by_name[name] for name in colors if name in by_name], colors


def _plot_top_shap(
    table: pd.DataFrame,
    output: Path,
    task: str,
    display_names: dict[str, str] | None = None,
) -> None:
    if table.empty:
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    if task == "classification" and {"Feature", "ClassName", "MeanSHAP"}.issubset(table.columns):
        rank_column = next((name for name in ("GlobalRank", "RankWithinClass") if name in table), None)
        if rank_column is None:
            # Historical signed means cannot reconstruct a mean-absolute ranking.
            top_features = table["Feature"].astype(str).drop_duplicates().tolist()
            if len(top_features) > 20:
                warnings.warn("Signed SHAP table retained; no ranking for a top-20 figure.", RuntimeWarning)
                return
        else:
            top_features = (
                table.groupby("Feature", as_index=False)[rank_column]
                .min()
                .sort_values(rank_column)
                .head(20)["Feature"]
                .astype(str)
                .tolist()
            )
        view = _meaningful_rows(
            table[table["Feature"].astype(str).isin(top_features)].copy(),
            ("MeanSHAP",),
        )
        if view.empty:
            return
        pivot = view.pivot_table(index="Feature", columns="ClassName", values="MeanSHAP", aggfunc="first")
        pivot = pivot.reindex([feature for feature in top_features[::-1] if feature in pivot.index])
        if pivot.empty:
            return
        record_figure_proteins(output, pivot.index)
        _class_labels_for_plot(pivot.columns)
        class_axis = table.attrs.get("class_axis")
        style = {}
        if class_axis is not None:
            columns, colors = _class_plot_order(pivot.columns, class_axis)
            pivot = pivot.loc[:, columns]
            style["color"] = [colors[str(label)] for label in columns]
        pivot.index = [display_names.get(str(feature), str(feature)) if display_names else str(feature) for feature in pivot.index]
        fig_height = max(5.8, 0.30 * len(pivot) + 2.0)
        fig, ax = plt.subplots(figsize=(8.2, fig_height))
        pivot.plot(kind="barh", ax=ax, width=0.78, **style)
        ax.axvline(0.0, color="#111827", linewidth=1.0)
        ax.set_xlabel("Mean signed SHAP")
        ax.set_ylabel("Protein")
        ax.set_title("Top Signed SHAP Biomarkers by Class" if rank_column else "Signed SHAP by Class")
        ax.legend(title="Class", frameon=False, loc="center left", bbox_to_anchor=(1.02, .5))
        style_publication_axis(ax)
    else:
        feature = "Feature" if "Feature" in table.columns else "Protein"
        value = next(
            (column for column in ("ImportanceValue", "MeanImportance", "MeanAbsSHAP", "MeanSHAP") if column in table.columns),
            None,
        )
        if value is None:
            return
        true_shap = _table_is_true_shap(table)
        view = _meaningful_rows(table, (value,)).head(30).sort_values(value)
        if view.empty:
            return
        record_figure_proteins(output, view[feature])
        fig_height = max(5.8, 0.24 * len(view) + 2.0)
        fig, ax = plt.subplots(figsize=(7.4, fig_height))
        labels = [
            display_names.get(str(protein), str(protein)) if display_names else str(protein)
            for protein in view[feature]
        ]
        ax.barh(labels, pd.to_numeric(view[value], errors="coerce"), color="#4C78A8")
        ax.set_xlabel("Mean absolute SHAP" if true_shap else "Model-specific importance")
        ax.set_ylabel("Protein")
        ax.set_title("Top SHAP Biomarkers" if true_shap else "Top Biomarker Importance")
        style_publication_axis(ax)
        ax.tick_params(axis="y", labelsize=10.5)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)
    _figure_members(output, complete=True)


def _table_is_true_shap(table: pd.DataFrame) -> bool:
    from engines.reliability.biomarker_reliability import _respect_explicit_shap_flag

    if table.empty or not {"IsTrueSHAP", "ImportanceType"} & set(table):
        return False
    return bool(_respect_explicit_shap_flag(table, pd.Series("SHAP", index=table.index)).eq("SHAP").all())


def _recommendation_importance_column(table: pd.DataFrame) -> str | None:
    raw = next((name for name in ("MeanImportance", "ImportanceValue", "MeanAbsSHAP", "MeanSHAP") if name in table), None)
    if "NormalizedImportance" in table:
        normalized = pd.to_numeric(table["NormalizedImportance"], errors="raise")
        if raw is None or normalized.notna().any():
            return "NormalizedImportance"
    return raw


def _recommendation_display_rows(table, importance_column):
    if importance_column == "NormalizedImportance":
        values = pd.to_numeric(table[importance_column], errors="raise")
        if (values.notna() & (~np.isfinite(values) | ~values.between(0, 1))).any():
            raise ValueError("Invalid normalized Recommendation value.")
        return table.loc[values.notna()].copy()
    return _meaningful_rows(table, (importance_column,))


_SIGNED_SHAP_UNITS = {
    "classification_probability": "class probability",
    "classification_probability_conditional_latent": "conditional class probability",
    "classification_raw_margin": "raw margin",
    "classification_decision_logit": "decision logit",
    "regression_prediction": "prediction units",
    "regression_prediction_conditional_latent": "conditional prediction units",
}


def _combine_directional_shap(evidence, *, single_model):
    """Normalize full model evidence before selecting rows; never impute a missing contribution."""
    groups = {}
    for model, space, matrix in evidence:
        axis = matrix.attrs.get("class_axis")
        # A historical positive-only result can contribute that output on
        # the same verified axis without imputing the unavailable first class.
        identity = tuple(axis) if axis is not None else frozenset(matrix.columns)
        groups.setdefault((space, identity), []).append((model, matrix))
    if not groups:
        return pd.DataFrame()
    (space, _), compatible = max(groups.items(), key=lambda item: len(item[1]))
    normalized = []
    for _, matrix in compatible:
        values = matrix.to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError("Non-finite signed SHAP contribution.")
        scale = np.max(np.abs(values[np.isfinite(values)]), initial=0.0)
        normalized.append(matrix if single_model or not scale else matrix / scale)
    grouped = pd.concat(normalized).groupby(level=0, sort=False)
    mean = grouped.mean().rename_axis(index="Feature", columns="ClassName").stack().rename("MeanSHAP")
    counts = grouped.count().rename_axis(index="Feature", columns="ClassName").stack().rename("ContributingModelCount")
    result = mean.to_frame().join(counts).reset_index()
    derived = []
    for _, matrix in compatible:
        columns = matrix.attrs.get("derived_decision_classes", ())
        if columns:
            derived.append(matrix.loc[:, list(columns)].notna().astype(int))
    if derived:
        derived_counts = pd.concat(derived).groupby(level=0, sort=False).sum()
        result["DerivedComplementaryModelCount"] = [
            int(derived_counts.at[feature, label]) if feature in derived_counts.index and label in derived_counts else 0
            for feature, label in result[["Feature", "ClassName"]].itertuples(index=False, name=None)
        ]
    units = _SIGNED_SHAP_UNITS[space]
    result.attrs.update(axis=(f"Mean signed SHAP ({units})" if single_model else "Normalized signed SHAP contribution"),
                        scope=f"{', '.join(name for name, _ in compatible)} | {units}")
    if space.startswith("classification_"):
        class_axis = compatible[0][1].attrs.get("class_axis")
        if class_axis is not None:
            result.attrs["class_axis"] = class_axis
    return result


def _consensus_selection_panels(rows, task):
    if not {"Model", "IsPerformanceSelected", "SelectionLevel"}.issubset(rows):
        return None, []
    selected = rows["IsPerformanceSelected"].astype(str).str.casefold().isin({"true", "1"})
    levels = pd.to_numeric(rows.loc[selected, "SelectionLevel"], errors="raise").dropna().unique()
    if len(levels) != 1 or levels[0] not in (1, 2, 3):
        return None, []
    level = int(levels[0])
    if level == 1:
        metrics = ("AUC", "WeightedF1") if task == "classification" else ("RMSE", "MAE", "R2")
        specs = [(metric, f"Mean{metric}", f"SD{metric}", f"Best{metric}Threshold") for metric in metrics]
    elif level == 2:
        specs = [("Benchmark relative performance", "RelativePerformanceScore", None, "RelativePerformanceThreshold")]
    else:
        specs = [("Authoritative Benchmark selection", None, None, None)]
    panels = []
    for label, value, sd, threshold in specs:
        values = pd.to_numeric(rows[value], errors="raise") if value in rows else None
        errors = pd.to_numeric(rows[sd], errors="raise") if sd in rows else None
        limits = pd.to_numeric(rows[threshold], errors="raise").dropna().unique() if threshold in rows else []
        if len(limits) > 1:
            raise ValueError(f"Conflicting saved Consensus threshold for {label}.")
        panels.append((label, values, errors, float(limits[0]) if len(limits) and np.isfinite(limits[0]) else None))
    return (level, selected), panels


def _consensus_plot_order(rows, task, benchmark_order):
    names = rows["Model"].map(lambda model: _report_model_key(model, task) or str(model))
    ranks = {_report_model_key(model, task) or str(model): rank
             for rank, model in enumerate(benchmark_order)}
    selected = rows["IsPerformanceSelected"].astype(str).str.casefold().isin({"true", "1"})
    order = sorted(range(len(rows)), key=lambda i: (not selected.iloc[i], ranks.get(names.iloc[i], len(ranks)), i))
    return rows.iloc[order], names.iloc[order].tolist()


def _plot_consensus_selection(rows, task, output, analysis, *, benchmark_order=()):
    if "IsPerformanceSelected" not in rows or "Model" not in rows:
        return
    rows, names = _consensus_plot_order(rows, task, benchmark_order)
    result, panels = _consensus_selection_panels(rows, task)
    if result is None:
        return
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    configure_publication_plots()
    level, selected = result
    height = max(4.6, .34 * len(names) + 2.7)
    fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False,
                             figsize=(4.4 * len(panels) + 1.4, height))
    fig.subplots_adjust(left=.13, right=.97, bottom=1 / height, top=1 - 1.25 / height, wspace=.25)
    green, grey = "#177F64", "#748094"
    metric_labels = {
        "AUC": "Mean Outer-fold AUC", "WeightedF1": "Mean Outer-fold Weighted F1",
        "RMSE": "Mean Outer-fold RMSE", "MAE": "Mean Outer-fold MAE", "R2": "Mean Outer-fold R²",
    }
    for ax, (label, values, errors, threshold) in zip(axes[0], panels, strict=True):
        for i, chosen in enumerate(selected):
            color = green if chosen else grey
            if level == 3:
                ax.scatter([int(chosen)], [i], c=color)
                continue
            value = values.iloc[i] if values is not None else np.nan
            sd = errors.iloc[i] if errors is not None else np.nan
            if np.isfinite(value):
                ax.errorbar(value, i, xerr=sd if np.isfinite(sd) and sd >= 0 else None,
                            fmt="o", color=color, capsize=3)
            else:
                ax.text(.04, i, "NA", transform=ax.get_yaxis_transform(), va="center")
        if threshold is not None:
            ax.axvline(threshold, color="#AB552C", linestyle="--")
        if level == 3:
            ax.set(xticks=[0, 1], xticklabels=["Not selected", "Selected"], xlim=(-.2, 1.2))
        title = metric_labels.get(label, label)
        if threshold is not None:
            direction = "≤" if label in {"RMSE", "MAE"} else "≥"
            title += f"\nSaved threshold: {direction} {threshold:.4g}"
        ax.set_title(title, fontsize=10.5)
        ax.set_yticks(range(len(names)), names)
        style_publication_axis(ax)
    axes[0, 0].invert_yaxis()
    mode = (f" | Single-model evidence: {_report_model_key(analysis[1][0], task) or analysis[1][0]}"
            if analysis and analysis[0] == "single_model" else "")
    fig.suptitle(f"Consensus selection: Level {level}{mode}", fontsize=12, y=1 - .18 / height)
    handles = [Line2D([], [], color=green, marker="o", linestyle="none", label=f"Selected ({selected.sum()})"),
               Line2D([], [], color=grey, marker="o", linestyle="none", label=f"Not selected ({(~selected).sum()})")]
    if any(threshold is not None for _, _, _, threshold in panels):
        handles.append(Line2D([], [], color="#AB552C", linestyle="--", label="Saved threshold"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .12 / height),
               ncol=len(handles), frameon=False)
    if level == 1 and any(errors is not None and errors.notna().any() for _, _, errors, _ in panels):
        fig.text(.5, .64 / height, "Error bars: sample SD across valid outer folds.", ha="center", fontsize=9)
    try:
        fig.savefig(output)
    finally:
        plt.close(fig)


def _optional_publication_figure(renderer, output, *args, **kwargs):
    try:
        return renderer(*args, output=output, **kwargs)
    except OSError as exc:
        for suffix in (*FIGURE_SUFFIXES, ".figure-formats.json"):
            output.with_suffix(suffix).unlink(missing_ok=True)
        warnings.warn(f"Optional figure unavailable ({output.name}): {exc}", RuntimeWarning, stacklevel=2)


def _recommendation_directional_shap(task, analysis, directional_sources):
    from core.overall_benchmark import _model_identity

    if task is None or analysis is None:
        return pd.DataFrame()
    mode, models, _ = analysis
    evidence = []
    for model in models:
        sources = directional_sources.get(_model_identity(model), ())
        if not sources:
            continue
        try:
            matrix, record, _ = _verified_signed_shap_means(sources)
            output = record["shap_output"]
            if output["task"] != task or output["output"] not in _SIGNED_SHAP_UNITS:
                continue
            evidence.append((model, output["output"], matrix))
        except (ValueError, OSError, EOFError, BadZipFile) as exc:
            warnings.warn(f"{model}: unavailable signed Recommendation display evidence: {exc}", RuntimeWarning, stacklevel=2)
    return _combine_directional_shap(evidence, single_model=mode == "single_model")


def _verified_signed_shap_means(sources):
    from core.shap_plotting import verify_binary_direction

    table, record = sources[0]
    binding = record["shap_evidence"]
    output = record["shap_output"]
    for _, peer in sources[1:]:
        other = peer["shap_evidence"]
        if (any(output.get(field) != peer["shap_output"].get(field) for field in ("task", "output", "class_axis"))
                or any(binding[field] != other[field] for field in ("fitted_manifest", "table_sha256"))
                or binding["cohort"]["sha256"] != other["cohort"]["sha256"]):
            raise ValueError("Conflicting verified directional SHAP sources.")
    cohort = table.with_name(binding["cohort"]["name"])
    if _file_digest(cohort) != binding["cohort"]["sha256"] or _file_digest(table) != binding["table_sha256"]:
        raise ValueError("Directional SHAP evidence changed after verification.")
    # Axes, fitted identity and full-cohort statistics were checked by the report source validator.
    with np.load(cohort, allow_pickle=False) as archive:
        arrays = archive["values"]
        ids = archive["feature_names"].tolist()
        means = np.mean(arrays, axis=1, dtype=np.float64).T
        metadata = binding["cohort"].get("explainer") or {}
        derived = False
        if "positive_class_probability" in archive.files or "binary_log_odds" in metadata:
            needed = ("base_values", "evaluated_output", "positive_class_probability")
            if any(name not in archive.files for name in needed):
                raise ValueError("Incomplete verified binary decision evidence.")
            derived = verify_binary_direction(output, metadata, arrays, {name: archive[name] for name in needed})
    labels = output["class_axis"][-arrays.shape[0]:] if output["task"] == "classification" else ["Prediction"]
    if derived:
        means = np.column_stack((-means[:, 0], means[:, 0]))
        labels = output["class_axis"]
    roles = _read_csv(table).set_index("Feature")
    matrix = pd.DataFrame(means, index=ids, columns=labels)
    if "FeatureRole" in roles:
        matrix = matrix.loc[roles["FeatureRole"].reindex(ids).eq("BIOMARKER")]
    if output["task"] == "classification":
        matrix.attrs["class_axis"] = output["class_axis"]
    if derived:
        matrix.attrs["derived_decision_classes"] = (labels[0],)
    return matrix, record, roles


def _grouped_shap_evidence(top_source, sources):
    matrix, record, global_rows = _verified_signed_shap_means(sources)
    scope = record["shap_output"]
    if scope["task"] != "classification":
        raise ValueError("Grouped class SHAP requires classification evidence.")
    top_hash = _file_digest(top_source)
    top = _read_csv(top_source)
    if not {"Feature", "Rank", "ImportanceValue", "IsTrueSHAP"}.issubset(top) or not _table_is_true_shap(top):
        return None
    if "FeatureRole" in global_rows:
        global_rows = global_rows.loc[global_rows["FeatureRole"].eq("BIOMARKER")]
    ids = top["Feature"].tolist()
    if (not ids or not top["Feature"].is_unique or ids != global_rows.index[:len(ids)].tolist()
            or not np.array_equal(top["Rank"], np.arange(1, len(ids) + 1))
            or not np.array_equal(top["ImportanceValue"], global_rows["ImportanceValue"].iloc[:len(ids)])):
        raise ValueError("Grouped SHAP requires the original global Top SHAP membership and order.")
    if _file_digest(top_source) != top_hash:
        raise ValueError("Global Top SHAP evidence changed after reading.")
    # The classifier writer caps the authoritative ranking; Final's global view displays up to 30.
    view = matrix.reindex(index=ids[:30], columns=scope["class_axis"])
    return view, record, top_hash


def _draw_grouped_shap(matrix, space, display_names, *, class_axis=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if class_axis is None:
        class_axis = matrix.attrs.get("class_axis", matrix.columns)
    classes, colors_by_class = _class_plot_order(matrix.columns, class_axis)
    names = [display_names.get(protein, protein) for protein in matrix.index]
    duplicates = {name for name in names if names.count(name) > 1}
    names = [f"{name} ({protein})" if name in duplicates else name
             for protein, name in zip(matrix.index, names, strict=True)]
    color = [colors_by_class[str(label)] for label in classes]
    labels = [textwrap.fill(str(label), 24) for label in classes]
    columns = min(4, len(classes))
    legend_rows = (len(classes) + columns - 1) // columns
    footer = 1.30 + max(legend_rows * .35, sum(max(label.count("\n") + 1 for label in labels[i:i + columns])
                                              for i in range(0, len(labels), columns)) * .22)
    height = max(5.5, len(names) * max(.39, .095 * len(classes)) + footer + .55)
    width = max(10.0, min(16.0, 7.0 + .074 * max(map(len, names))))
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=max(.17, min(.48, .07 + .07 * max(map(len, names)) / width)),
                        right=.98, bottom=footer / height, top=1 - .25 / height)
    ax.axvline(0, color="#374151", linewidth=.9)
    positions = np.arange(len(matrix))
    offsets = np.linspace(-.34, .34, len(classes)) if len(classes) > 1 else np.zeros(1)
    for index, (label, offset) in enumerate(zip(classes, offsets, strict=True)):
        values = matrix[label].to_numpy(dtype=float)
        available = np.isfinite(values)
        rows = positions + offset
        ax.hlines(rows[available], 0, values[available], colors=[color[index]], linewidth=1.15)
        ax.scatter(values[available], rows[available], color=[color[index]], s=18, zorder=3)
        if (~available).any():
            ax.scatter(np.full((~available).sum(), .985), rows[~available], marker="x", color=[color[index]],
                       s=16, transform=ax.get_yaxis_transform(), zorder=3)
    largest = np.max(np.abs(matrix.to_numpy()[np.isfinite(matrix.to_numpy())]), initial=0.)
    limit = 1.12 * largest if largest else .1
    ax.set(xlim=(-limit, limit), ylim=(len(positions) - .5, -.5),
           xlabel=f"Mean signed SHAP ({_SIGNED_SHAP_UNITS[space]})")
    ax.set_yticks(positions, names, fontsize=9)
    style_publication_axis(ax)
    handles = [Line2D([], [], marker="o", color=col, linestyle="none", label=label)
               for col, label in zip(color, labels, strict=True)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .38 / height), ncol=columns, frameon=False)
    if matrix.isna().any().any():
        fig.text(.5, .13 / height, "Crosses at the right edge: class contribution unavailable (not zero).", ha="center", fontsize=9)
    elif matrix.attrs.get("derived_decision_classes"):
        fig.text(.5, .13 / height, "First class: derived complementary decision attribution, not a separate explanation.",
                 ha="center", fontsize=9)
    return fig


def _export_grouped_shap(top_source, sources, display_names, *, output):
    try:
        resolved = _grouped_shap_evidence(top_source, sources)
    except (ValueError, EOFError, BadZipFile) as exc:
        warnings.warn(f"Grouped SHAP unavailable: {exc}", RuntimeWarning, stacklevel=2)
        return
    if resolved is None:
        return
    matrix, record, top_hash = resolved
    scope, binding = record["shap_output"], record["shap_evidence"]
    configure_publication_plots()
    import matplotlib.pyplot as plt

    output.parent.mkdir(parents=True, exist_ok=True)
    fig = _draw_grouped_shap(matrix, scope["output"], display_names, class_axis=scope["class_axis"])
    try:
        fig.savefig(output)
    finally:
        plt.close(fig)
    _figure_members(output, complete=True)
    record_figure_proteins(output, matrix.index)
    summary = output.with_suffix(".csv")
    try:
        pd.DataFrame([(rank, protein, name, matrix.at[protein, name])
                      for rank, protein in enumerate(matrix.index, 1) for name in matrix.columns],
                     columns=["GlobalRank", "Protein", "ClassName", "MeanSHAP"]).assign(
                         AttributionScale=scope["output"],
                         AttributionBasis=[
                             "unavailable" if pd.isna(matrix.at[protein, name])
                             else "derived_complementary_decision_attribution"
                             if name in matrix.attrs.get("derived_decision_classes", ()) else "computed"
                             for protein in matrix.index for name in matrix.columns
                         ],
                     ).to_csv(summary, index=False)
        sidecar = output.with_suffix(".figure-formats.json")
        declaration = json.loads(sidecar.read_text(encoding="utf-8"))
        declaration["grouped_shap_source"] = {
            "prefix": scope["prefix"], "model": scope["model"], "class_axis": scope["class_axis"],
            "output": scope["output"], "top_sha256": top_hash, "table_sha256": binding["table_sha256"],
            "cohort_sha256": binding["cohort"]["sha256"], "fit_sha256": binding["fitted_manifest"]["sha256"],
            "summary_sha256": _file_digest(summary),
            "derived_decision_classes": list(matrix.attrs.get("derived_decision_classes", ())),
        }
        sidecar.write_text(json.dumps(declaration) + "\n", encoding="utf-8")
    except OSError:
        summary.unlink(missing_ok=True)
        raise


def _recommendation_figure_rows(suggested: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    protein_column = "Protein" if "Protein" in suggested.columns else "Feature"
    top = suggested.head(20).copy()
    top[protein_column] = top[protein_column].astype(str)
    if top[protein_column].duplicated().any():
        raise ValueError("Duplicate protein identities in the Recommendation display.")
    return top, protein_column


def _plot_integrated_biomarkers(
    suggested: pd.DataFrame,
    signed_shap: pd.DataFrame,
    output: Path,
    task: str | None,
    consensus_available: bool,
    display_names: dict[str, str] | None = None,
) -> None:
    if suggested.empty:
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    top, protein_column = _recommendation_figure_rows(suggested)
    record_figure_proteins(output, top[protein_column])
    recommendation_column = next(
        (
            column
            for column in ("RecommendedBiomarkerScore", "ConfidenceScore")
            if column in top.columns
        ),
        None,
    )
    signed = pd.DataFrame()
    if not signed_shap.empty:
        signed = signed_shap.loc[signed_shap["Feature"].astype(str).isin(top[protein_column])].copy()
    display = top.iloc[::-1].reset_index(drop=True)
    proteins = display[protein_column].astype(str).tolist()
    protein_labels = [
        display_names.get(protein, protein) if display_names else protein
        for protein in proteins
    ]
    duplicate_labels = {label for label in protein_labels if protein_labels.count(label) > 1}
    protein_labels = [f"{label} ({protein})" if label in duplicate_labels else label
                      for protein, label in zip(proteins, protein_labels, strict=True)]
    positions = np.arange(len(display), dtype=float)
    widths = [1.80, 1.0, 1.0, 1.08]
    fig_height = max(7.2, 0.34 * len(display) + 2.6)
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16.0, fig_height),
        sharey=True,
        gridspec_kw={"width_ratios": widths, "wspace": 0.08},
    )
    axes = np.atleast_1d(axes)
    for axis in axes:
        for row in range(len(display)):
            if row % 2 == 0:
                axis.axhspan(row - 0.5, row + 0.5, color="#F6F7F9", zorder=0)
        axis.set_ylim(-0.65, len(display) - 0.35)

    importance_ax = axes[0]
    class_legend_rows = 0
    importance_ax.axvline(0.0, color="#1F2937", linewidth=0.9)
    importance_ax.set_xlabel(signed_shap.attrs.get("axis", "Mean signed SHAP"))
    if not signed.empty:
        pivot = signed.pivot(index="Feature", columns="ClassName", values="MeanSHAP")
        pivot = pivot.reindex(proteins)
        for y in positions[pivot.isna().all(axis=1)]:
            importance_ax.annotate("NA", (0., y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
        if task == "classification":
            class_labels, colors = _class_plot_order(pivot.columns, signed_shap.attrs.get("class_axis"))
        else:
            class_labels, display_labels = _class_labels_for_plot(pivot.columns)
            colors = dict.fromkeys(display_labels, "#4C78A8")
        offsets = np.linspace(-0.27, 0.27, len(class_labels)) if len(class_labels) > 1 else [0.]
        for class_index, class_label in enumerate(class_labels):
            display_label = str(class_label)
            values = pd.to_numeric(pivot[class_label], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values)
            if not valid.any():
                continue
            y = positions[valid] + offsets[class_index]
            importance_ax.hlines(
                y,
                0.0,
                values[valid],
                color=colors[display_label],
                linewidth=1.15,
                alpha=0.68,
                zorder=2,
            )
            importance_ax.scatter(
                values[valid],
                y,
                s=24,
                color=colors[display_label],
                edgecolor="white",
                linewidth=0.45,
                label=display_label,
                zorder=3,
            )
        handles, labels = importance_ax.get_legend_handles_labels()
        if task == "classification" and labels:
            class_legend_rows = (len(labels) + 3) // 4
            fig.legend(
                handles,
                labels,
                title=("Class (includes derived complementary decision attribution)"
                       if "DerivedComplementaryModelCount" in signed_shap else "Class"),
                frameon=False,
                fontsize=10,
                title_fontsize=10,
                markerscale=1.5,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.012),
                ncol=min(4, len(labels)),
            )
    else:
        importance_ax.text(0.5, 0.5, "Signed evidence unavailable", transform=importance_ax.transAxes,
                           ha="center", bbox={"facecolor": "white", "edgecolor": "none"})
    importance_ax.set_yticks(positions, labels=protein_labels)
    importance_ax.tick_params(axis="y", labelleft=True, labelsize=8.2, length=0)
    importance_ax.set_title("1  Feature importance", loc="left")
    style_publication_axis(importance_ax)

    stability_column = "StabilityScore" if "StabilityScore" in top.columns else "BiomarkerStabilityScore"
    stability_ax = axes[1]
    stability_values = pd.to_numeric(display.get(stability_column, pd.Series(np.nan, index=display.index)), errors="raise").to_numpy()
    available_stability = np.isfinite(stability_values)
    stability_ax.barh(positions[available_stability], stability_values[available_stability], color="#59A14F", height=0.56, zorder=2)
    for y, value in zip(positions, stability_values):
        if not np.isfinite(value):
            stability_ax.text(0, y, "Unavailable", va="center", fontsize=7.2)
            continue
        stability_ax.text(
            value,
            y,
            f"  {format_effect_value(value)}",
            va="center",
            ha="left",
            fontsize=7.2,
            color="#374151",
        )
    stability_ax.set_xlabel("Stability score")
    stability_ax.set_title("2  Reproducibility", loc="left")
    stability_ax.tick_params(axis="y", labelleft=False, length=0)
    style_publication_axis(stability_ax)

    consensus_ax = axes[2]
    scores = display.get("ConsensusScore", pd.Series(np.nan, index=display.index))
    consensus_values = pd.to_numeric(scores, errors="raise").to_numpy()
    finite_consensus = np.isfinite(consensus_values)
    consensus_ax.barh(positions[finite_consensus], consensus_values[finite_consensus], color="#F28E2B", height=0.56, zorder=2)
    for y, value in zip(positions, consensus_values):
        if not np.isfinite(value):
            consensus_ax.text(0, y, "Unavailable", va="center", fontsize=7.2)
            continue
        consensus_ax.text(
            value, y, f"  {format_effect_value(value)}",
            va="center", ha="left", fontsize=7.2, color="#374151",
        )
    consensus_ax.set_xlabel("Consensus score" if consensus_available or finite_consensus.any() else "No consensus score")
    consensus_ax.set_title("3  Consensus", loc="left")
    consensus_ax.tick_params(axis="y", labelleft=False, length=0)
    style_publication_axis(consensus_ax)

    recommendation_ax = axes[3]
    rank_lookup = {
        str(protein): rank
        for rank, protein in enumerate(top[protein_column].astype(str), start=1)
    }
    ranks = np.asarray([rank_lookup[protein] for protein in proteins], dtype=int)
    if recommendation_column is not None:
        recommendation_values = pd.to_numeric(display[recommendation_column], errors="raise").to_numpy()
        available_recommendation = np.isfinite(recommendation_values)
        recommendation_ax.barh(
            positions[available_recommendation],
            recommendation_values[available_recommendation],
            color="#B279A2",
            height=0.56,
            zorder=2,
        )
        for y, value, rank in zip(positions, recommendation_values, ranks):
            if not np.isfinite(value):
                recommendation_ax.text(0, y, "Unavailable", va="center", fontsize=7.2)
                continue
            recommendation_ax.text(
                value,
                y,
                f"  #{rank}  {format_effect_value(value)}",
                va="center",
                ha="left",
                fontsize=7.2,
                color="#374151",
            )
        recommendation_ax.set_xlabel(
            "Recommendation score"
            if recommendation_column == "RecommendedBiomarkerScore"
            else "Confidence score"
        )
    else:
        rank_values = len(display) + 1 - ranks
        recommendation_ax.scatter(
            rank_values,
            positions,
            s=28,
            color="#B279A2",
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
        for y, value, rank in zip(positions, rank_values, ranks):
            recommendation_ax.text(
                value,
                y,
                f"  #{rank}",
                va="center",
                ha="left",
                fontsize=7.2,
                color="#374151",
            )
        recommendation_ax.set_xlabel("Final recommendation rank")
    recommendation_ax.set_title("4  Final recommendation", loc="left")
    recommendation_ax.tick_params(axis="y", labelleft=False, length=0)
    style_publication_axis(recommendation_ax)

    for axis in axes:
        axis.margins(x=0.16)
        axis.grid(axis="y", visible=False)
    fig.suptitle("Suggested Biomarkers: Convergent Scientific Evidence", fontweight="bold", y=0.985)
    fig.text(
        0.5,
        0.955,
        "Model importance  \u2192  reproducibility  \u2192  cross-model support  \u2192  final recommendation",
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#374151",
    )
    fig.text(
        0.5,
        0.932,
        textwrap.fill(f"Top {len(display)} in Recommendation order. Missing markers indicate unavailable signed evidence."
                      + (f" Scope: {signed_shap.attrs['scope']}." if signed_shap.attrs.get("scope") else ""), 132),
        ha="center",
        va="top",
        fontsize=8.4,
        color="#4B5563",
    )
    bottom = max(0.075, (0.95 + 0.23 * class_legend_rows) / fig_height) if class_legend_rows else 0.075
    fig.subplots_adjust(left=0.11, right=0.988, bottom=bottom, top=0.87, wspace=0.08)
    try:
        fig.savefig(output)
    finally:
        plt.close(fig)
    _figure_members(output, complete=True)


def _plot_suggested_biomarker_explanation(
    suggested: pd.DataFrame,
    output: Path,
    display_names: dict[str, str],
    consensus_available: bool,
) -> None:
    if suggested.empty:
        return
    configure_publication_plots()
    import matplotlib.pyplot as plt

    protein_column = "Protein" if "Protein" in suggested.columns else "Feature"
    score_column = next(
        (
            column
            for column in ("RecommendedBiomarkerScore", "ConfidenceScore")
            if column in suggested.columns
        ),
        None,
    )
    top = suggested.head(min(3, len(suggested))).copy()
    record_figure_proteins(output, top[protein_column])
    names = [
        display_names.get(str(protein), str(protein))
        for protein in top[protein_column].astype(str)
    ]
    score_text = ""
    if score_column is not None:
        scores = pd.to_numeric(top[score_column], errors="coerce").dropna()
        if not scores.empty:
            score_text = (
                f" Their existing recommendation scores span "
                f"{format_effect_value(float(scores.min()))}–{format_effect_value(float(scores.max()))}."
            )
    attribution = "SHAP importance" if _table_is_true_shap(suggested) else "model-specific attribution or importance"
    evidence = f"{attribution}, validation stability, and cross-model consensus" if consensus_available else f"{attribution} and validation stability"
    conclusion = (
        f"{', '.join(names)} rank highest in the production recommendation output because they combine {evidence}.{score_text} "
        "This convergent predictive evidence prioritizes these proteins for targeted experimental validation; it does not by itself establish causal or clinical utility."
    )
    fig = plt.figure(figsize=(12.8, 2.8))
    single_model = "AnalysisMode" in suggested and suggested["AnalysisMode"].eq("single_model").all()
    if single_model and consensus_available:
        raise ValueError("Single-model Recommendation cannot include cross-model Consensus.")
    fig.text(0.05, 0.79, recommendation_score_mathtext(single_model=single_model), fontsize=18, fontweight="bold")
    fig.text(
        0.05,
        0.55,
        recommendation_score_definition(single_model=single_model),
        fontsize=9.2,
        color="#374151",
        wrap=True,
    )
    fig.text(
        0.05,
        0.29,
        conclusion,
        fontsize=10.0,
        color="#1F2937",
        wrap=True,
    )
    fig.text(
        0.05,
        0.08,
        "The equation and weights are generated from the same constants used by the production recommendation calculation.",
        fontsize=8.3,
        color="#6B7280",
    )
    fig.savefig(output)
    plt.close(fig)
    _figure_members(output, complete=True)


def _shap_run_owners(stem, location, task):
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

    accepted = set().union(*map(_model_aliases_for_report, supported_models(task)))
    aliases = accepted if location.name == f"{task}_shap" else _model_aliases_for_report(location.name) & accepted
    # A short alias may also be the tail of a longer alias under another run.
    return {stem[:i] for i, char in enumerate(stem)
            if char == "_" and i and i + 1 < len(stem) and stem[i + 1].isalnum()
            and _normalize_model_name(stem[i + 1:]) in aliases}


def _shap_owner_matches(location, stem, prefix):
    if location.name not in {"classification_shap", "regression_shap"}:
        return True
    options = _shap_run_owners(stem, location, location.name.removesuffix("_shap"))
    if len(options) <= 1:
        return prefix in options
    root = location.parent
    known = _annotation_run_owners(root, _localized_annotation_paths(root, ("classification", "regression")))
    return options & (known | {prefix}) == {prefix}


def _localized_annotation_paths(run_root: Path, tasks: tuple[str, ...]):

    for tag in ("ppi_network", "ppi_expanded_network"):
        suffix = f"_{tag}_nodes.csv"
        for path in (run_root / "ppi").glob(f"*{suffix}"):
            owner = path.name.removesuffix(suffix)
            if owner and path.is_file():
                yield {owner}, path
    for task in tasks:
        directory = run_root / f"{task}_shap"
        for location in (directory, *(path for path in directory.glob("*/") if path.is_dir())):
            for suffix in ("_shap_annotations.csv", "_per_class_shap.csv", "_top_shap_biomarkers.csv", "_shap_values.csv"):
                for path in location.glob(f"*{suffix}"):
                    owners = _shap_run_owners(path.name.removesuffix(suffix), location, task)
                    if owners and path.is_file():
                        yield owners, path


def _annotation_run_owners(run_root: Path, entries) -> set[str]:
    suffix = "_workflow_manifest.csv"
    owners = {path.name.removesuffix(suffix) for path in (run_root / "workflow").glob(f"*{suffix}")
              if path.is_file() and path.name != suffix}
    owners.update(next(iter(options)) for options, _ in entries if len(options) == 1)
    return owners


def _localized_annotation_prefix(run_root: Path, prefix: str | None) -> str | None:
    if prefix:
        return prefix
    entries = list(_localized_annotation_paths(run_root, ("classification", "regression")))
    owners = _annotation_run_owners(run_root, entries)
    if len(owners) != 1:
        return None
    owner = next(iter(owners))
    return owner if all(owner in options for options, _ in entries) else None


def _validate_report_shap_fit(run_root, prefix, task, model, aliases, bindings, *, requires_binding=True):
    from engines.report.Step5_PDF_summary_analysis import _normalize_model_name

    root = run_root / task
    status = root / f"{prefix}_model_execution_status.csv"
    current = None
    if status.is_file():
        records = _read_csv(status)
        if {"Model", "FinalFitStatus"}.issubset(records):
            rows = records.loc[records["Model"].astype(str).map(_normalize_model_name).isin(aliases)]
            if not rows.empty:
                if len(rows) != 1 or rows.iloc[0]["FinalFitStatus"] != "available":
                    raise ValueError(f"{model}: no unique available fitted model in {status}.")
                current = rows.iloc[0]
                if current.get("Task", task) != task or current["Model"] not in supported_models(task):
                    raise ValueError(f"{model}: conflicting fitted-model identity in {status}.")

    if current is not None:
        from core.workflow_tasks import _classification_model_keys, _model_completion_files, _regression_model_keys

        public = current["Model"]
        keys = _classification_model_keys if task == "classification" else _regression_model_keys
        key = keys([public])[0]
        path = root / public / _model_completion_files(prefix, task, public, key)[0]
        if not path.is_file():
            raise ValueError(f"{model}: missing declared fitted-model manifest: {path}")
        from core.shap_plotting import _shap_fit_manifest

        live = _shap_fit_manifest(path, {"task": task, "model": key})
        if current.get("InputSHA256") and current["InputSHA256"] != live.get("input_sha256"):
            raise ValueError(f"{model}: SHAP fitted source contradicts the current input dataset.")
        if requires_binding and not bindings:
            raise ValueError(f"{model}: missing SHAP binding to the declared current fitted-model manifest.")
        if any(binding != live for binding in bindings):
            raise ValueError(f"{model}: SHAP evidence no longer matches the current fitted-model manifest.")
        return live

    for binding in bindings:
        # The isolated model publisher declares its own directory. Old flat
        # exports cannot override this generation, even under the same prefix.
        name = binding["name"]  # verified against the localized manifest
        # An independently verified archive need not have a live fit tree.
        paths = [p / name for p in (root, *root.glob("*/"))
                 if (p == root or _normalize_model_name(p.name) in aliases)
                 and ((p / name).exists() or (p / name).is_symlink())]
        if any(not path.is_file() or _file_digest(path) != binding["sha256"] for path in paths):
            raise ValueError(f"{model}: SHAP evidence no longer matches the current fitted-model manifest.")


def _shap_blocked(rejected, model, component):
    from core.overall_benchmark import _model_identity

    identity = _model_identity(model)
    return identity in rejected or (identity, component) in rejected


def _validate_report_shap_model(run_root, prefix, task, model, locations, *, verified=None, directional_sources=None):
    """Common sources are model-wide; derived artifacts fail independently."""
    from core.shap_plotting import (
        published_shap_source, read_beeswarm_evidence, read_shap_device_record,
        require_shap_device_binding, require_shap_device_table,
    )
    from engines.reliability.biomarker_reliability import _read_final_importance, _standardize_global_importance
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report

    aliases = _model_aliases_for_report(model)
    issues = {}
    class_errors = []
    bindings = []
    class_hashes = set()
    guard = read_shap_device_record(run_root / f"{task}_shap", prefix, model)

    def table_source(suffix):
        if guard is not None and suffix == "_shap_values.csv":
            paths = []
            for location in locations:
                _source_file(location, prefix, (suffix,), model=model, table_candidates=paths)
            return paths
        paths = [_source_file(location, prefix, (suffix,), model=model) for location in locations]
        paths = [p for p in paths if p is not None]
        if len(paths) > 1 and len({_file_digest(p) for p in paths}) > 1:
            raise ValueError(f"Conflicting SHAP tables: {paths}")
        return paths

    globals_ = table_source("_shap_values.csv")
    requires_binding = False
    for location in locations:
        for suffix in (() if guard is not None else ("_shap_cohort_evidence.npz", "_shap_cohort_evidence.json")):
            cohort = _source_file(location, prefix, (suffix,), model=model)
            if cohort and cohort.with_name(cohort.name.removesuffix(suffix) + "_shap_values.csv") not in globals_:
                raise ValueError(f"Missing scientific SHAP table for {cohort}.")
    validated = []
    rejected_globals = []
    for path in globals_:
        records = []
        local_class_errors = []
        try:
            importance = _read_final_importance(path, model, task, class_errors=local_class_errors,
                                               source_records=records, run_prefix=prefix, device_record=guard)
            evidence = records[0].get("shap_evidence", {}) if records else {}
            require_shap_device_table(guard, evidence, path)
        except ValueError as exc:
            rejected_globals.append((path, exc))
            continue
        validated.append((importance, records, local_class_errors, path))
    if guard is not None:
        if not validated:
            issues["global"] = (str(rejected_globals[0][1]) if rejected_globals else
                                "No verified scientific SHAP table available for this fitted device declaration.")
        elif rejected_globals:
            for path, exc in rejected_globals:
                warnings.warn(f"Rejected previous SHAP evidence {path}: {exc}", RuntimeWarning, stacklevel=2)
        globals_ = [entry[3] for entry in validated]
        rejected_globals = []
        if len(globals_) > 1 and len({_file_digest(path) for path in globals_}) > 1:
            raise ValueError(f"Conflicting verified SHAP tables: {globals_}")
    if len(globals_) > 1:
        declared_fit = _validate_report_shap_fit(run_root, prefix, task, model, aliases, [], requires_binding=False)
        if declared_fit is not None:
            matching = [entry for entry in validated if any(
                record.get("shap_evidence", {}).get("fitted_manifest") == declared_fit for record in entry[1])]
            if matching:
                for path, exc in rejected_globals:
                    warnings.warn(f"Ignored invalid SHAP declaration on byte-identical table {path}: {exc}",
                                  RuntimeWarning, stacklevel=2)
                validated = matching
                rejected_globals = []
    if rejected_globals:
        raise rejected_globals[0][1]
    for importance, records, local_class_errors, _ in validated:
        class_errors.extend(local_class_errors)
        requires_binding |= bool(importance["IsTrueSHAP"].any())
        for record in records:
            source = record.get("shap_evidence", {})
            output = record.get("shap_output")
            requires_binding |= bool(output)
            if source.get("fitted_manifest") is not None:
                bindings.append(source["fitted_manifest"])
            if ((source.get("fitted_manifest") is not None or guard is not None)
                    and output and output.get("evidence_scope") == "complete_explanation_cohort"
                    and task == "classification" and isinstance(source.get("per_class_sha256"), str)):
                class_hashes.add(source["per_class_sha256"])
    derived_tables = set()
    try:
        if class_errors:
            raise ValueError("; ".join(class_errors))
        for path in table_source("_per_class_shap.csv"):
            if guard is not None and not class_hashes:
                raise ValueError(f"Per-class SHAP lacks a verified explanation cohort: {path}")
            derived_tables.add("class")
            table = _report_per_class_shap_table(path)
            _validate_supplied_identity(table, model, task, context=str(path))
            if class_hashes and _file_digest(path) not in class_hashes:
                raise ValueError(f"Per-class SHAP table does not match the verified cohort: {path}")
    except (ValueError, OSError) as exc:
        issues["class"] = str(exc)

    try:
        for path in table_source("_top_shap_biomarkers.csv"):
            if guard is not None and not globals_:
                raise ValueError(f"Top SHAP lacks verified global attribution: {path}")
            derived_tables.add("top")
            top = _read_csv(path)
            _validate_supplied_identity(top, model, task, context=str(path))
            if "ImportanceValue" in top:
                _standardize_global_importance(top, model, task)
            if globals_ and not top.empty and {"Feature", "ImportanceValue", "Rank", "Model", "Task"}.issubset(top):
                full = _read_csv(globals_[0])
                if {"Feature", "ImportanceValue"}.issubset(full):
                    if "FeatureRole" in full:
                        full = full.loc[full["FeatureRole"].eq("BIOMARKER")]
                    expected = full.head(len(top)).reset_index(drop=True)
                    fields = ["Feature", "FeatureRole", "IsTrueSHAP", "ImportanceType", "AttributionScale"]
                    if (not np.array_equal(top["Rank"], np.arange(1, len(top) + 1))
                            or any(not expected[key].equals(top[key]) for key in fields if key in expected and key in top)
                            or not np.array_equal(expected["ImportanceValue"].to_numpy(dtype=float),
                                                  top["ImportanceValue"].to_numpy(dtype=float))):
                        raise ValueError(f"Top SHAP table does not match its current global scientific source: {path}")
    except (ValueError, OSError) as exc:
        issues["top"] = str(exc)

    figure = figure_binding = figure_table_digest = None
    try:
        model_dir = run_root / f"{task}_shap" / model
        figure = _model_shap_source(model_dir, prefix, ("_shap_summary_beeswarm.png",))
        display = _beeswarm_display_source(model_dir, prefix, figure)
        if display is not None and figure is None:
            raise ValueError(f"Missing official SHAP figure for display evidence {display}.")
        if figure is not None:
            declaration = figure.with_suffix(".figure-formats.json")
            record = json.loads(declaration.read_text(encoding="utf-8")) if declaration.is_file() else {}
            if not isinstance(record, dict):
                raise ValueError(f"Invalid SHAP display declaration: {declaration}")
            if "shap_evidence" in record:
                source = record["shap_evidence"]
                if not isinstance(source, dict):
                    raise ValueError(f"Invalid SHAP display binding: {declaration}")
                figure_binding = source.get("fitted_manifest")
                figure_table_digest = source.get("table_sha256")
            elif display is not None:
                read_beeswarm_evidence(display, figure)
            if any(p.with_name(p.name.removesuffix("_shap_values.csv") + "_shap_cohort_evidence.json").is_file()
                   for p in globals_):
                raise ValueError(f"Unexpected SHAP figure beside scientific-only cohort: {figure}")
    except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
        issues["beeswarm"] = str(exc)
    if globals_ or derived_tables or figure is not None:
        current = _validate_report_shap_fit(run_root, prefix, task, model, aliases, bindings,
                                            requires_binding=requires_binding)
        if current is not None:
            for component in derived_tables:
                if (component == "class" and not class_hashes) or (component == "top" and not globals_):
                    issues.setdefault(component, "Missing SHAP binding for this table's declared current fit.")
        if figure is not None and "beeswarm" not in issues:
            try:
                require_shap_device_binding(guard, figure_binding, figure, table_digest=figure_table_digest)
            except ValueError as exc:
                issues["beeswarm"] = str(exc)
            if current is not None and figure_binding != current:
                issues["beeswarm"] = f"SHAP figure lacks its current fitted-source binding: {figure}"
            elif current is None and figure_binding is not None and figure_binding not in bindings:
                try:
                    _validate_report_shap_fit(run_root, prefix, task, model, aliases, [figure_binding])
                except (ValueError, OSError) as exc:
                    issues["beeswarm"] = str(exc)
        if verified is not None:
            if globals_:
                verified.add("global")
            if figure is not None and "beeswarm" not in issues:
                verified.add("beeswarm")
        if directional_sources is not None and "global" not in issues:
            for _, records, _, path in validated:
                for record in records:
                    binding = record.get("shap_evidence", {})
                    if (isinstance(binding, dict) and binding.get("fitted_manifest") and "cohort" in binding
                            and (current is None or binding["fitted_manifest"] == current)):
                        directional_sources.append((published_shap_source(path), record))
    return issues


def _device_shap_reuse_available(outdir, prefix, task, model, key, *, task_seed, top_n, native_background):
    from core.shap_plotting import require_shap_task_reuse
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

    aliases = _model_aliases_for_report(model)
    locations = [outdir, *(p for p in outdir.glob("*/") if _normalize_model_name(p.name) in aliases)]
    verified = set()
    sources = []
    try:
        issues = _validate_report_shap_model(outdir.parent, prefix, task, model, locations, verified=verified,
                                             directional_sources=sources)
        if issues or "global" not in verified or not sources:
            raise ValueError(f"No verified current scientific SHAP cohort: {issues}")
        manifest_key = "vae_reg" if key == "VAE_MLP_reg" else key
        for table, _ in sources:
            require_shap_task_reuse(table, outdir / f"{prefix}_{manifest_key}_manifest.json",
                                    task=task, model=key, prefix=prefix, task_seed=task_seed,
                                    native_background=native_background, top_n=top_n)
    except (ValueError, OSError, RuntimeError, EOFError, BadZipFile, KeyError) as exc:
        warnings.warn(f"{model}: rejected prior SHAP evidence: {exc}", RuntimeWarning, stacklevel=2)
        return False
    return True


def _rejected_report_shap_models(run_root, prefix, task, *, model=None, strict_display=False, directional_sources=None):
    """Isolate invalid current SHAP by identity, without requiring Consensus."""
    from core.overall_benchmark import _model_identity
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

    root = run_root / f"{task}_shap"
    directories = list(root.glob("*/"))
    result = set()
    for candidate in supported_models(task) if model is None else (model,):
        aliases = _model_aliases_for_report(candidate)
        locations = [root, *(p for p in directories if _normalize_model_name(p.name) in aliases)]
        try:
            directional = [] if directional_sources is not None else None
            issues = _validate_report_shap_model(run_root, prefix, task, candidate, locations,
                                                directional_sources=directional)
            if directional:
                directional_sources[_model_identity(candidate)] = directional
            for component, reason in issues.items():
                if strict_display and component in {"beeswarm", "class"}:
                    raise ValueError(reason)
                result.add((_model_identity(candidate), component))
                warnings.warn(f"{prefix}/{task}/{candidate}: rejected SHAP {component}: {reason}",
                              RuntimeWarning, stacklevel=2)
        except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
            if strict_display:
                raise
            result.add(_model_identity(candidate))
            warnings.warn(f"{prefix}/{task}/{candidate}: SHAP report evidence rejected: {exc}", RuntimeWarning, stacklevel=2)
    return result


def _device_derived_shap_exclusions(root, prefix, task=None, *, rejected_shap=None):
    """Identify cached aggregates that declare dependence on now-rejected final SHAP."""
    from core.overall_benchmark import _model_identity
    from core.shap_plotting import shap_device_record_path

    invalid = set()
    for current in (task,) if task else ("classification", "regression"):
        shap_root = root / f"{current}_shap"
        for model in supported_models(current):
            if not shap_device_record_path(shap_root, prefix, model).is_file():
                continue
            rejected = rejected_shap
            if rejected is None:
                rejected = _rejected_report_shap_models(root, prefix, current, model=model)
            if _shap_blocked(rejected, model, "global"):
                invalid.add(_model_identity(model))
    if not invalid:
        return set(), invalid
    directory = root / "biomarker_reliability"
    def evidence(name):
        return _read_csv(_source_file(directory, prefix, (f"_{name}.csv",), exact_run=True))

    candidates = evidence("consensus_candidate_model_metrics")
    consensus = ({"Model", "ConsensusAttributionSource"}.issubset(candidates)
                 and (candidates["Model"].map(_model_identity).isin(invalid) & candidates["ConsensusAttributionSource"].isin(
                      {"final_model_attribution", "mixed_model_attribution"})).any())
    recommendation = evidence("model_attribution_evidence")
    used_final = False
    if {"Model", "AttributionSource"}.issubset(recommendation):
        ranking = evidence("recommended_biomarkers")
        contributors = {_model_identity(model) for row in ranking.get("ContributingModels", ()) if pd.notna(row)
                        for model in str(row).split(";") if model}
        affected = invalid & contributors if contributors else invalid
        final = recommendation["AttributionSource"].eq("final_fallback")
        if "HasPositiveFinalTrueSHAPEvidence" in recommendation:
            final |= recommendation["HasPositiveFinalTrueSHAPEvidence"].eq(True).fillna(False)
        used_final = (recommendation["Model"].map(_model_identity).isin(affected) & final).any()
    excluded = {"consensus", "recommendation"} if consensus else {"recommendation"} if used_final else set()
    return excluded, invalid


def _localized_annotation_evidence(run_root: Path, prefix: str | None, species: int, *, rejected_shap=None) -> pd.DataFrame:
    prefix = _localized_annotation_prefix(run_root, prefix)
    if prefix is None:
        return pd.DataFrame()
    manifest_path = run_root / "workflow" / f"{prefix}_workflow_manifest.csv"
    manifest = _read_csv(manifest_path if manifest_path.is_file() else None)
    tasks = ("classification", "regression")
    if {"RecordType", "Name", "Value"}.issubset(manifest):
        declared = manifest.loc[manifest["RecordType"].eq("Parameter") & manifest["Name"].eq("Task"), "Value"]
        if not declared.empty:
            if len(declared) != 1 or declared.iloc[0] not in tasks:
                raise ValueError(f"Conflicting annotation task in {manifest_path}.")
            tasks = (declared.iloc[0],)
    entries = list(_localized_annotation_paths(run_root, ("classification", "regression")))
    owners = _annotation_run_owners(run_root, entries) | {prefix}
    if rejected_shap is None:
        rejected_shap = set().union(*(_rejected_report_shap_models(run_root, prefix, task) for task in tasks))
    tables = []
    for options, path in entries:
        if (options & owners) != {prefix}:
            continue
        if path.parent != run_root / "ppi" and not any(
                run_root / f"{task}_shap" in path.parents for task in tasks):
            continue
        if path.parent != run_root / "ppi" and _rejected_shap_table(path, prefix, rejected_shap):
            continue
        try:
            annotation = _read_csv(path)
        except ValueError as exc:
            if not path.name.endswith("_shap_values.csv"):
                raise
            # These are optional annotations mined from a scientific table.
            # Its consumer separately rejects the invalid attribution.
            warnings.warn(str(exc), RuntimeWarning, stacklevel=2)
            continue
        table = annotation_rows_for_species(annotation, species)
        if "Protein" not in table and "Feature" in table:
            table = table.rename(columns={"Feature": "Protein"})
        if not table.empty and "Protein" in table:
            table = table.copy()
            if "AnnotationSource" not in table:
                table["AnnotationSource"] = path.name
            tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _rejected_shap_table(path, prefix, rejected):
    kind = ("class" if path.name.endswith("_per_class_shap.csv") else
            "top" if path.name.endswith("_top_shap_biomarkers.csv") else "global")
    return _shap_blocked(rejected, _shap_annotation_model(path, prefix), kind)


def _shap_annotation_model(path, prefix):
    for suffix in ("_shap_annotations.csv", "_per_class_shap.csv", "_top_shap_biomarkers.csv", "_shap_values.csv"):
        if path.name.endswith(suffix):
            return path.name.removeprefix(prefix + "_").removesuffix(suffix)
    return path.parent.name


def _publication_display_names(
    run_root: Path,
    proteins,
    *,
    prefix: str | None = None,
    offline: bool,
    evidence: dict | None = None,
    include_all_localized: bool = False,
    inline_annotations: pd.DataFrame | None = None,
    rejected_shap=None,
    annotation_species: int | None = None,
    online_proteins=None,
) -> dict[str, str]:
    prefix = _localized_annotation_prefix(run_root, prefix)
    ppi = run_root / "ppi"
    species = annotation_species if annotation_species is not None else publication_annotation_species(
        _read_csv(_source_file(run_root / "workflow", prefix, ("workflow_manifest.csv",), exact_run=True)) if prefix else pd.DataFrame(),
        _read_csv(_source_file(ppi, prefix, ("ppi_report.csv",), exact_run=True)) if prefix else pd.DataFrame(),
    )
    localized = _localized_annotation_evidence(run_root, prefix, species, rejected_shap=rejected_shap) if prefix else pd.DataFrame()
    if inline_annotations is not None:
        localized = pd.concat([localized, annotation_rows_for_species(inline_annotations, species)], ignore_index=True)
    if include_all_localized and "Protein" in localized:
        proteins = [*proteins, *localized["Protein"].dropna()]
    return publication_gene_symbol_map(
        proteins,
        species=species,
        annotations=localized,
        offline=offline,
        evidence=evidence,
        display_scope=(run_root.resolve(), prefix) if prefix else None,
        finalize_display=include_all_localized,
        **({"online_proteins": online_proteins} if online_proteins is not None else {}),
    )


def _export_shap_summary(
    run_root: Path,
    final_root: Path,
    prefix: str,
    task: str | None,
    display_names: dict[str, str],
    *,
    rejected_shap=(),
    excluded_derived=(),
    directional_sources=None,
) -> None:
    target = final_root / "SHAP"
    target.mkdir(parents=True, exist_ok=True)
    reliability = run_root / "biomarker_reliability"
    analysis_path = (_source_file(reliability, prefix, ("_consensus_biomarker_summary.csv",), exact_run=True)
                     if "consensus" not in excluded_derived else None)
    analysis = read_biomarker_analysis(_read_csv(analysis_path))
    if task is not None and "consensus" not in excluded_derived:
        candidates = _source_file(reliability, prefix, ("_consensus_candidate_model_metrics.csv",
                                                        "_consensus_model_candidates.csv"), exact_run=True)
        if candidates:
            benchmark = run_root / "overall_benchmark"
            ranking = (_read_csv(_source_file(benchmark, prefix, (f"{task}_model_ranking.csv",), exact_run=True))
                       if _benchmark_has_ranking(benchmark, prefix, task) else pd.DataFrame())
            if "Rank" in ranking:
                ranking = ranking.sort_values("Rank", kind="stable")
            _optional_publication_figure(_plot_consensus_selection, target / "Consensus_Selection.png",
                                         _read_csv(candidates), task, analysis=analysis,
                                         benchmark_order=ranking.get("Model", ()))
    shap_dir = (_best_model_shap_dir(run_root, prefix, task, selected_model=analysis[1][0])
                if task is not None and analysis is not None and analysis[0] == "single_model"
                else _best_model_shap_dir(run_root, prefix, task) if task is not None else None)
    from core.overall_benchmark import _model_identity

    if shap_dir is not None and _model_identity(shap_dir.name) in rejected_shap:
        shap_dir = None
    sources = ((directional_sources or {}).get(_model_identity(shap_dir.name), ()) if shap_dir else ())
    signed = (_classification_signed_shap(shap_dir, prefix, directional_sources=sources)
              if task == "classification" and shap_dir and not _shap_blocked(rejected_shap, shap_dir.name, "class")
              else pd.DataFrame())

    if task == "classification" and not signed.empty:
        signed.to_csv(target / "Top_SHAP_Biomarkers.csv", index=False)
        _plot_top_shap(signed, target / "Top_SHAP_Biomarkers.png", task, display_names)
    elif task is not None:
        top_source = (_model_shap_source(shap_dir, prefix, ("_top_shap_biomarkers.csv",))
                      if shap_dir and not _shap_blocked(rejected_shap, shap_dir.name, "top") else None)
        top = _top_biomarker_rows(top_source)
        if not top.empty:
            stem = "Top_SHAP_Biomarkers" if _table_is_true_shap(top) else "Top_Biomarker_Importance"
            top.to_csv(target / f"{stem}.csv", index=False)
            _plot_top_shap(top, target / f"{stem}.png", task, display_names)

    stability_source = _source_file(reliability, prefix, ("_biomarker_frequency.csv",), exact_run=True)
    _export(stability_source, target / "Stability.csv")
    stability_table = _read_csv(stability_source)
    _plot_publication_biomarker_bars(
        stability_table,
        "BiomarkerStabilityScore",
        target / "Stability.png",
        display_names,
        title="Cross-model Biomarker Frequency",
        subtitle="Top biomarkers ranked by outer-fold stability score across all executed models.",
        x_label="Biomarker stability score",
    )
    consensus_csv = (_source_file(reliability, prefix, ("_consensus_biomarkers.csv",), exact_run=True)
                     if "consensus" not in excluded_derived else None)
    consensus_table = _read_csv(consensus_csv)
    consensus_available = (not consensus_table.empty if analysis is None else
                           analysis[0] == "multi_model" and consensus_table["ConsensusScore"].notna().any())
    if analysis is not None:
        mode, models, _ = analysis
        _export(analysis_path, target / "Biomarker_Analysis_Availability.csv")
        if mode == "single_model":
            _export(consensus_csv, target / "Selected_Model_Importance.csv")
            stability = _source_file(reliability, prefix, ("_consensus_selected_model_stability.csv",), exact_run=True)
            selected_stability = _read_csv(stability)
            if stability is None or "Model" not in selected_stability or not selected_stability["Model"].eq(models[0]).all():
                raise ValueError("Missing or incorrect selected-model Stability evidence.")
            _export(stability, target / "Selected_Model_Stability.csv")
            _plot_publication_biomarker_bars(
                selected_stability, "StabilityScore", target / "Selected_Model_Stability.png", display_names,
                title=f"Biomarker Stability: {models[0]}", subtitle="Valid biomarker folds of the selected model.",
                x_label="Biomarker stability score",
            )
    if consensus_available and _export(consensus_csv, target / "Consensus.csv"):
        _plot_publication_biomarker_bars(
            consensus_table,
            "ConsensusScore",
            target / "Consensus.png",
            display_names,
            title="Consensus Biomarker Ranking",
            subtitle="Support across evaluated selections; importance and rank use available numerical evidence.",
            x_label="Consensus score",
            annotation_columns=("NumberSupportingModels", "SupportFrequency"),
            larger_labels=True,
        )
        _plot_publication_biomarker_bars(
            consensus_table,
            "SupportFrequency",
            target / "Consensus_Support.png",
            display_names,
            title="Consensus Support Frequency",
            subtitle="Proportional support among models with evaluated feature selections.",
            x_label="Supporting models (proportion)",
            larger_labels=True,
        )

    suggested_source = (_source_file(reliability, prefix, ("_recommended_biomarkers.csv",), exact_run=True)
                        if "recommendation" not in excluded_derived else None)
    evidence = _read_csv(suggested_source)
    if analysis is not None and not evidence.empty:
        if ("AnalysisMode" not in evidence or not evidence["AnalysisMode"].eq(analysis[0]).all()
                or (analysis[0] == "single_model" and evidence["ConsensusScore"].notna().any())):
            raise ValueError("Recommendation does not match the canonical biomarker analysis mode.")
    importance_column = _recommendation_importance_column(evidence)
    suggested = _recommendation_display_rows(evidence, importance_column) if importance_column else evidence.iloc[0:0]
    if not evidence.empty:
        evidence.to_csv(target / "Suggested_Biomarkers.csv", index=False)
        if "RecommendedBiomarkerScore" in evidence:
            scores = pd.to_numeric(evidence["RecommendedBiomarkerScore"], errors="raise")
            if np.isinf(scores.to_numpy(dtype=float)).any():
                raise ValueError("Non-finite recommendation score in publication evidence.")
            ranking = evidence.loc[scores.notna()]
            ranking.to_csv(target / "Integrated_Biomarker_Ranking.csv", index=False)
    if not suggested.empty:
        target.mkdir(parents=True, exist_ok=True)
        summary = pd.DataFrame(
            [
                {"Metric": "Task", "Value": task or "Unknown (no task provenance)"},
                {"Metric": "Suggested Biomarkers", "Value": int(len(suggested))},
                {"Metric": "Top Suggested Biomarker", "Value": str(suggested.iloc[0].get("Protein", suggested.iloc[0].get("Feature", "")))},
                {"Metric": "Consensus Available", "Value": consensus_available},
                {"Metric": "Recommendation Source", "Value": "Existing BiomarkerML recommended_biomarkers output"},
            ]
        )
        summary.to_csv(target / "Integrated_Biomarker_Summary.csv", index=False)
        directional = _recommendation_directional_shap(task, analysis, directional_sources or {})
        if not directional.empty:
            top, lock_column = _recommendation_figure_rows(suggested)
            locked = top[[lock_column]].rename(columns={lock_column: "Protein"})
            locked["RecommendationRank"] = np.arange(1, len(locked) + 1)
            directional_csv = directional.rename(columns={"Feature": "Protein", "MeanSHAP": "SignedDisplayValue"})
            locked.merge(directional_csv, on="Protein", how="left", sort=False).assign(
                Axis=directional.attrs["axis"], CompatibleModelScope=directional.attrs["scope"],
            ).to_csv(target / "Suggested_Biomarker_Directional_Display.csv", index=False)
        _optional_publication_figure(
            _plot_integrated_biomarkers, target / "Suggested_Biomarkers.png",
            suggested,
            directional,
            task=task,
            consensus_available=consensus_available,
            display_names=display_names,
        )
        _optional_publication_figure(
            _plot_suggested_biomarker_explanation, target / "Suggested_Biomarkers_Explanation.png",
            suggested,
            display_names=display_names,
            consensus_available=consensus_available,
        )


_PPI_ANNOTATION_FIELDS = ("GeneSymbol", "ProteinName", "UniProtID", "VerifiedSecondaryAccession", "EntrezID",
                          "GOAnnotations", "GOBiologicalProcess", "GOMolecularFunction", "GOCellularComponent",
                          "AnnotationSource")


def _read_ppi_publication_nodes(path):
    from core.data_contracts import read_identity_csv

    text = ("Protein", "DisplayLabel", "STRINGID", "STRINGPreferredName", "ConnectedSeedProtein",
            *_PPI_ANNOTATION_FIELDS)
    return read_identity_csv(path, text, float_precision="round_trip")


def _ppi_publication_rows(table, display_names, annotation_table):
    from engines.ppi.protein_network import _clean_annotation_text, _union_annotation_terms

    rows = table.copy()
    if "Protein" not in rows or rows.empty:
        return rows
    old = rows.get("DisplayLabel", rows["Protein"])
    rows["DisplayLabel"] = [display_names.get(protein, original) for protein, original in zip(rows["Protein"], old)]
    if annotation_table is not None and not annotation_table.empty:
        verified = annotation_table.set_index("Protein", drop=True)
        for field in _PPI_ANNOTATION_FIELDS:
            if field not in verified:
                continue
            incoming = rows["Protein"].map(verified[field]).map(_clean_annotation_text)
            current = rows.get(field, pd.Series("", index=rows.index))
            if field.startswith("GO") or field == "AnnotationSource":
                rows[field] = [_union_annotation_terms(pair) for pair in zip(current, incoming)]
            else:
                rows[field] = incoming.where(incoming.ne(""), current)
    return rows


def _read_ppi_network_geometry(path, figure, proteins, edges, *, current=False):
    from engines.ppi.protein_network import validate_ppi_geometry_summary

    if not {"Source", "Target"}.issubset(edges) or edges[["Source", "Target"]].isna().any().any():
        raise ValueError(f"Missing PPI edge endpoint identity for renderer geometry: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    source_name = path.name.removesuffix(".geometry.json") + ".png"
    pairs = sorted(sorted(pair) for pair in zip(edges["Source"], edges["Target"], strict=True))
    endpoints = sorted({protein for edge in pairs for protein in edge})
    expected = {"rendered_node_identifiers": endpoints, "rendered_edge_identifiers": pairs,
                "rendered_nodes": len(endpoints), "rendered_edges": len(pairs)}
    if (not isinstance(record, dict) or proteins.isna().any() or not proteins.is_unique
            or not set(endpoints).issubset(proteins) or any(a == b for a, b in pairs)
            or len({tuple(pair) for pair in pairs}) != len(pairs)
            or not figure.is_file() or record.get("figure_sha256") != _file_digest(figure)
            or record.get("figure", source_name) != source_name
            or (current and (record.get("rendering_status") != "rendered" or record.get("figure") != source_name
                             or not expected.keys() <= record.keys()))
            or record.get("node_identifiers") != sorted(proteins)
            or record.get("edge_identifiers") != pairs
            or any(field in record and record[field] != value for field, value in expected.items())):
        raise ValueError(f"PPI publication requires verified node, edge and figure identities: {path}")
    validate_ppi_geometry_summary(record, source=path, complete=current or "rendering_status" in record,
                                  rendered_edges=len(pairs))
    return record


def _refresh_ppi_labels(source, target, prefix, display_names, annotation_table=None, *, refresh_layout=False):
    import networkx as nx
    from core.data_contracts import read_identity_csv
    from engines.ppi.protein_network import (
        PPI_GEOMETRY_COUNTS, PPIFigureUnavailable, _recorded_communities, draw_network, hub_plot_rows, plot_hub_proteins,
    )

    def refresh_hubs(nodes, title, name):
        with tempfile.TemporaryDirectory(dir=target) as temporary:
            staged = Path(temporary) / name
            try:
                plotted = plot_hub_proteins(nodes, f"{title}: Hub Proteins", str(staged))
            except OSError as exc:
                warnings.warn(f"Unable to redraw {name}; retaining independent PPI evidence: {exc}",
                              RuntimeWarning, stacklevel=2)
                return
            if plotted:
                _export_figure(staged, target / name, complete=True)
                record_figure_proteins(target / name, hub_plot_rows(nodes)["Protein"])

    def publish_geometry(tag, evidence):
        fields = ("figure_sha256", "validation_status", "rendering_status", "rendered_nodes", "rendered_edges",
                  *PPI_GEOMETRY_COUNTS)
        pd.DataFrame([{**{key: evidence[key] for key in fields if key in evidence},
                       "RunPrefix": prefix}]).to_csv(target / f"{tag}_publication_geometry.csv", index=False)

    for tag, nodes_csv, image, hubs, title in (
        ("ppi_network", "Recommended_Nodes.csv", "Recommended_Biomarkers_PPI.png", "Recommended_Biomarkers_Hub_Proteins.png",
         "PPI Network of Selected Proteins"),
        ("ppi_expanded_network", "Expanded_Nodes.csv", "Expanded_PPI.png", "Expanded_PPI_Hub_Proteins.png",
         "Expanded PPI Network of Selected Proteins"),
    ):
        stem = source / f"{prefix}_{tag}"
        nodes_path, edges_path = (Path(f"{stem}_{suffix}.csv") for suffix in ("nodes", "edges"))
        geometry_path = Path(f"{stem}.geometry.json")
        figure = target / image
        formats = figure.with_suffix(".figure-formats.json")
        current = formats.is_file() and json.loads(formats.read_text(encoding="utf-8")).get("contract") == "three-format-v1"
        if current and not geometry_path.is_file():
            raise ValueError(f"Missing declared current PPI renderer geometry: {geometry_path}")
        if not nodes_path.is_file():
            if geometry_path.is_file():
                message = f"PPI figure geometry declares missing nodes: {geometry_path}"
                if current:
                    raise ValueError(message)
                warnings.warn(f"Rejected optional historical PPI geometry: {message}", RuntimeWarning, stacklevel=2)
            continue
        nodes = _read_ppi_publication_nodes(nodes_path)
        edges = None
        if geometry_path.is_file():
            try:
                if not edges_path.is_file():
                    raise ValueError(f"PPI figure geometry declares missing edges: {geometry_path}")
                edges = read_identity_csv(edges_path, ("Source", "Target"), float_precision="round_trip")
                metadata = _read_ppi_network_geometry(geometry_path, figure, nodes["Protein"], edges, current=current)
            except (ValueError, OSError) as exc:
                if current:
                    raise
                warnings.warn(f"Rejected optional historical PPI geometry: {exc}", RuntimeWarning, stacklevel=2)
                edges = None
            else:
                publish_geometry(tag, metadata)
                record_figure_proteins(target / image, metadata.get("rendered_node_identifiers",
                                                                   set(edges["Source"]) | set(edges["Target"])))
                record_figure_proteins(target / hubs, hub_plot_rows(nodes)["Protein"])
        if nodes.empty or "DisplayLabel" not in nodes:
            continue
        revised_nodes = _ppi_publication_rows(nodes, display_names, annotation_table)
        labels = revised_nodes["DisplayLabel"].tolist()
        unchanged = labels == nodes["DisplayLabel"].tolist()
        if (unchanged and (not refresh_layout or edges is None)) or not (target / image).is_file():
            revised_nodes.to_csv(target / nodes_csv, index=False)
            continue
        if edges is None:
            # A legacy PNG with no verifiable graph must not be relabelled by inference.
            refresh_hubs(nodes.assign(DisplayLabel=labels), title, hubs)
            continue
        if edges.empty:
            revised_nodes.to_csv(target / nodes_csv, index=False)
            continue
        nodes = nodes.assign(DisplayLabel=labels)
        graph = nx.Graph(ExpandedNetwork=tag == "ppi_expanded_network")
        graph.add_nodes_from((row.pop("Protein"), row) for row in
                             nodes.sort_values("Protein").to_dict("records"))
        graph.add_edges_from((row.pop("Source"), row.pop("Target"), row) for row in edges.to_dict("records"))
        communities = _recorded_communities(nodes)
        with tempfile.TemporaryDirectory(dir=target) as temporary:
            png = Path(temporary) / image
            try:
                draw_network(graph, title, str(png), recorded_communities=communities)
            except PPIFigureUnavailable as exc:
                warnings.warn(f"{exc}; keeping the verified source figure and tables.", RuntimeWarning, stacklevel=2)
                continue
            revised = _read_ppi_network_geometry(png.with_suffix(".geometry.json"), png, nodes["Protein"], edges,
                                                 current=True)
            _export_figure(png, target / image, complete=True)
            publish_geometry(tag, revised)
        refresh_hubs(nodes, title, hubs)
        record_figure_proteins(target / image, set(edges["Source"]) | set(edges["Target"]))
        revised_nodes.to_csv(target / nodes_csv, index=False)


def _export_ppi(run_root: Path, final_root: Path, prefix: str, display_names=None, annotation_table=None,
                *, refresh_layout=False) -> None:
    source = run_root / "ppi"
    if not source.exists():
        return
    staged_recommendation = source / f"{prefix}_recommended_biomarkers.csv"
    recommendation = run_root / "biomarker_reliability" / staged_recommendation.name
    if staged_recommendation.is_file() and recommendation.is_file():
        if _file_digest(staged_recommendation) != _file_digest(recommendation):
            raise ValueError("PPI artifact recommendation does not match the current-run recommendation.")
    target = final_root / "PPI"
    _export(_source_file(source, prefix, ("_ppi_expansion_diagnostics.csv",), exact_run=True),
            target / "Network_Retrieval_Status.csv")
    mappings = {
        "Recommended_Biomarkers_PPI.png": ("_ppi_network.png",),
        "Recommended_Biomarkers_Hub_Proteins.png": ("_ppi_network_hub_proteins.png",),
        "Expanded_PPI.png": ("_ppi_expanded_network.png",),
        "Expanded_PPI_Hub_Proteins.png": ("_ppi_expanded_network_hub_proteins.png",),
        "Recommended_Nodes.csv": ("_ppi_network_nodes.csv",),
        "Recommended_Edges.csv": ("_ppi_network_edges.csv",),
        "Expanded_Nodes.csv": ("_ppi_expanded_network_nodes.csv",),
        "Expanded_Edges.csv": ("_ppi_expanded_network_edges.csv",),
        "Hub_Proteins.csv": ("_hub_proteins.csv",),
        "Community_Summary.csv": ("_community_summary.csv",),
        "Recommended_Figure_Status.csv": ("_ppi_network_figure_status.csv",),
        "Expanded_Figure_Status.csv": ("_ppi_expanded_network_figure_status.csv",),
    }
    for destination, suffixes in mappings.items():
        if destination.endswith(".png"):
            aliases = []
            artifact = _source_file(source, prefix, suffixes, exact_run=True, figure_aliases=aliases)
            _export_figure(artifact, target / destination, aliases=tuple(aliases))
        else:
            _export(_source_file(source, prefix, suffixes, exact_run=True), target / destination)
    same_name = (set(annotation_table.loc[annotation_table["GeneSymbol"].eq(annotation_table["Protein"]), "Protein"])
                 if annotation_table is not None and {"Protein", "GeneSymbol"}.issubset(annotation_table) else set())
    verified_names = {protein: label for protein, label in (display_names or {}).items()
                      if protein != label or protein in same_name}
    if target.is_dir():
        _refresh_ppi_labels(source, target, prefix, verified_names, annotation_table, refresh_layout=refresh_layout)
        hubs = target / "Hub_Proteins.csv"
        if hubs.is_file():
            rows = _read_ppi_publication_nodes(hubs)
            _ppi_publication_rows(rows, verified_names, annotation_table).to_csv(hubs, index=False)
    report = _read_csv(_source_file(source, prefix, ("_ppi_report.csv",), exact_run=True))
    if not report.empty and {"Section", "Metric", "Value"}.issubset(report.columns):
        metric_names = {
            "Number of Nodes",
            "Number of Edges",
            "Connected Components",
            "Modularity Communities",
            "Average Degree",
            "Graph Density",
            "Clustering Coefficient",
            "Largest Connected Component",
            "Average STRING Confidence",
            "Average Co-expression",
        }
        statistics = report[report["Metric"].astype(str).isin(metric_names)].copy()
        if not statistics.empty:
            target.mkdir(parents=True, exist_ok=True)
            statistics.to_csv(target / "Network_Statistics.csv", index=False)


def _export_coexpression(run_root: Path, final_root: Path, prefix: str, display_names=None) -> None:
    from engines.report.Step5_PDF_summary_analysis import _coexpression_report_item

    source = run_root / "coexpression"
    manifest = source / f"{prefix}_selected_coexpression_manifest.json"
    if not manifest.is_file():
        return
    figure, note = _coexpression_report_item(prefix, run_root=run_root, prefer_final=False)
    record = json.loads(manifest.read_text(encoding="utf-8"))
    target = final_root / "Coexpression"
    def export_heatmap(figure_path, destination, *, complete=False):
        _export_figure(figure_path, destination, complete=complete)
        layout_path = figure_path.with_suffix(".layout.json")
        if layout_path.is_file():
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            if layout["image_sha256"] != _file_digest(figure_path):
                raise ValueError(f"Heatmap layout evidence does not match its image: {layout_path}")
            width, height = layout["saved_inches"]
            pd.DataFrame([{"WidthInches": width, "HeightInches": height, "AxisFontPt": layout["axis_font_pt"],
                           "AnnotationFontPt": layout["annotation_font_pt"], "ImageSHA256": layout["image_sha256"]}]).to_csv(
                destination.with_name("Heatmap_Layout.csv"), index=False)
    _export(source / record["PairCSV"], target / "Complete_Correlation_Pairs.csv")
    if record.get("MatrixCSV"):
        _export(source / record["MatrixCSV"], target / "Complete_Spearman_Matrix.csv")
    if figure is not None:
        original = Path(figure[0])
        members, _ = _merge_figure_members(original, ())
        for fmt, filename in record["Heatmap"].items():
            member = members.get(f".{fmt}")
            if member is None or member.name != filename:
                raise ValueError(f"Missing or invalid declared coexpression figure format {fmt}: {manifest}")
        display = record.get("DisplayEvidence") or {}
        has_axes = {"rows", "columns"}.issubset(display)
        can_relabel = has_axes and {"values", "row_labels", "column_labels"}.issubset(display)
        names = display_names or {}
        destination = target / "Coexpression_Heatmap.png"
        if has_axes:
            record_figure_proteins(destination, [*display["rows"], *display["columns"]])
        if can_relabel and names:
            from engines.coexpression import draw_coexpression_heatmap
            rows, cols = display["rows"], display["columns"]
            measured = set(record["MeasuredProteins"])
            matrix = pd.DataFrame(display["values"], index=rows, columns=cols, dtype=float)
            if (display.get("pairs_sha256") != _file_digest(source / record["PairCSV"])
                    or display.get("figure_sha256") != _file_digest(Path(figure[0]))
                    or (record.get("MatrixCSV") and
                        display.get("matrix_sha256") != _file_digest(source / record["MatrixCSV"]))
                    or not set(rows + cols) <= measured or len(set(rows)) != len(rows) or len(set(cols)) != len(cols)
                    or matrix.shape != (record["DisplayedRows"], record["DisplayedColumns"])
                    or (matrix.abs() > 1).any().any()):
                raise ValueError(f"Invalid coexpression display evidence in {manifest}")
            row_labels = [names.get(protein, prior) for protein, prior in zip(rows, display["row_labels"], strict=True)]
            col_labels = [names.get(protein, prior) for protein, prior in zip(cols, display["column_labels"], strict=True)]
            pd.DataFrame([(axis, position, protein, label)
                          for axis, ids, labels in (("row", rows, row_labels), ("column", cols, col_labels))
                          for position, (protein, label) in enumerate(zip(ids, labels), 1)],
                         columns=["Axis", "Position", "Protein", "DisplayLabel"]).to_csv(
                target / "Heatmap_Display_Labels.csv", index=False,
            )
            if row_labels != display["row_labels"] or col_labels != display["column_labels"]:
                matrix.index, matrix.columns = row_labels, col_labels
                matrix.attrs["analysis_mode"] = record["analysis_mode"]
                with tempfile.TemporaryDirectory(dir=final_root) as temporary:
                    stem = Path(temporary) / "coexpression"
                    draw_coexpression_heatmap(matrix, float(record["CorrelationThreshold"]), stem)
                    export_heatmap(stem.with_suffix(".png"), destination, complete=True)
            else:
                export_heatmap(Path(figure[0]), destination)
        else:
            export_heatmap(Path(figure[0]), destination)
    labels_path, layout_path = target / "Heatmap_Display_Labels.csv", target / "Heatmap_Layout.csv"
    pd.DataFrame([{
        "RunPrefix": prefix, "AnalysisMode": record.get("analysis_mode", "selected_vs_nonselected"),
        "Status": record.get("ResultStatus", record.get("Status")),
        "Reason": note or "", "MeasuredProteins": record.get("MeasuredProteinCount"),
        "SelectedProteins": record.get("ActualSelectedCount"),
        "CorrelationThreshold": record.get("CorrelationThreshold"),
        "InputSHA256": record.get("InputSHA256"), "RecommendedInputSHA256": record.get("RecommendedInputSHA256"),
        "PairSHA256": _file_digest(source / record["PairCSV"]),
        "MatrixSHA256": _file_digest(source / record["MatrixCSV"]) if record.get("MatrixCSV") else "",
        "MatrixEvidenceContract": record.get("MatrixEvidenceContract") or "",
        "DisplayContract": record.get("DisplayContract") or "",
        "RequestedSeedLimit": record.get("RequestedSeedLimit"),
        "SourceFigureSHA256": _file_digest(Path(figure[0])) if figure else "",
        "DisplayLabelsSHA256": _file_digest(labels_path) if labels_path.is_file() else "",
        "LayoutSHA256": _file_digest(layout_path) if layout_path.is_file() else "",
    }]).to_csv(target / "Analysis_Availability.csv", index=False)


def _verified_final_coexpression(final_root: Path, prefix: str, *, declaration_hash=None) -> pd.Series | None:
    directory = final_root / "Coexpression"
    declaration = directory / "Analysis_Availability.csv"
    if not declaration.is_file() and not declaration_hash:
        if not directory.is_dir() or not any(directory.iterdir()):
            return None
        raise ValueError(f"Missing Final coexpression source declaration: {declaration}")
    if declaration_hash is not None and (not declaration.is_file() or _file_digest(declaration) != declaration_hash):
        raise ValueError(f"Missing or changed Final coexpression source declaration: {declaration}")
    evidence = pd.read_csv(declaration, dtype=str, keep_default_na=False)
    required = {"RunPrefix", "InputSHA256", "RecommendedInputSHA256", "PairSHA256"}
    if len(evidence) != 1 or not required.issubset(evidence) or evidence["RunPrefix"].iat[0] != prefix:
        raise ValueError(f"Invalid Final coexpression source declaration: {declaration}")
    row = evidence.iloc[0]
    for field, filename, label, needed in (
        ("PairSHA256", "Complete_Correlation_Pairs.csv", "pair evidence", True),
        ("MatrixSHA256", "Complete_Spearman_Matrix.csv", "matrix",
         row.get("AnalysisMode") == "all_vs_all" or bool(row.get("MatrixEvidenceContract"))),
        ("DisplayLabelsSHA256", "Heatmap_Display_Labels.csv", "display labels", False),
        ("LayoutSHA256", "Heatmap_Layout.csv", "layout", False),
    ):
        path = directory / filename
        expected = row.get(field)
        if (needed or expected or (field in row and path.is_file())) and (
            not path.is_file() or (field in row and (not expected or _file_digest(path) != expected))
        ):
            raise ValueError(f"Invalid or altered Final coexpression {label}: {path}")
    return row


def _manifest_metadata(path: Path) -> tuple[str, str, str, str]:
    name = path.stem.lower()
    category = path.parts[0] if len(path.parts) > 1 else "Index"
    if "roc" in name:
        return "Prediction", "Model discrimination", "How well does the model discriminate?", category
    if "confusion" in name:
        return "Prediction", "Classification error structure", "Which classes are correctly or incorrectly predicted?", category
    if "observed" in name or "residual" in name:
        return "Prediction", "Regression fit", "How closely do predictions match observed outcomes?", category
    if "evaluation" in name or "nested" in name:
        return "Prediction", "Model performance", "How well and reproducibly does the model perform?", category
    if "learning_curve" in name:
        return "Prediction", "Optimization progression", "How does the fitted model behave across its valid optimization progression?", category
    if "training_size" in name:
        return "Prediction", "Sample-size generalization", "How does model performance improve with additional training samples?", category
    if "shap" in name:
        return "SHAP", "Model interpretation", "Which proteins contribute most strongly to model predictions?", category
    if "stability" in name:
        return "Biomarker Stability", "Biomarker reproducibility", "Which biomarker signals are reproducible across validation?", category
    if "consensus" in name:
        return "Consensus", "Cross-model support", "Which biomarkers are supported by multiple predictive models?", category
    if "suggested" in name or "integrated" in name:
        return "Recommended Biomarkers", "Biomarker prioritization", "Which biomarkers should be experimentally validated?", category
    if "ppi" in name or "node" in name or "edge" in name or "hub" in name or "community" in name or "network" in name:
        return "PPI", "Biological network interpretation", "How are the recommended biomarkers biologically connected?", category
    return "Publication Export", "Scientific deliverable", "What scientific evidence does this deliverable provide?", category


def _generate_manifest(final_root: Path) -> pd.DataFrame:
    files = sorted(path for path in final_root.rglob("*") if path.is_file() and path.name != "Manifest.csv")
    rows = []
    for path in files:
        relative = path.relative_to(final_root)
        stage, purpose, question, category = _manifest_metadata(relative)
        csv_peer = path.with_suffix(".csv")
        figure_peer = path.with_suffix(".png")
        rows.append(
            {
                "File Name": relative.as_posix(),
                "Source Workflow Stage": stage,
                "Scientific Purpose": purpose,
                "Scientific Question": question,
                "Associated CSV": csv_peer.relative_to(final_root).as_posix() if csv_peer.exists() else "",
                "Associated Figure": figure_peer.relative_to(final_root).as_posix() if figure_peer.exists() else "",
                "Output Category": category,
            }
        )
    manifest = pd.DataFrame(rows, columns=[
        "File Name", "Source Workflow Stage", "Scientific Purpose", "Scientific Question",
        "Associated CSV", "Associated Figure", "Output Category",
    ])
    manifest.to_csv(final_root / "Manifest.csv", index=False)
    return manifest


def validate_final_directory(final_root: Path) -> None:
    errors = []
    identity = final_root / "Run_Identity.csv"
    expected_hash = ""
    prefix = task = None
    if identity.is_file():
        run = pd.read_csv(identity, dtype=str, keep_default_na=False)
        if len(run) != 1 or not {"RunPrefix", "Task"}.issubset(run):
            raise ValueError(f"Invalid Final run identity: {identity}")
        prefix, task = run["RunPrefix"].iat[0], run["Task"].iat[0] or None
        if "FigureIndexSHA256" in run:
            expected_hash = run["FigureIndexSHA256"].iat[0]
            if not expected_hash:
                raise ValueError(f"Missing Final figure integrity index digest: {identity}")
        if "CoexpressionEvidenceSHA256" in run:
            _verified_final_coexpression(final_root, prefix, declaration_hash=run["CoexpressionEvidenceSHA256"].iat[0])
    table = _read_final_figure_index(final_root, expected_hash=expected_hash)
    if table is not None:
        for name, row in table.iterrows():
            errors.extend(_final_figure_errors(final_root, Path(name), row, prefix=prefix, task=task))
    if task == "regression":
        from engines.report.Step5_PDF_summary_analysis import REPORT_MODEL_ALIASES

        regression_folders = {_model_export_name(Path(name), task) for key in supported_models(task)
                              for name in REPORT_MODEL_ALIASES[key] | {key}}
    else:
        regression_folders = set()
    for path in final_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(final_root).as_posix()
        lower = relative.lower()
        suffix = path.suffix.lower()
        if suffix not in (".csv", *FIGURE_SUFFIXES):
            errors.append(f"unsupported file type: {relative}")
        elif expected_hash and suffix in FIGURE_SUFFIXES and Path(relative).with_suffix(".png").as_posix() not in table.index:
            errors.append(f"unindexed scientific figure: {relative}")
        elif suffix in FIGURE_SUFFIXES[1:] and not path.with_suffix(".png").is_file():
            errors.append(f"figure format without a matching PNG: {relative}")
        elif suffix in FIGURE_SUFFIXES and path.stat().st_size == 0:
            errors.append(f"empty scientific figure: {relative}")
        optimization_figure = (path.parent.name in regression_folders and expected_hash
                               and re.fullmatch(r"[^/]+/Optuna_Optimization_History\.(png|pdf|tiff)", relative)
                               and Path(relative).with_suffix(".png").as_posix() in table.index)
        if any(re.search(pattern, lower) for pattern in FORBIDDEN_FINAL_PATTERNS
               if pattern != r"optuna" or not optimization_figure):
            errors.append(f"developer artifact: {relative}")
    if errors:
        raise RuntimeError("Final publication export contains invalid files:\n" + "\n".join(errors))


@publication_annotation_run()
def generate_final_export(
    run_root: str | Path,
    prefix: str,
    *,
    offline: bool = False,
    refresh_ppi_layout: bool = False,
) -> Path:
    """Create the curated scientific export from existing production artifacts."""
    root = Path(run_root).resolve()
    final_root = root / "Final"
    from engines.report.Step5_PDF_summary_analysis import _archived_report_task

    if _archived_report_task(root, prefix) is not None:
        validate_final_directory(final_root)
        return final_root
    staging = Path(tempfile.mkdtemp(prefix=".Final-stage-", dir=root))
    staged_final = staging / "Final"
    backup = staging / "previous"
    commit_started = False
    committed = False
    rolled_back = False
    try:
        staged_final.mkdir()
        options = {"refresh_ppi_layout": True} if refresh_ppi_layout else {}
        with publication_annotation_run(root / "pdf_report", prefix, inherit_target=True):
            _populate_final_export(root, staged_final, prefix, offline=offline, **options)
        validate_final_directory(staged_final)
        commit_started = True
        if final_root.exists():
            final_root.replace(backup)
        staged_final.replace(final_root)
        committed = True
    except BaseException:
        if committed:
            raise
        # A signal can arrive after the atomic rename but before committed=True.
        if commit_started and not staged_final.exists() and final_root.exists():
            final_root.replace(staging / "uncommitted")
        # Keep the backup if restoration itself fails; never delete the only copy.
        if backup.exists():
            backup.replace(final_root)
        rolled_back = True
        raise
    finally:
        if committed or rolled_back:
            shutil.rmtree(staging, ignore_errors=True)
    return final_root


def _final_export_task(root: Path, prefix: str) -> str | None:
    from engines.report.Step5_PDF_summary_analysis import _model_aliases_for_report, _normalize_model_name

    tasks = set()
    manifest_path = root / "workflow" / f"{prefix}_workflow_manifest.csv"
    manifest = _read_csv(manifest_path if manifest_path.is_file() else None)
    if {"RecordType", "Name", "Value"}.issubset(manifest):
        declared = manifest.loc[manifest["RecordType"].eq("Parameter") & manifest["Name"].eq("Task"), "Value"]
        if not declared.isin(["classification", "regression"]).all():
            raise ValueError(f"Invalid workflow task evidence for Final export prefix {prefix!r}.")
        tasks.update(declared)
    for task in ("classification", "regression"):
        stems = set().union(*map(_model_aliases_for_report, supported_models(task)))
        suffixes = ("_predictions.csv", "_outer_fold_metrics.csv", "_manifest.json",
                    "_final_validation_metrics.csv", "_publication_metrics.csv", "_mean_fold_metrics.csv",
                    "_pooled_oof_metrics.png", "_publication_metrics.png", "_mean_fold_metrics.png",
                    "_confusion_matrix.png", "_metrics.png", "_learning_curve.png",
                    "_training_size_curve.png", "_training_history.csv", "_missingness_landscape.png",
                    "_missingness_retention_stability.png", "_learning_curve_status.csv", "_training_size_status.csv",
                    "_top_shap_biomarkers.csv", "_per_class_shap.csv", "_shap_values.csv", "_shap_summary_beeswarm.png")
        locations = [root / task, root / f"{task}_shap"]
        paths = (
            path
            for directory in locations
            for location in (directory, *directory.glob("*/"))
            if location.is_dir()
            for path in location.iterdir() if path.is_file() and path.name.startswith(prefix + "_")
        )
        model_evidence = False
        for path in paths:
            filename = path.name
            if filename.endswith(".figure-formats.json"):
                filename = filename.removesuffix(".figure-formats.json") + ".png"
            suffix = next((name for name in suffixes if filename.endswith(name)), None)
            if (suffix in {"_shap_values.csv", "_top_shap_biomarkers.csv", "_per_class_shap.csv",
                           "_shap_summary_beeswarm.png"} and filename == prefix + suffix
                    and path.parent.parent == root / f"{task}_shap" and _report_model_key(path.parent.name, task)):
                model_evidence = True
                continue
            if suffix is None or _normalize_model_name(filename[len(prefix) + 1:-len(suffix)]) not in stems:
                continue
            if not _shap_owner_matches(path.parent, filename.removesuffix(suffix), prefix):
                continue
            if (path.parent.parent == root / f"{task}_shap" and
                    _report_model_key(path.parent.name, task) != _report_model_key(
                        filename[len(prefix) + 1:-len(suffix)], task)):
                continue
            if suffix == "_manifest.json" and root / f"{task}_shap" in path.parents:
                continue  # Staged fit copies are validated with their SHAP source, not as task declarations.
            if suffix == "_manifest.json":
                declared = json.loads(path.read_text(encoding="utf-8"))
                model_token = path.name[len(prefix) + 1:-len(suffix)]
                if (not isinstance(declared, dict) or declared.get("task") != task
                        or _normalize_model_name(declared.get("model", "")) not in _model_aliases_for_report(model_token)):
                    raise ValueError(f"Incompatible model manifest task or identity for Final export: {path}")
            model_evidence = True
        benchmark = root / "overall_benchmark"
        benchmark_evidence = any((benchmark / f"{prefix}_{task}_{suffix}").is_file()
                                 for suffix in ("best_model_summary.json", "model_comparison.csv",
                                                "individual_oof_metrics.csv", "group_oof_metrics.csv"))
        if model_evidence or benchmark_evidence:
            tasks.add(task)
    if len(tasks) > 1:
        raise ValueError(f"Ambiguous classification/regression evidence for Final export prefix {prefix!r}.")
    return next(iter(tasks), None)


def _table_protein_ids(path):
    from core.data_contracts import read_protein_evidence

    keys = ("Protein", "Feature", "Source", "Target", "SelectedProtein", "CoexpressedProtein",
            "ProteinA", "ProteinB", "ConnectedSeedProtein", "TopHubProtein")
    table = read_protein_evidence(path)
    if "FeatureRole" in table:
        table = table.loc[table["FeatureRole"].eq("BIOMARKER")]
    return {str(value) for key in keys if key in table for value in table[key].dropna() if str(value).strip()}


def _write_display_coverage(final_root, annotations, figures, recommended, group_recommendations,
                            legacy_figures=(), scientifically_available=()):
    membership = []
    displayed_figures, displayed_tables = set(), set()

    def add(artifact, kind, ids):
        (displayed_figures if kind == "figure" else displayed_tables).update(ids)
        membership.extend({"Artifact": artifact, "Kind": kind, "Membership": "verified", "Protein": protein}
                          for protein in sorted(ids))

    unknown = set(legacy_figures)
    for path in sorted(final_root.rglob("*.png")):
        relative = path.relative_to(final_root)
        if path in figures:
            add(str(relative), "figure", figures[path])
        elif relative.parts[0] in {"SHAP", "PPI", "Coexpression"} or (
            "Per_Class_SHAP" in relative.parts or path.name.startswith(("Top_SHAP_", "Top_Biomarker_", "Official_SHAP_"))
            or path.name.endswith("_top_marker_stability.png")
        ):
            unknown.add(str(relative))
    membership.extend({"Artifact": path, "Kind": "figure", "Membership": "unverified", "Protein": ""}
                      for path in sorted(unknown))
    for path in sorted(final_root.rglob("*.csv")):
        relative = path.relative_to(final_root)
        if relative.parts[0] in {"SHAP", "PPI", "Coexpression"} or path.name.startswith(("Top_SHAP_", "Top_Biomarker_")) or (
                "Per_Class_SHAP" in relative.parts):
            if ids := _table_protein_ids(path):
                add(str(relative), "table", ids)
    summary_key = next((key for key in ("Protein", "Feature", "UniProtID") if key in recommended), None)
    if summary_key is not None:
        add("PDF/Final Biomarker Summary", "table", set(recommended[summary_key].head(10).dropna().astype(str)))
    if {"ComparisonGroup", "Protein"}.issubset(group_recommendations):
        for group, rows in group_recommendations.groupby("ComparisonGroup", sort=True):
            add(f"PDF/Biomarker Evidence: Group {group}", "table", set(rows["Protein"].head(10).dropna().astype(str)))
    if membership:
        pd.DataFrame(membership).to_csv(final_root / "Annotation_Display_Membership.csv", index=False)
    if coverage := annotations.get("coverage"):
        genes = set(annotations.get("mapped_identifiers", []))
        mapped = set(annotations.get("display_mapped_identifiers", []))
        table = annotations["annotation_table"]
        names = set(table.loc[table["ProteinName"].ne(""), "Protein"])
        go = set(table.loc[table["GOAnnotations"].ne(""), "Protein"])
        all_displayed = displayed_figures | displayed_tables
        inventory = set(scientifically_available) | all_displayed
        pd.DataFrame([{**coverage, "RecordedScientificallyAvailableProteins": len(inventory),
                       "VerifiedFigureDisplayProteins": len(displayed_figures),
                       "VerifiedTableDisplayProteins": len(displayed_tables), "VerifiedDisplayedProteins": len(all_displayed),
                       "DisplayedWithGeneSymbol": len(all_displayed & genes), "DisplayedWithProteinName": len(all_displayed & names),
                       "DisplayedWithVerifiedName": len(all_displayed & mapped), "DisplayedWithGO": len(all_displayed & go),
                       "UnresolvedRecordedPlotDisplayProteins": len(displayed_figures - mapped),
                       "UnresolvedDisplayedTableProteins": len(displayed_tables - mapped),
                       "UnresolvedDisplayedProteins": len(all_displayed - mapped),
                       "FiguresWithUnverifiedMembership": len(unknown),
                       "FigureMembershipComplete": not unknown}]).to_csv(final_root / "Annotation_Coverage.csv", index=False)


def _synchronize_per_class_annotations(table, annotation_table):
    """Finalize display metadata before rendering and binding the published CSV."""
    if annotation_table is None or annotation_table.empty:
        return
    verified = annotation_table.set_index("Protein")
    for output, source in (("GeneSymbol", "GeneSymbol"), ("GeneSymbolSpecies", "AnnotationSpecies"),
                           ("ProteinName", "ProteinName"), ("GOAnnotations", "GOAnnotations")):
        if output in table and source in verified:
            incoming = table["Feature"].map(verified[source])
            if output == "GeneSymbolSpecies" and "GeneSymbol" in verified:
                incoming = incoming.where(table["Feature"].map(verified["GeneSymbol"]).fillna("").ne(""))
            table[output] = incoming.where(incoming.notna(), table[output])


def _populate_final_export(root: Path, final_root: Path, prefix: str, *, offline: bool, refresh_ppi_layout=False) -> None:
    task = _final_export_task(root, prefix)
    from core.overall_benchmark import _model_identity

    directional_sources = {}
    rejected_shap = (_rejected_report_shap_models(root, prefix, task, directional_sources=directional_sources)
                     if task is not None else set())
    excluded_derived, rejected_device_models = _device_derived_shap_exclusions(
        root, prefix, task, rejected_shap=rejected_shap if task is not None else None)
    if excluded_derived:
        warnings.warn(f"{prefix}: not publishing cached {', '.join(sorted(excluded_derived))} "
                      "that depends on rejected SHAP evidence.", RuntimeWarning, stacklevel=2)
    if task is None:
        pd.DataFrame([{"Task": "", "Status": "Unknown", "Reason": "No current-prefix task evidence."}]).to_csv(
            final_root / "Task_Availability.csv", index=False,
        )
    preprocess = root / "preprocess"
    aliases = []
    missingness = _source_file(preprocess, prefix, ("missingness_landscape.png",), exact_run=True, figure_aliases=aliases)
    if missingness is not None:
        _export_figure(missingness, final_root / "Dataset" / "Missingness_Landscape.png", aliases=tuple(aliases))
        _export(_source_file(preprocess, prefix, ("missingness_landscape.csv",), exact_run=True),
                final_root / "Dataset" / "Missingness_Landscape.csv")
    benchmark = root / "overall_benchmark"
    benchmark_roc = None
    for suffix, name in (() if task is None else (
        (f"{task}_model_comparison.csv", "Model_Comparison.csv"),
        (f"{task}_model_ranking.csv", "Model_Ranking.csv"),
        (f"{task}_individual_oof_metrics.csv", "Individual_OOF_Metrics.csv"),
        (f"{task}_group_oof_metrics.csv", "Verified_Group_OOF_Metrics.csv"),
        (f"{task}_descriptive_group_metrics.csv", "Descriptive_Group_Metrics.csv"),
    )):
        if name == "Model_Ranking.csv" and not _benchmark_has_ranking(benchmark, prefix, task):
            continue
        _export(_source_file(benchmark, prefix, (suffix,), exact_run=True), final_root / "Benchmark" / name)
    if task is not None:
        status = root / task / f"{prefix}_model_execution_status.csv"
        _export(status if status.is_file() else None, final_root / "Benchmark" / "Model_Availability.csv")
        if _benchmark_has_ranking(benchmark, prefix, task):
            for name in ("overall_performance_summary.png",
                         "all_models_roc_comparison.png" if task == "classification" else "prediction_scatter_comparison.png"):
                source = _source_file(benchmark, prefix, (name,), exact_run=True)
                output = final_root / "Benchmark" / name
                if source is not None and name == "all_models_roc_comparison.png":
                    benchmark_roc = source, output
                    continue
                _export_figure(source, output)
            summary = _source_file(benchmark, prefix, (f"{task}_best_model_summary.json",), exact_run=True)
            if summary:
                metadata = json.loads(summary.read_text(encoding="utf-8"))
                pd.DataFrame([{key: metadata.get(key) for key in ("BestModel", "ComparisonScope", "EvaluatedSamples",
                                                                  "PairedComparison")}]).to_csv(
                    final_root / "Benchmark" / "Selection.csv", index=False)
    for suffix, name in (
        ("consensus_model_candidates.csv", "Individual_Outer_Fold_Metrics.csv"),
        ("consensus_comparative_metrics.csv", "Consensus_Valid_Fold_Metrics.csv"),
        ("consensus_group_biomarkers.csv", "Consensus_Group_Biomarkers.csv"),
        ("consensus_group_summary.csv", "Consensus_Group_Availability.csv"),
        ("independent_biomarker_evidence.csv", "Independent_Biomarker_Evidence.csv"),
        ("model_attribution_evidence.csv", "Model_Attribution_Evidence.csv"),
        ("biomarker_stability_summary.csv", "Stability_Summary.csv"),
    ):
        source = _source_file(root / "biomarker_reliability", prefix, (suffix,), exact_run=True)
        if source is None or ("consensus" in excluded_derived and suffix.startswith("consensus_group_")):
            continue
        if rejected_device_models and suffix in {"independent_biomarker_evidence.csv", "model_attribution_evidence.csv"}:
            table = _read_csv(source)
            if "Model" in table:
                bad = table["Model"].map(_model_identity).isin(rejected_device_models)
                if suffix.startswith("independent_") and "AttributionScope" in table:
                    bad &= table["AttributionScope"].eq("final_model_attribution")
                destination = final_root / "SHAP" / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                table.loc[~bad].to_csv(destination, index=False)
                continue
        _export(source, final_root / "SHAP" / name)
    group_recommendations = (pd.DataFrame() if "recommendation" in excluded_derived
                             else _stage_group_recommendations(root, final_root, prefix, task))
    protein_sources = []
    displayed = set()
    scientifically_available = set()
    shap_root = root / f"{task}_shap"
    shap_dirs = [shap_root] if task is not None else []
    if task is not None and shap_root.is_dir():
        shap_dirs.extend(path for path in shap_root.iterdir() if path.is_dir() and _model_identity(path.name) not in rejected_shap)
    entries = list(_localized_annotation_paths(root, ("classification", "regression")))
    owners = _annotation_run_owners(root, entries) | {prefix}
    for options, path in entries:
        if (path.parent not in shap_dirs or (options & owners) != {prefix}
                or _rejected_shap_table(path, prefix, rejected_shap)):
            continue
        if path.name.endswith("_top_shap_biomarkers.csv"):
            table = _read_csv(path)
            if "FeatureRole" in table:
                table = table.loc[table["FeatureRole"].eq("BIOMARKER")]
            column = next((name for name in ("Feature", "Protein") if name in table), None)
            if column:
                protein_sources.extend(table[column].dropna().astype(str))
                displayed.update(table[column].head(30).dropna().astype(str))
        elif path.name.endswith("_shap_values.csv"):
            scientifically_available.update(_table_protein_ids(path))
    from core.shap_plotting import read_beeswarm_evidence
    if task is not None:
        for name in _shap_model_names(root, prefix, task):
            directory = shap_root / name
            figure = (_model_shap_source(directory, prefix, ("_shap_summary_beeswarm.png",))
                      if not _shap_blocked(rejected_shap, name, "beeswarm") else None)
            path = _beeswarm_display_source(directory, prefix, figure) if figure else None
            if path:
                proteins = read_beeswarm_evidence(path, figure)[2]
                global_values = _read_csv(_model_shap_source(directory, prefix, ("_shap_values.csv",)))
                if {"Feature", "FeatureRole"}.issubset(global_values):
                    covariates = set(global_values.loc[global_values["FeatureRole"].eq("COVARIATE"), "Feature"])
                    proteins = [protein for protein in proteins if protein not in covariates]
                displayed.update(proteins)
            if _shap_blocked(rejected_shap, directory.name, "class"):
                continue
            per_class = _read_csv(_model_shap_source(directory, prefix, ("_per_class_shap.csv",)))
            if "Feature" in per_class:
                if "ClassName" in per_class:
                    for _, rows in per_class.groupby("ClassName", sort=False):
                        view = class_shap_display_rows(rows)
                        if "FeatureRole" in view:
                            view = view.loc[view["FeatureRole"].eq("BIOMARKER")]
                        displayed.update(view["Feature"].dropna().astype(str))
                if "FeatureRole" in per_class:
                    per_class = per_class.loc[per_class["FeatureRole"].eq("BIOMARKER")]
                protein_sources.extend(per_class["Feature"].dropna().astype(str))
    if task is not None:
        model_dirs = _model_sources(root, task, prefix)
        for model_dir in model_dirs:
            stability = _read_csv(_model_stability_source(root, prefix, model_dir))
            if "Protein" in stability:
                protein_sources.extend(stability["Protein"].dropna().astype(str))
                displayed.update(stability["Protein"].head(30).dropna().astype(str))
    for tag in ("ppi_network", "ppi_expanded_network"):
        nodes = _read_csv(_source_file(root / "ppi", prefix, (f"_{tag}_nodes.csv",), exact_run=True))
        if "Protein" in nodes:
            displayed.update(nodes["Protein"].dropna().astype(str))
    recommended = (_read_csv(_source_file(root / "biomarker_reliability", prefix,
                                         ("_recommended_biomarkers.csv",), exact_run=True))
                   if "recommendation" not in excluded_derived else pd.DataFrame())
    recommended_column = "Protein" if "Protein" in recommended.columns else "Feature" if "Feature" in recommended.columns else None
    if recommended_column:
        protein_sources.extend(recommended[recommended_column].dropna().astype(str).tolist())
        displayed.update(recommended[recommended_column].head(10).dropna().astype(str))
        if importance := _recommendation_importance_column(recommended):
            displayed.update(_recommendation_display_rows(recommended, importance)[recommended_column].head(20).astype(str))
    for name in (("biomarker_frequency",) if "consensus" in excluded_derived else ("biomarker_frequency", "consensus_biomarkers")):
        table = _read_csv(_source_file(root / "biomarker_reliability", prefix, (f"_{name}.csv",), exact_run=True))
        if "Protein" in table:
            protein_sources.extend(table["Protein"].dropna().astype(str))
            for score in ("BiomarkerStabilityScore", "ConsensusScore", "NumberSupportingModels", "SupportFrequency"):
                if score in table:
                    displayed.update(table.loc[table[score].notna()].sort_values(score, ascending=False)["Protein"]
                                     .head(30).dropna().astype(str))
    coexpression_manifest = root / "coexpression" / f"{prefix}_selected_coexpression_manifest.json"
    heatmap_display = None
    if coexpression_manifest.is_file():
        from engines.report.Step5_PDF_summary_analysis import _coexpression_report_item

        _coexpression_report_item(prefix, run_root=root, prefer_final=False)
        coexpression = json.loads(coexpression_manifest.read_text(encoding="utf-8"))
        heatmap_display = coexpression.get("DisplayEvidence")
        scientifically_available.update(coexpression.get("MeasuredProteins", []))
        protein_sources.extend(sorted(_table_protein_ids(coexpression_manifest.parent / coexpression["PairCSV"])))
    if heatmap_display and {"rows", "columns"}.issubset(heatmap_display):
        displayed.update([*heatmap_display["rows"], *heatmap_display["columns"]])
    protein_sources.extend(sorted(displayed))
    for path in (final_root / "SHAP").glob("*.csv"):
        protein_sources.extend(sorted(_table_protein_ids(path)))
    for suffix in ("hub_proteins.csv", "community_summary.csv"):
        path = _source_file(root / "ppi", prefix, (suffix,), exact_run=True)
        if path:
            protein_sources.extend(sorted(_table_protein_ids(path)))
    annotations = {}
    display_names = _publication_display_names(root, protein_sources, prefix=prefix, offline=offline,
                                               evidence=annotations, include_all_localized=True, rejected_shap=rejected_shap,
                                               online_proteins=displayed)
    annotation_table = annotations.get("annotation_table")
    if annotation_table is not None and not annotation_table.empty:
        annotation_table.assign(DisplayLabel=annotation_table["Protein"].map(display_names)).to_csv(
            final_root / "Protein_Annotation.csv", index=False)
    service_rows = []
    service_identities = []
    for service, status in annotations.get("service_status", {}).items():
        service_rows.append({"Service": service, "Complete": status["complete"],
                             "Status": "verified_no_hit", "Count": len(status["no_hits"]),
                             "ExampleIdentifiers": ";".join(status["no_hits"][:5])})
        service_identities.extend((service, "verified_no_hit", protein) for protein in status["no_hits"])
        for issue, ids in status["issues"].items():
            service_rows.append({"Service": service, "Complete": status["complete"], "Status": issue,
                                 "Count": len(ids), "ExampleIdentifiers": ";".join(ids[:5])})
            service_identities.extend((service, issue, protein) for protein in ids)
    if service_rows:
        pd.DataFrame(service_rows).to_csv(final_root / "Annotation_Retrieval_Status.csv", index=False)
    if service_identities:
        pd.DataFrame(service_identities, columns=["Service", "Status", "Protein"]).to_csv(
            final_root / "Annotation_Retrieval_Identities.csv", index=False,
        )
    with publication_figures() as figures:
        if task is not None:
            for suffix in MODEL_DIAGNOSTIC_SUFFIXES:
                _model_diagnostic_sources(model_dirs, prefix, suffix)
            for model_dir, directories in _group_model_sources(model_dirs, task, prefix).items():
                _export_model(root, final_root, prefix, task, model_dir, display_names,
                              annotation_table=annotation_table, rejected_shap=rejected_shap, performance_dirs=directories,
                              directional_sources=directional_sources.get(_model_identity(model_dir.name), ()))
        if benchmark_roc is not None:
            source, output = benchmark_roc
            _merge_figure_members(source, ())
            ranking = final_root / "Benchmark" / "Model_Ranking.csv"
            comparison = _read_csv(ranking if ranking.is_file() else None)
            if not _refresh_benchmark_roc(root, prefix, comparison, output, final_root=final_root):
                warnings.warn(f"{prefix}: preserving Overall ROC without a verified redraw source.", RuntimeWarning, stacklevel=2)
                _export_figure(source, output)
        _export_shap_summary(root, final_root, prefix, task, display_names, rejected_shap=rejected_shap,
                             excluded_derived=excluded_derived, directional_sources=directional_sources)
        ppi_options = {"refresh_layout": True} if refresh_ppi_layout else {}
        _export_ppi(root, final_root, prefix, display_names, annotation_table, **ppi_options)
        _export_coexpression(root, final_root, prefix, display_names)
    legacy_figures = set()
    published = {path.name for path in final_root.rglob("*.png")}
    for directory in shap_dirs:
        for path in directory.glob("*_per_class_shap_*.png"):
            stem = path.name.removeprefix(prefix + "_").partition("_per_class_shap_")[0]
            if (path.name.startswith(prefix + "_") and path.name not in published
                    and _shap_run_owners(f"{prefix}_{stem}", directory, task) & owners == {prefix}):
                legacy_figures.add(str(path.relative_to(root)))
    for suffix, current in (
        ("biomarker_frequency_plot", "Stability.png"), ("consensus_biomarker_ranking", "Consensus.png"),
        ("consensus_frequency_plot", "Consensus_Support.png"), ("recommended_biomarkers", "Suggested_Biomarkers.png"),
    ):
        path = root / "biomarker_reliability" / f"{prefix}_{suffix}.png"
        if current not in published and path.is_file():
            legacy_figures.add(str(path.relative_to(root)))
    _write_display_coverage(final_root, annotations, figures, recommended, group_recommendations, legacy_figures,
                            scientifically_available | set(protein_sources))
    for directory in sorted(
        (path for path in final_root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        if not any(directory.iterdir()):
            directory.rmdir()
    _write_figure_format_availability(final_root)
    from engines.report.Step5_PDF_summary_analysis import _original_analysis_metadata

    _write_final_run_identity(final_root, prefix, task, original_analysis=_original_analysis_metadata(root, prefix))
    _generate_manifest(final_root)
