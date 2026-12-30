from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import textwrap
import warnings
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd

try:
    from fpdf import FPDF
except Exception:
    FPDF = None

SCRIPT_ROOT = Path(__file__).resolve().parent
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    build_output_prefix,
    configure_publication_plots,
    format_effect_value,
    meaningful_display_mask,
    set_global_seed,
    task_output_dir,
)

configure_publication_plots()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
logging.getLogger("fontTools").setLevel(logging.WARNING)

FIGURE_CAPTIONS = {
    "dataset_distribution": "Protein-value distribution shown with a robust display transform; modeling inputs are unchanged.",
    "dataset_correlation": "Spearman correlation overview using a deterministic top-40 variance-ranked subset for readability; datasets with 40 or fewer numeric features show all features.",
    "missingness_landscape": "Descriptive feature missingness with the prespecified 50% training-fold retention threshold; modeling decisions remain fold-local.",
    "missingness_retention": "Outer-fold retention frequency under training-only missingness filtering; exactly 50% missingness is retained.",
    "pca": "Principal-component projection of the unsupervised protein feature space.",
    "kpca": "Kernel principal-component projection of non-linear structure in the protein feature space.",
    "tsne": "t-SNE projection of local sample neighborhoods in the protein feature space.",
    "umap": "UMAP projection of the unsupervised protein feature space.",
    "classification_benchmark": "Cross-model comparison using pooled subject-level out-of-fold AUC together with held-out Accuracy, Weighted F1, Sensitivity, and Specificity.",
    "regression_benchmark": "Cross-model comparison of RMSE, MAE, and R².",
    "roc_comparison": "Macro-average ROC compares classes equally, while micro-average ROC aggregates predictions over all classes; binary runs retain one ROC per model.",
    "prediction_comparison": "Observed-versus-predicted comparison across all successfully evaluated regression models.",
    "macro_auc_ranking": "Model ranking by pooled subject-level out-of-fold AUC; fold-mean AUC remains a separate variability summary.",
    "weighted_f1_ranking": "Support-weighted F1 summarizes class-specific F1 scores weighted by class frequency; higher values indicate better overall precision-recall performance.",
    "accuracy_ranking": "Model ranking by accuracy; higher values indicate more correct predictions.",
    "rmse_ranking": "Model ranking by RMSE; lower values indicate smaller prediction error.",
    "mae_ranking": "Model ranking by MAE; lower values indicate smaller absolute prediction error.",
    "r2_ranking": "Model ranking by R²; higher values indicate greater explained variance.",
    "confusion_matrix": "Held-out classification counts underlying the reported performance metrics.",
    "roc_curve": "Held-out one-vs-rest class curves with macro- and micro-average discrimination when multiclass; binary runs show the single ROC.",
    "classification_metrics": "Six complementary held-out metrics summarize discrimination and class-detection performance for this model.",
    "classification_nested_cv": "Outer-fold classification performance from nested cross-validation.",
    "observed_predicted": "Held-out regression predictions compared with observed target values.",
    "residuals": "Residual structure for held-out regression predictions.",
    "regression_metrics": "Primary held-out regression metrics for this model.",
    "regression_nested_cv": "Outer-fold regression performance from nested cross-validation.",
    "learning_validation": "Training and validation behavior across the model's scientifically valid optimization or complexity progression.",
    "training_size": "Descriptive training-size diagnostics under the selected model configuration, not independent outer-fold performance estimates. VAE-family curves condition on development-fitted preprocessing.",
    "validation_curve": "Validation response across the recorded model diagnostic axis.",
    "optuna_history": "Optimization trajectory recorded during nested hyperparameter search.",
    "boosting_iteration": "Validation behavior across recorded boosting iterations.",
    "shap_beeswarm": "Contributions to the explained model output over the recorded explanation cohort.",
    "per_class_shap": "Mean signed SHAP effects identify proteins that increase or decrease prediction toward {class_name}.",
    "top_marker_stability": "Reproducibility of this model's highest-ranking biomarkers across repeated validation.",
    "global_stability": "Combined biomarker reproducibility across all executed predictive models. All matrix values are retained; dense axes display a representative subset of labels for readability.",
    "jaccard": "Fold-set overlap across all executed predictive models. An empty union is assigned zero by convention; this is not a measured rank correlation.",
    "rank_correlation": "Spearman agreement on shared proteins between successful folds. Fewer than two shared proteins or constant ranks give undefined (blank) correlations, not zero agreement. Mean correlations exclude undefined pairs; valid and undefined pair counts are recorded separately.",
    "biomarker_frequency": "Biomarker selection recurrence across all executed models and outer folds.",
    "consensus_ranking": "Support across evaluated selections; importance and rank use available numerical attribution.",
    "consensus_frequency": "Frequency and proportional support among models with evaluated feature selections.",
    "recommended": "Aligned evidence for the same suggested biomarkers: model importance, reproducibility, cross-model support, and the existing final recommendation score. Biomarkers retain the existing recommendation order.{note}",
    "ppi_standard": "The network displays proteins with at least one observed interaction under the applied PPI criteria. Biomarkers without qualifying interactions are omitted from the network visualization but remain part of the biomarker recommendation set; accession labels appear only when no Gene Symbol is available.",
    "ppi_expanded": "Selected proteins plus measured non-seed proteins with a prespecified seed-correlation threshold and a direct qualifying STRING interaction to that same seed. Recovered proteins remain visually secondary; accession labels appear only when no Gene Symbol is available.",
    "selected_coexpression": "Signed Spearman correlations between selected proteins and measured non-selected proteins. Only cells exceeding the strict absolute threshold are annotated; gray indicates undefined correlation.",
    "ppi_hubs": "Network degree, defined as the number of observed interactions, for proteins ordered by the existing production hub ranking. Numeric labels report degree.",
}

_GROUPED_SHAP_TITLE = "Average SHAP per Class (Grouped)"


def report_figure_caption(kind: str, **context: str) -> str:
    return FIGURE_CAPTIONS[kind].format(**context).strip()


def _is_report_png(path: str | Path | None) -> bool:
    return bool(path and Path(path).suffix.lower() == ".png" and Path(path).is_file())


class PDFReport(FPDF if FPDF is not None else object):
    def header(self):
        self.set_font("Arial", "B", 12)
        self.cell(0, 10, "BiomarkerML Publication Report", 0, 1, "C")
        self.ln(4)

    def section(self, title: str):
        self.add_page()
        self.set_font("Arial", "B", 24)
        self.cell(0, 14, title, 0, 1, "L")
        self.ln(3)

    def _full_width_text(self, height: float, content: str, *, align: str = "J") -> None:
        width = self.w - self.l_margin - self.r_margin
        if width <= 2 * self.c_margin:
            raise ValueError("PDF page margins leave no usable width for text.")
        self.set_x(self.l_margin)
        # Both backends advance Y; only fpdf2 defaults to leaving X at the right edge.
        self.multi_cell(width, height, content, align=align)
        self.set_x(self.l_margin)

    def title_line(self, title: str):
        self.set_font("Arial", "B", 14)
        self._full_width_text(8, title)
        self.ln(2)

    def text(self, text: str):
        self.set_font("Arial", size=10)
        self._full_width_text(6, text)
        self.ln(2)

    def add_image(self, img_path: str, title: str, caption: str) -> bool:
        if not _is_report_png(img_path):
            return False
        self.add_page()
        self.title_line(title)
        self.text(caption)
        try:
            self.image(img_path, x=10, y=self.get_y(), w=190)
            return True
        except RuntimeError:
            logging.warning("Failed to load image: %s", img_path)
            return False

    def add_table_page(self, title: str, df: pd.DataFrame, caption: str, *, max_rows: int = 12) -> None:
        if df.empty:
            return
        table = df.copy()
        columns = list(table.columns)
        usable_width = 190
        widths = _table_widths_from_data(table, usable_width)
        font_size = max(8.5, min(10.5, 70.0 / max(1, len(columns))))
        row_index = 0
        page_number = 1
        while row_index < len(table):
            self.add_page()
            self.title_line(title if page_number == 1 else f"{title} (continued)")
            self.text(caption)
            self._add_wrapped_table_row(columns, widths, font_size, bold=True)
            rows_on_page = 0
            while row_index < len(table) and rows_on_page < max_rows:
                values = [_format_table_value(table.iloc[row_index][column]) for column in columns]
                lines = _wrapped_table_lines(values, widths, font_size)
                row_height = max(5.2, 3.7 * max(len(cell_lines) for cell_lines in lines) + 1.0)
                if self.get_y() + row_height > 282 and rows_on_page:
                    break
                self._add_wrapped_table_row(values, widths, font_size, prepared_lines=lines)
                row_index += 1
                rows_on_page += 1
            page_number += 1

    def _add_wrapped_table_row(
        self,
        values: list[object],
        widths: list[float],
        font_size: float,
        *,
        bold: bool = False,
        prepared_lines: list[list[str]] | None = None,
    ) -> None:
        lines = prepared_lines or _wrapped_table_lines([str(value) for value in values], widths, font_size)
        line_height = 3.7
        row_height = max(5.2, line_height * max(len(cell_lines) for cell_lines in lines) + 1.0)
        x_start = 10.0
        y_start = self.get_y()
        self.set_font("Arial", "B" if bold else "", font_size)
        x = x_start
        for cell_lines, width in zip(lines, widths):
            self.rect(x, y_start, width, row_height)
            self.set_xy(x + 0.8, y_start + 0.6)
            self.multi_cell(max(1.0, width - 1.6), line_height, "\n".join(cell_lines), border=0)
            x += width
        self.set_xy(x_start, y_start + row_height)

    def add_key_value_page(self, title: str, rows: list[tuple[str, str]], caption: str) -> None:
        if not rows:
            return
        self.add_page()
        self.title_line(title)
        self.set_font("Arial", size=9.5)
        self._full_width_text(5.5, caption)
        self.ln(3)
        label_width = 58
        value_width = 122
        for label, value in rows:
            start_y = self.get_y()
            self.set_font("Arial", "B", 9.5)
            self.cell(label_width, 6, str(label), border=0)
            self.set_xy(10 + label_width, start_y)
            self.set_font("Arial", size=9.5)
            self.multi_cell(value_width, 6, str(value))
            self.ln(1)

    def add_compact_table(self, df: pd.DataFrame, *, x: float = 10, y: float | None = None, width: float = 190, max_rows: int = 12) -> float:
        if df.empty:
            return self.get_y()
        if y is not None:
            self.set_y(y)
        self.set_x(x)
        table = df.head(max_rows).copy()
        columns = list(table.columns)
        widths = _table_widths(columns, width)
        row_h = 5.2
        self.set_font("Arial", "B", 6.6)
        for column, column_width in zip(columns, widths):
            self.cell(column_width, row_h, _pdf_cell(str(column), 20), border=1)
        self.ln()
        self.set_font("Arial", size=6.6)
        for _, row in table.iterrows():
            self.set_x(x)
            for column, column_width in zip(columns, widths):
                self.cell(column_width, row_h, _pdf_cell(_format_table_value(row[column]), 20), border=1)
            self.ln()
        return self.get_y()

    def add_figure_pair_page(self, section: str, figures: list[tuple[str | None, str, str]]) -> None:
        if section == "Consensus Biomarkers":
            self.add_figure_grid_pages(section, figures, per_page=2)
            return
        existing = [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
        if not existing:
            return
        for index in range(0, len(existing), 2):
            pair = existing[index : index + 2]
            self.add_page()
            self.title_line(section)
            panel_y = max(34.0, self.get_y() + 2.0)
            positions = [(10, panel_y), (108, panel_y)] if len(pair) == 2 else [(34, panel_y)]
            for (path, title, caption), (x, y) in zip(pair, positions):
                self.set_xy(x, y)
                self.set_font("Arial", "B", 10)
                self.multi_cell(88, 5, title)
                self.set_x(x)
                self.set_font("Arial", size=7.5)
                self.multi_cell(88, 4, caption)
                try:
                    image_y = self.get_y() + 2.0
                    image_x, fitted_y, image_w, image_h = _fit_image_box(
                        path,
                        x,
                        image_y,
                        88,
                        max(24.0, 278.0 - image_y),
                    )
                    self.image(path, x=image_x, y=fitted_y, w=image_w, h=image_h)
                except RuntimeError:
                    logging.warning("Failed to load image: %s", path)

    def add_full_width_figure_pages(self, section: str, figures: list[tuple[str | None, str, str]]) -> None:
        existing = [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
        for path, title, caption in existing:
            grouped = title == _GROUPED_SHAP_TITLE
            wide_page = grouped or _wide_report_figure(section, title)
            layout = _coexpression_page_geometry(path) if section == "Selected Protein Coexpression" else None
            if layout:
                page_w, page_h = layout["page_inches"]
                self.add_page(format=(min(page_w, page_h) * 25.4, max(page_w, page_h) * 25.4), orientation="L" if page_w >= page_h else "P")
            elif grouped and _fpdf_supports_custom_pages():
                page_w, page_h = _grouped_shap_page_inches(path)
                self.add_page(format=(min(page_w, page_h) * 25.4, max(page_w, page_h) * 25.4),
                              orientation="L" if page_w >= page_h else "P")
            elif wide_page and _fpdf_supports_custom_pages():
                self.add_page(format=(330, 455), orientation="L")
            else:
                self.add_page(orientation="L" if wide_page else "P")
            self.title_line(section)
            self.set_font("Arial", "B", 11)
            self._full_width_text(5, title)
            self.set_font("Arial", size=10)
            self._full_width_text(4.5, caption)
            try:
                margin = 10 if wide_page else 12
                top = self.get_y() + 2
                x, y, width, height = _fit_image_box(path, margin, top, self.w - 2 * margin, self.h - top - 12)
                self.image(path, x=x, y=y, w=width, h=height)
            except RuntimeError:
                logging.warning("Failed to load image: %s", path)

    def add_suggested_biomarker_page(
        self,
        figure: tuple[str | None, str, str] | None,
        explanation: str | None,
    ) -> None:
        if not figure or not _is_report_png(figure[0]):
            return
        path, title, caption = figure
        self.add_page()
        self.title_line("Suggested Biomarkers")
        self.set_font("Arial", "B", 11)
        self._full_width_text(5, title)
        self.set_font("Arial", size=8.2)
        self._full_width_text(4.2, caption)
        image_y = self.get_y() + 2
        try:
            image_x, fitted_y, image_w, image_h = _fit_image_box(path, 10, image_y, 190, 174)
            self.image(path, x=image_x, y=fitted_y, w=image_w, h=image_h)
        except RuntimeError:
            logging.warning("Failed to load image: %s", path)
        if _is_report_png(explanation):
            try:
                image_x, fitted_y, image_w, image_h = _fit_image_box(explanation, 10, 224, 190, 58)
                self.image(explanation, x=image_x, y=fitted_y, w=image_w, h=image_h)
            except RuntimeError:
                logging.warning("Failed to load image: %s", explanation)

    def add_figure_grid_pages(self, section: str, figures: list[tuple[str | None, str, str]], *, per_page: int = 4) -> None:
        existing = [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
        if not existing:
            return
        for start in range(0, len(existing), per_page):
            chunk = existing[start : start + per_page]
            if section == "Consensus Biomarkers":
                if _fpdf_supports_custom_pages():
                    self.add_page(format=(297, 445), orientation="L")
                else:
                    self.add_page(orientation="L")
            else:
                self.add_page()
            self.title_line(section)
            slots = _model_page_slots(section, chunk)
            top = max(self.get_y() + 2, 32)
            for item, (x, y, width, height) in zip(chunk, slots):
                start_y = max(top, (1 - y - height) * self.h - 12)
                bottom = min(self.h - self.b_margin, (1 - y) * self.h)
                self._add_figure_panel(item, x=x * self.w, y=start_y,
                                       width=width * self.w, height=bottom - start_y)

    def add_model_interpretation_pages(self, section: str, figures: list[tuple[str | None, str, str]]) -> None:
        existing = _dedupe_figure_list(
            [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
        )
        if not existing:
            return
        overview, grouped, historical = _interpretation_page_items(existing)
        self.add_figure_grid_pages(section, overview[:3], per_page=3)
        if len(overview) > 3:
            self.add_figure_grid_pages(f"{section} (continued)", overview[3:], per_page=4)
        if grouped:
            self.add_full_width_figure_pages(f"{section}: Average SHAP per Class", grouped)
        elif historical:
            self.add_figure_grid_pages(f"{section}: Average SHAP per Class", historical, per_page=4)

    def _add_figure_panel(
        self,
        item: tuple[str, str, str],
        *,
        x: float,
        y: float,
        width: float,
        height: float,
    ) -> None:
        path, title, caption = item
        self.set_xy(x, y)
        self.set_font("Arial", "B", 10.5)
        self.multi_cell(width, 4.8, title)
        self.set_x(x)
        self.set_font("Arial", size=9)
        self.multi_cell(width, 4.2, caption)
        image_y = self.get_y() + 2
        try:
            remaining = y + height - image_y
            if remaining <= 0:
                logging.warning("No image space after panel caption: %s", path)
                return
            image_x, fitted_y, image_w, image_h = _fit_image_box(path, x, image_y, width, remaining)
            self.image(path, x=image_x, y=fitted_y, w=image_w, h=image_h)
        except RuntimeError:
            logging.warning("Failed to load image: %s", path)

    def add_benchmark_figure_page(
        self,
        section: str,
        primary: tuple[str | None, str, str] | None,
        rankings: list[tuple[str | None, str, str]],
    ) -> None:
        existing_rankings = [(path, title, caption) for path, title, caption in rankings if _is_report_png(path)]
        has_primary = bool(primary and _is_report_png(primary[0]))
        if not has_primary and not existing_rankings:
            return
        if has_primary and primary is not None:
            self.add_page()
            self.title_line(section)
            path, title, caption = primary
            self.set_xy(12, 34)
            self.set_font("Arial", "B", 11)
            self.multi_cell(184, 4.8, title)
            self.set_x(12)
            self.set_font("Arial", size=8.2)
            self.multi_cell(184, 4.2, caption)
            top = self.get_y() + 3
            x, y, width, height = _fit_image_box(path, 12, top, 186, self.h - top - 16)
            try:
                self.image(path, x=x, y=y, w=width, h=height)
            except RuntimeError:
                logging.warning("Failed to load image: %s", path)
        positions = [(10, 38, 88, 154), (108, 38, 88, 154), (59, 160, 88, 281)]
        for start in range(0, len(existing_rankings), len(positions)):
            self.add_page()
            self.title_line(f"{section}: Performance Ranking")
            for (path, title, caption), (x, y, width, bottom) in zip(existing_rankings[start:], positions):
                self.set_xy(x, y)
                self.set_font("Arial", "B", 9.5)
                self.multi_cell(width, 4.6, title)
                self.set_x(x)
                self.set_font("Arial", size=7.1)
                self.multi_cell(width, 3.8, caption)
                top = self.get_y() + 3
                image_x, image_y, image_w, image_h = _fit_image_box(path, x, top, width, bottom - top)
                try:
                    self.image(path, x=image_x, y=image_y, w=image_w, h=image_h)
                except RuntimeError:
                    logging.warning("Failed to load image: %s", path)


_REPORT_TASK_DIRS = (
    "workflow", "preprocess", "classification", "regression",
    "classification_shap", "regression_shap", "overall_benchmark",
    "biomarker_reliability", "coexpression", "ppi", "Final",
)


def _report_task_hint(filename: str) -> str | None:
    if filename.endswith("_result.png") or filename in {
        "exploratory_status.csv", "exploratory_warnings.csv",
        "feature_distribution.png", "correlation_heatmap.png", "missingness_landscape.png",
    }:
        return "preprocess"
    if filename.startswith("selected_coexpressed_") or filename == "selected_coexpression_manifest.json":
        return "coexpression"
    if filename == "workflow_manifest.csv":
        return "workflow"
    if filename in {"Stability.png", "Consensus.png", "Consensus_Support.png", "Suggested_Biomarkers.png", "Suggested_Biomarkers_Explanation.png"}:
        return "Final"
    if filename.startswith(("classification_model_", "regression_model_", "classification_best_model_", "regression_best_model_",
                            "classification_individual_", "regression_individual_", "classification_group_", "regression_group_")) or filename in {
        "overall_performance_summary.png", "all_models_roc_comparison.png",
        "macro_auc_ranking.png", "weighted_f1_ranking.png", "accuracy_ranking.png",
        "prediction_scatter_comparison.png", "rmse_ranking.png", "mae_ranking.png", "r2_ranking.png",
    }:
        return "overall_benchmark"
    if filename.startswith("ppi_") or filename == "hub_proteins.csv":
        return "ppi"
    if filename.startswith(("recommended_biomarkers", "recommended_group_", "consensus_", "biomarker_", "stability_", "jaccard_", "rank_correlation_")):
        return "biomarker_reliability"
    return None


def _report_search_dirs(task_hint: str | None) -> list[Path]:
    names = (task_hint,) if task_hint else _REPORT_TASK_DIRS
    directories = []
    for name in names:
        directory = Path(name)
        if not directory.is_dir():
            continue
        directories.append(directory)
        if name in {"classification", "regression", "classification_shap", "regression_shap", "Final"}:
            directories.extend(sorted(
                (child for child in directory.iterdir() if child.is_dir() and not child.name.startswith("_")),
                key=lambda child: str(child),
            ))
    directories.append(Path("."))
    return directories


def _same_report_content(paths: list[Path]) -> bool:
    def digest(path: Path) -> bytes:
        value = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                value.update(chunk)
        return value.digest()

    return len({digest(path) for path in paths}) <= 1


def _select_report_match(paths: list[Path], name: str) -> str | None:
    if not paths:
        return None
    if not _same_report_content(paths):
        raise ValueError(f"Ambiguous report artifact '{name}': {', '.join(map(str, paths))}")
    if all(path.suffix.lower() == ".png" for path in paths):
        from engines.report.publication_export import _merge_figure_members

        _merge_figure_members(paths[0], tuple(paths[1:]))
    return str(paths[0])


def _find_suffix(suffix: str, prefix: str | None = None) -> str | None:
    name = suffix.lstrip("_")
    hint = _report_task_hint(name)
    exact = f"{prefix}_{name}" if prefix else name
    candidates = [directory / exact for directory in _report_search_dirs(hint)]
    for path in candidates:
        if path.with_suffix(".figure-formats.json").is_file() and not path.is_file():
            raise ValueError(f"Declared report PNG is missing: {path}")
    matches = [path for path in candidates if path.is_file()]
    return _select_report_match(sorted(set(matches), key=str), suffix)


def _find_csv(filename: str, prefix: str | None = None) -> str | None:
    return _find_report_named_file(filename, prefix)


def _find_json(filename: str, prefix: str | None = None) -> str | None:
    return _find_report_named_file(filename, prefix)


def _find_png(filename: str, prefix: str | None = None) -> str | None:
    return _find_report_named_file(filename, prefix) if Path(filename).suffix.lower() == ".png" else None


def _final_figure_index_for_run(prefix: str | None, task: str | None, *, root=Path("Final")) -> pd.DataFrame | None:
    if not prefix:
        return None
    record = root / "Run_Identity.csv"
    if not record.is_file():
        return None
    identity = pd.read_csv(record, dtype=str, keep_default_na=False)
    if len(identity) != 1 or not {"RunPrefix", "Task"}.issubset(identity):
        raise ValueError(f"Invalid Final run identity: {record}")
    if identity["RunPrefix"].iat[0] != prefix or (task is not None and identity["Task"].iat[0] != task):
        return None
    if "FigureIndexSHA256" not in identity:
        return None  # An older Final directory alone is not verified evidence.
    digest = identity["FigureIndexSHA256"].iat[0]
    if not digest:
        raise ValueError(f"Missing Final figure integrity index digest: {record}")
    from engines.report.publication_export import _read_final_figure_index

    return _read_final_figure_index(root, expected_hash=digest)


def _verified_final_figure(prefix: str | None, relative: Path, *, task: str | None = None,
                           phase_input: Path | None = None, roc_input: Path | None = None,
                           root=Path("Final")) -> str | None:
    from engines.report.publication_export import _final_figure_errors

    index = _final_figure_index_for_run(prefix, task, root=root)
    if index is None:
        return None
    name = relative.as_posix()
    if name not in index.index:
        if (root / relative).exists():
            raise ValueError(f"Unindexed Final scientific figure: {relative}")
        return None
    row = index.loc[name]
    errors = _final_figure_errors(root, relative, row, prefix=prefix, task=task, phase_input=phase_input)
    if errors:
        raise ValueError("Invalid Final scientific figure: " + "; ".join(errors))
    if phase_input is not None and not row.get("PhaseSource"):
        return None
    if roc_input is not None:
        final_binding = row.get("ROCSource")
        declaration = roc_input.with_suffix(".figure-formats.json")
        source_record = _read_json(str(declaration)) if declaration.is_file() else {}
        if not isinstance(source_record, dict):
            raise ValueError(f"Invalid ROC source declaration: {declaration}")
        source_binding = source_record.get("roc_source")
        if ((json.loads(final_binding) if final_binding else None) != source_binding
                or source_binding is None and not _same_report_content([root / relative, roc_input])):
            raise ValueError(f"Stale Final ROC figure: {roc_input}")
    return str(root / relative)


def _find_report_named_file(filename: str, prefix: str | None) -> str | None:
    derived = {"consensus_biomarkers.csv": "consensus", "consensus_biomarker_summary.csv": "consensus",
               "consensus_group_biomarkers.csv": "consensus", "consensus_group_summary.csv": "consensus",
               "consensus_selected_model_stability.csv": "consensus", "recommended_biomarkers.csv": "recommendation"}
    if prefix and filename in derived and derived[filename] in _report_shap_derived_exclusions(prefix):
        return None
    directories = _report_search_dirs(_report_task_hint(filename))
    if prefix and Path(filename).suffix.lower() == ".png":
        from engines.report.publication_export import _source_file

        paths = [_source_file(directory, prefix, (filename,), exact_run=True) for directory in directories]
        return _select_report_match([path for path in paths if path is not None], f"{prefix}_{filename}")
    names = (f"{prefix}_{filename}",) if prefix else (filename,)
    for name in names:
        matches = [directory / name for directory in directories if (directory / name).is_file()]
        selected = _select_report_match(matches, name)
        if selected is not None:
            return selected
    task = _archived_report_task(Path("."), prefix) if prefix else None
    if task is None:
        return None
    relative = {
        "biomarker_stability_summary.csv": "SHAP/Stability_Summary.csv",
        "consensus_model_candidates.csv": "SHAP/Individual_Outer_Fold_Metrics.csv",
        "consensus_comparative_metrics.csv": "SHAP/Consensus_Valid_Fold_Metrics.csv",
        "consensus_group_summary.csv": "SHAP/Consensus_Group_Availability.csv",
        "consensus_biomarker_summary.csv": "SHAP/Biomarker_Analysis_Availability.csv",
        "consensus_biomarkers.csv": "SHAP/Consensus.csv",
        "consensus_selected_model_stability.csv": "SHAP/Selected_Model_Stability.csv",
        "recommended_biomarkers.csv": "SHAP/Suggested_Biomarkers.csv",
        "ppi_report.csv": "PPI/Network_Statistics.csv",
        "ppi_expansion_diagnostics.csv": "PPI/Network_Retrieval_Status.csv",
        "hub_proteins.csv": "PPI/Hub_Proteins.csv",
        "community_summary.csv": "PPI/Community_Summary.csv",
        f"{task}_model_comparison.csv": "Benchmark/Model_Comparison.csv",
        f"{task}_model_ranking.csv": "Benchmark/Model_Ranking.csv",
        f"{task}_individual_oof_metrics.csv": "Benchmark/Individual_OOF_Metrics.csv",
        f"{task}_group_oof_metrics.csv": "Benchmark/Verified_Group_OOF_Metrics.csv",
        f"{task}_descriptive_group_metrics.csv": "Benchmark/Descriptive_Group_Metrics.csv",
    }.get(filename)
    path = Path("Final") / relative if relative else None
    return str(path) if path is not None and path.is_file() else None


def _read_csv(path: str | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    try:
        from core.data_contracts import read_protein_evidence

        return read_protein_evidence(path)
    except Exception as exc:
        raise ValueError(f"Cannot read Report CSV '{path}': {exc}") from exc


def _read_json(path: str | None) -> dict:
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Cannot read Report JSON '{path}': {exc}") from exc


def _manifest_parameters(manifest: pd.DataFrame) -> dict[str, str]:
    if manifest.empty or "RecordType" not in manifest.columns:
        return {}
    parameters = manifest[manifest["RecordType"] == "Parameter"].copy()
    if not {"Name", "Value"}.issubset(parameters.columns):
        return {}
    return {str(row["Name"]): "" if pd.isna(row["Value"]) else str(row["Value"]) for _, row in parameters.iterrows()}


def _workflow_summary_table(prefix: str | None) -> pd.DataFrame:
    from core.execution_profile import OriginalAnalysis

    path = _find_csv("workflow_manifest.csv", prefix)
    manifest = _read_csv(path)
    if manifest.empty:
        original = _original_analysis_metadata(Path.cwd(), prefix) if prefix else OriginalAnalysis()
        if original.samples is None and original.features is None:
            return pd.DataFrame()
        return pd.DataFrame(_original_dimension_rows(original), columns=["Item", "Value"])
    required = {"RecordType", "Name", "Value"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Invalid workflow manifest '{path}': missing {sorted(required - set(manifest.columns))}")
    params = _manifest_parameters(manifest)
    root = Path(path).absolute().parent.parent if Path(path).parent.name == "workflow" else Path.cwd()
    original = (_workflow_analysis_dimensions(root, prefix, params, OriginalAnalysis(task=params.get("Task", "unknown")))
                if prefix else OriginalAnalysis())
    models = [model for model in params.get("Models", "").split(";") if model]
    runtime = _workflow_runtime(manifest)
    feature_selection = "Automatic" if params.get("FeatureSelection", "").lower() == "yes" else "No"
    rows = [
        ("Task", _format_summary_value(params.get("Task", "").title())),
        ("Dataset", _format_dataset_name(params, prefix)),
        *_original_dimension_rows(original),
        ("Models", _format_summary_value(len(models) if models else "")),
        ("Feature Selection", feature_selection),
        ("Nested Cross Validation", "Up to 5 outer and 5 inner folds; feasible counts vary by model"),
        ("Execution Profile", params.get("Profile", "")),
        ("Random Seed", _format_summary_value(params.get("Seed", str(DEFAULT_RANDOM_STATE)))),
        ("Recorded scientific stage runtime (excludes PDF)", runtime),
    ]
    return pd.DataFrame(rows, columns=["Item", "Value"])


def _format_dataset_name(params: dict[str, str], prefix: str | None) -> str:
    for key in ["Input", "WorkflowInput"]:
        value = params.get(key)
        if value:
            name = Path(value).name
            if name:
                return name
    if prefix:
        return str(prefix)
    return ""


def _original_dimension_rows(original):
    total = None if original.features is None or original.covariates is None else original.features + original.covariates
    return [(label, _format_summary_value(value) or "Unavailable")
            for label, value in (("Samples", original.samples), ("Original Protein Features", original.features),
                                 ("Original Covariates", original.covariates), ("Original Predictive Inputs", total))]


def _original_analysis_metadata(root: Path, prefix: str):
    from core.execution_profile import OriginalAnalysis
    from engines.report.publication_export import _report_model_key

    manifest = root / "workflow" / f"{prefix}_workflow_manifest.csv"
    if manifest.is_file():
        table = _read_csv(str(manifest))
        if not {"RecordType", "Name", "Value"}.issubset(table):
            return OriginalAnalysis()
        parameters = table[table["RecordType"].eq("Parameter")]
        if parameters["Name"].duplicated().any():
            raise ValueError(f"Duplicate workflow parameters: {manifest}")
        params = _manifest_parameters(table)
        if params.get("Prefix", prefix) != prefix:
            raise ValueError(f"Wrong workflow prefix: {manifest}")
        task = params.get("Task") or "unknown"
        names = [model.strip() for model in params.get("Models", "").split(";") if model.strip()]
        keys = [_report_model_key(name, task) for name in names] if task in {"classification", "regression"} else []
        models = tuple(dict.fromkeys(keys)) if all(keys) else ()
        return _workflow_analysis_dimensions(root, prefix, params, OriginalAnalysis(task=task, models=models))

    task = _archived_report_task(root, prefix)
    if task is not None:
        record = pd.read_csv(root / "Final" / "Run_Identity.csv", dtype=str, keep_default_na=False).iloc[0]
        counts = [record.get(name, "") for name in ("OriginalSamples", "OriginalMeasuredFeatures", "OriginalCovariates")]
        if any(value and not re.fullmatch(r"[0-9]+", value) for value in counts):
            raise ValueError("Invalid original dimensions in archived run identity.")
        models = tuple(filter(None, record.get("OriginalModels", "").split(";")))
        if models and (task not in {"classification", "regression"} or len(set(models)) != len(models)
                       or any(_report_model_key(model, task) != model for model in models)):
            raise ValueError("Invalid original model scope in archived run identity.")
        samples, features, covariates = (int(value) if value else None for value in counts)
        return OriginalAnalysis(samples, features, task or "unknown", models, covariates)
    return OriginalAnalysis()


def _workflow_analysis_dimensions(root, prefix, params, original):
    from dataclasses import replace
    from core.data_contracts import file_sha256

    candidates = [(root / "workflow" / "input" / f"{prefix}_input.csv", "Label")]
    statuses = (root / original.task / f"{prefix}_model_execution_status.csv"
                if original.task in {"classification", "regression"} else None)
    digest = None
    if statuses is not None and statuses.is_file():
        status = _read_csv(str(statuses))
        if "InputSHA256" in status:
            hashes = status["InputSHA256"].dropna().unique()
            if len(hashes) != 1 or not re.fullmatch(r"[0-9a-f]{64}", str(hashes[0])):
                logging.warning("Cannot establish one original input hash from %s", statuses)
                return original
            digest = hashes[0]
    label = params.get("Label") or "Label"
    for key, target in (("WorkflowInput", "Label"), ("Input", label)):
        if params.get(key):
            path = Path(params[key])
            candidates.append((path if path.is_absolute() else root / path, target))
    covariates = set(filter(None, params.get("Covariates", "").split(";")))
    categorical = set(filter(None, params.get("CategoricalCovariates", "").split(";")))
    metadata = root / "workflow" / f"{prefix}_workflow_manifest.json"
    roles = None
    if metadata.is_file():
        info = _read_json(str(metadata))
        if (not isinstance(info, dict) or info.get("model") != "workflow" or info.get("task") != original.task
                or not isinstance(info.get("input"), dict)
                or not isinstance(info.get("preprocessing"), dict)
                or not isinstance(info["preprocessing"].get("feature_roles"), dict)):
            raise ValueError(f"Invalid workflow feature role provenance: {metadata}")
        source_hash = info["input"].get("sha256")
        if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash) or (digest and digest != source_hash):
            raise ValueError(f"Contradictory workflow input hashes: {metadata}")
        digest, roles = source_hash, info["preprocessing"]["feature_roles"]
    for path, target in candidates:
        if not path.is_file():
            continue
        try:
            if digest is not None and file_sha256(path) != digest:
                logging.warning("Ignoring input that does not match this run's recorded model input: %s", path)
                continue
            columns = pd.read_csv(path, nrows=0).columns
            if target in columns:
                samples = len(pd.read_csv(path, usecols=[target]))
                identifiers = {"SampleID", target}
                if ("Covariates" not in params or not categorical <= covariates
                        or covariates & identifiers or not covariates <= set(columns)):
                    return replace(original, samples=samples)
                proteins = set(columns) - identifiers - covariates
                if roles is not None and (set(roles.get("biomarkers", ())) != proteins
                                          or set(roles.get("covariates", ())) != covariates
                                          or set(roles.get("categorical_covariates", ())) != categorical):
                    raise ValueError(f"Feature roles disagree with the verified workflow input: {path}")
                return replace(original, samples=samples, features=len(proteins), covariates=len(covariates))
        except (OSError, ValueError) as exc:
            logging.warning("Original analysis dimensions unavailable from %s: %s", path, exc)
    return original


def _format_summary_value(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    try:
        number = float(value)
        if number.is_integer():
            return f"{int(number)}"
    except Exception:
        pass
    return str(value)


def _workflow_runtime(manifest: pd.DataFrame) -> str:
    if manifest.empty or "RecordType" not in manifest.columns or "ElapsedTime" not in manifest.columns:
        return ""
    stages = manifest[manifest["RecordType"] == "Stage"]
    if "Name" in stages:
        stages = stages.loc[~stages["Name"].eq("PDF")]
    if "Status" in stages:
        stages = stages.loc[stages["Status"].isin(("PASS", "FAIL", "SKIPPED"))]
    seconds = sum(_elapsed_seconds(value) for value in stages["ElapsedTime"].dropna())
    if seconds <= 0:
        return ""
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _elapsed_seconds(value) -> int:
    parts = str(value).split(":")
    if len(parts) != 3:
        return 0
    try:
        hours, minutes, seconds = (int(float(part)) for part in parts)
        return hours * 3600 + minutes * 60 + seconds
    except Exception:
        return 0


def _table_widths(columns: list[str], total_width: float) -> list[float]:
    weights = [max(8, min(24, len(str(column)))) for column in columns]
    scale = total_width / sum(weights)
    return [weight * scale for weight in weights]


def _table_widths_from_data(df: pd.DataFrame, total_width: float) -> list[float]:
    weights = []
    for column in df.columns:
        lengths = [len(str(column))]
        lengths.extend(len(_format_table_value(value)) for value in df[column].head(50))
        representative = max(len(str(column)), float(np.percentile(lengths, 75))) if lengths else 8.0
        weights.append(max(7.0, min(32.0, representative)))
    scale = total_width / sum(weights)
    return [weight * scale for weight in weights]


def _wrapped_table_lines(values: list[object], widths: list[float], font_size: float) -> list[list[str]]:
    wrapped = []
    for value, width in zip(values, widths):
        # FPDF widths are millimetres; matplotlib table widths are points.
        character_width = font_size * (0.20 if width < 100 else 0.62)
        chars = max(4, int(width / max(1.0, character_width)))
        cleaned = re.sub(r";\s*", "; ", str(value).replace("\n", " ").strip())
        lines = textwrap.wrap(
            cleaned,
            width=chars,
            break_long_words=False,
            break_on_hyphens=False,
        )
        wrapped.append(lines or [""])
    return wrapped


def _pdf_cell(text: str, max_length: int) -> str:
    cleaned = text.replace("\n", " ").strip()
    return cleaned if len(cleaned) <= max_length else cleaned[: max_length - 3] + "..."


def _format_table_value(value) -> str:
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    try:
        number = float(value)
        if pd.notna(number):
            if number.is_integer():
                return str(int(number))
            return format_effect_value(number, digits=3) if abs(number) < 100 else f"{number:.2f}"
    except Exception:
        pass
    return "" if pd.isna(value) else str(value)


def _fit_image_box(path: str, x: float, y: float, width: float, height: float) -> tuple[float, float, float, float]:
    image_width = image_height = 1.0
    try:
        from PIL import Image

        with Image.open(path) as image:
            image_width, image_height = map(float, image.size)
    except Exception:
        pass
    scale = min(width / image_width, height / image_height)
    fitted_width = image_width * scale
    fitted_height = image_height * scale
    return (
        x + (width - fitted_width) / 2,
        y,
        fitted_width,
        fitted_height,
    )


def _coexpression_page_geometry(path):
    figure = Path(path)
    metadata = figure.with_suffix(".layout.json")
    if metadata.is_file():
        evidence = json.loads(metadata.read_text(encoding="utf-8"))
    else:
        metadata = figure.with_name("Heatmap_Layout.csv")
        if figure.name != "Coexpression_Heatmap.png" or not metadata.is_file():
            return None
        rows = pd.read_csv(metadata)
        required = {"WidthInches", "HeightInches", "AxisFontPt", "AnnotationFontPt", "ImageSHA256"}
        if len(rows) != 1 or not required.issubset(rows):
            raise ValueError(f"Invalid publication heatmap layout: {metadata}")
        row = rows.iloc[0]
        evidence = {"saved_inches": [row["WidthInches"], row["HeightInches"]],
                    "axis_font_pt": row["AxisFontPt"], "annotation_font_pt": row["AnnotationFontPt"],
                    "image_sha256": row["ImageSHA256"]}
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != evidence.get("image_sha256"):
        raise ValueError(f"Heatmap layout evidence does not match its image: {metadata}")
    width, height = evidence["saved_inches"]
    dimensions = np.asarray([width, height, evidence["axis_font_pt"], evidence["annotation_font_pt"]], dtype=float)
    if not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        raise ValueError(f"Invalid heatmap dimensions or text sizes: {metadata}")
    scale = 8.25 / min(evidence["axis_font_pt"], evidence["annotation_font_pt"])
    page = [max(16.54, width * scale + 0.8), max(11.69, height * scale + 2.2)]
    effective_scale = min((page[0] - 0.8) / width, (page[1] - 2.2) / height)
    return {"page_inches": page, "image_inches": [width * effective_scale, height * effective_scale],
            "effective_axis_font_pt": evidence["axis_font_pt"] * effective_scale,
            "effective_annotation_font_pt": evidence["annotation_font_pt"] * effective_scale}


def _exploratory_report_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    declaration = _find_csv("exploratory_status.csv", prefix)
    skipped = _find_csv("exploratory_warnings.csv", prefix)
    states = {}
    # The standalone CLI declares every scheduled method; workflow records skips only.
    for path, allowed in ((declaration, ("Completed", "Skipped")), (skipped, ("Skipped",))):
        if not path:
            continue
        status = _read_csv(path)
        if (not {"Method", "Status"}.issubset(status) or status["Method"].isna().any()
                or status["Method"].duplicated().any()
                or not status["Status"].isin((*allowed, "Unavailable", "unavailable", "structurally_unavailable")).all()):
            raise ValueError(f"Invalid exploratory status: {path}")
        for method, state in zip(status["Method"], status["Status"]):
            if states.setdefault(method, state) != state:
                raise ValueError(f"Conflicting exploratory status for {method}: {path}")
    items = []
    for method, label in (("pca", "PCA"), ("kpca", "Kernel PCA"), ("tsne", "t-SNE"), ("umap", "UMAP")):
        unavailable = (declaration or method in states) and states.get(method) != "Completed"
        image = None if unavailable else _find_suffix(f"_{method}_result.png", prefix)
        items.append((image, f"{label} Visualization", report_figure_caption(method)))
    return items


def _dataset_overview_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    source = _find_suffix("_missingness_landscape.png", prefix)
    published = _verified_final_figure(prefix, Path("Dataset/Missingness_Landscape.png"))
    if source and published and not _same_report_content([Path(source), Path(published)]):
        raise ValueError("Stale Final dataset missingness figure disagrees with current input evidence.")
    return [
        (_find_suffix("_feature_distribution.png", prefix), "Feature Distribution", report_figure_caption("dataset_distribution")),
        (_find_suffix("_correlation_heatmap.png", prefix), "Correlation Heatmap", report_figure_caption("dataset_correlation")),
        (published or source, "Feature Missingness Landscape", report_figure_caption("missingness_landscape")),
    ]


def _model_key(path: str, prefix: str | None, suffix: str) -> str:
    stem = Path(path).stem
    if prefix and stem.lower().startswith(prefix.lower() + "_"):
        stem = stem[len(prefix) + 1 :]
    suffix_stem = suffix[:-4] if suffix.endswith(".png") else suffix
    for variant in [suffix_stem, suffix_stem.lstrip("_")]:
        if variant and stem.lower().endswith(variant.lower()):
            return stem[: -len(variant)].rstrip("_")
    return stem


def _normalize_model_name(value: str) -> str:
    if str(value).strip().casefold() == "vaemlp_reg":
        return "mlpinvaereg"
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _pretty_model_name(value: str) -> str:
    names = {
        "RF": "Random Forest",
        "XGB": "XGBoost",
        "LGBM": "LightGBM",
        "LR": "Logistic Regression",
        "SVM": "SVM",
        "KNN": "KNN",
        "GNB": "GaussianNB",
        "NN": "Neural Network",
        "PLSDA": "PLSDA",
        "VAE": "VAE",
        "MLPVAE": "MLP-in-VAE",
        "RF_reg": "Random Forest Regression",
        "XGB_reg": "XGBoost Regression",
        "LGBM_reg": "LightGBM Regression",
        "SVM_reg": "SVR",
        "KNN_reg": "KNN Regression",
        "NN_reg": "Neural Network Regression",
        "PLS_reg": "PLS Regression",
        "VAE_reg": "VAE Regression",
        "MLPVAE_reg": "MLP-in-VAE Regression",
    }
    return names.get(str(value), str(value).replace("_", " ").title())


def _model_artifact_name(path: str, task: str) -> str | None:
    p = Path(path)
    task_dir = "classification" if task == "classification" else "regression"
    parts = [part.lower() for part in p.parts]
    if task_dir not in parts:
        return None
    parent = p.parent.name
    if parent.lower() in {task_dir, "overall_benchmark", "pdf_report", "workflow", "preprocess"}:
        return None
    return parent


def _ranking_order(prefix: str | None, task: str) -> list[str]:
    if not _has_benchmark_ranking(prefix, task):
        return []
    filename = "classification_model_ranking.csv" if task == "classification" else "regression_model_ranking.csv"
    ranking = _read_csv(_find_csv(filename, prefix))
    if ranking.empty or "Model" not in ranking.columns:
        return []
    if "Rank" in ranking.columns:
        ranking = ranking.sort_values("Rank")
    return [str(model) for model in ranking["Model"].dropna()]


def _is_regression_model_key(key: str) -> bool:
    return key.lower().endswith("_reg")


REPORT_MODEL_ALIASES = {
    "RF": {"RF", "random_forest"},
    "XGB": {"XGB", "xgboost"},
    "LGBM": {"LGBM", "lightgbm"},
    "LR": {"LR", "logistic_regression"},
    "SVM": {"SVM", "svm"},
    "KNN": {"KNN", "knn"},
    "GNB": {"GNB", "gaussiannb"},
    "NN": {"NN", "neural_network"},
    "PLSDA": {"PLSDA", "plsda"},
    "VAE": {"VAE", "vae"},
    "MLPVAE": {"MLPVAE", "vaemlp", "MLP_in_VAE"},
    "RF_reg": {"RF_reg", "Random_Forest_reg"},
    "XGB_reg": {"XGB_reg", "XGBoost_reg"},
    "LGBM_reg": {"LGBM_reg", "LightGBM_reg"},
    "SVM_reg": {"SVM_reg"},
    "KNN_reg": {"KNN_reg"},
    "NN_reg": {"NN_reg", "Neural_Network_reg"},
    "PLS_reg": {"PLS_reg"},
    "VAE_reg": {"VAE_reg", "VAE_MLP_reg", "vae_reg"},
    "MLPVAE_reg": {"MLPVAE_reg", "MLP_in_VAE_reg", "vaemlp_reg"},
}


def _model_aliases_for_report(model: str) -> set[str]:
    aliases = {str(model)}
    normalized = _normalize_model_name(model)
    for key, values in REPORT_MODEL_ALIASES.items():
        normalized_values = {_normalize_model_name(value) for value in values | {key}}
        if normalized in normalized_values:
            aliases.update(values)
            aliases.add(key)
    return {_normalize_model_name(value) for value in aliases}


def _path_stem_without_prefix(path: str | Path, prefix: str | None) -> str:
    stem = Path(path).stem
    if prefix and stem.lower().startswith(prefix.lower() + "_"):
        stem = stem[len(prefix) + 1 :]
    return stem


def _model_key_for_suffix(path: str | Path, prefix: str | None, suffix: str) -> str:
    stem = _path_stem_without_prefix(path, prefix)
    suffix_stem = suffix[:-4] if suffix.endswith(".png") else suffix
    for variant in [suffix_stem, suffix_stem.lstrip("_")]:
        if variant and stem.lower().endswith(variant.lower()):
            return stem[: -len(variant)].rstrip("_")
    return stem


def _path_matches_model(path: str | Path, prefix: str | None, model: str, suffix: str) -> bool:
    return _normalize_model_name(_model_key_for_suffix(path, prefix, suffix)) in _model_aliases_for_report(model)


def _has_benchmark_ranking(prefix: str | None, task: str) -> bool:
    from engines.report.publication_export import _verify_benchmark_tables

    summary = _read_json(_find_json(f"{task}_best_model_summary.json", prefix))
    return _verify_benchmark_tables(summary, prefix, task, lambda name: _find_csv(name, prefix))


def _benchmark_paths(prefix: str | None, task: str) -> dict[str, str | None]:
    if task == "classification":
        return {
            "comparison_csv": _find_csv("classification_model_comparison.csv", prefix),
            "ranking_csv": _find_csv("classification_model_ranking.csv", prefix),
            "summary_json": _find_json("classification_best_model_summary.json", prefix),
            "performance_summary": _find_png("overall_performance_summary.png", prefix),
            "roc": _find_png("all_models_roc_comparison.png", prefix),
            "macro_auc": _find_png("macro_auc_ranking.png", prefix),
            "weighted_f1": _find_png("weighted_f1_ranking.png", prefix),
            "accuracy": _find_png("accuracy_ranking.png", prefix),
        }
    return {
        "comparison_csv": _find_csv("regression_model_comparison.csv", prefix),
        "ranking_csv": _find_csv("regression_model_ranking.csv", prefix),
        "summary_json": _find_json("regression_best_model_summary.json", prefix),
        "performance_summary": _find_png("overall_performance_summary.png", prefix),
        "scatter": _find_png("prediction_scatter_comparison.png", prefix),
        "rmse": _find_png("rmse_ranking.png", prefix),
        "mae": _find_png("mae_ranking.png", prefix),
        "r2": _find_png("r2_ranking.png", prefix),
    }


def _benchmark_figure_items(prefix: str | None, task: str) -> list[tuple[str | None, str, str]]:
    paths = _benchmark_paths(prefix, task)
    if not _has_benchmark_ranking(prefix, task):
        return []
    if not any(paths.get(key) for key in ("comparison_csv", "ranking_csv", "summary_json")):
        return []
    archived = bool(prefix) and _archived_report_task(Path("."), prefix) == task

    def figure(key, filename):
        if key == "roc":
            return _verified_final_figure(prefix, Path("Benchmark") / filename, task=task) or paths[key]
        return paths[key] or (_verified_final_figure(prefix, Path("Benchmark") / filename, task=task) if archived else None)

    return [
        (figure("performance_summary", "overall_performance_summary.png"), "Overall Performance",
         report_figure_caption(f"{task}_benchmark")),
        ((figure("roc", "all_models_roc_comparison.png"), "All-model ROC Comparison", report_figure_caption("roc_comparison"))
         if task == "classification" else
         (figure("scatter", "prediction_scatter_comparison.png"), "Prediction Scatter Comparison", report_figure_caption("prediction_comparison"))),
    ]


def _benchmark_table_for_report(df: pd.DataFrame, task: str) -> pd.DataFrame:
    if df.empty:
        return df
    columns = (
        ["Model", "Accuracy", "Weighted F1", "OOF AUC", "OOF Micro AUC", "MeanFold AUC", "SDFold AUC", "Macro AUC", "Micro AUC", "Sensitivity", "Specificity"]
        if task == "classification"
        else ["Model", "RMSE", "MAE", "R2", "MeanFold RMSE", "MeanFold MAE", "MeanFold R2"]
    )
    out = df[[column for column in [*columns, "EvaluatedSamples", "EvaluatedFolds"] if column in df.columns]].copy()
    return out.rename(columns={"R2": "R²", "EvaluatedSamples": "OOF Samples", "EvaluatedFolds": "OOF Folds"})


def _benchmark_ranking_for_report(df: pd.DataFrame, task: str) -> pd.DataFrame:
    if df.empty:
        return df
    columns = (
        ["Rank", "Model", "OOF AUC", "Macro AUC", "Weighted F1", "Accuracy", "OOF Micro AUC", "Micro AUC", "MeanFold AUC", "SDFold AUC"]
        if task == "classification"
        else ["Rank", "Model", "RMSE", "MAE", "R2"]
    )
    out = df[[column for column in columns if column in df.columns]].copy()
    return out.rename(columns={"R2": "R²"})


def _structured_model_pages(prefix: str | None, task: str) -> dict[str, dict[str, list[tuple[str, str, str]]]]:
    from engines.report.publication_export import (
        _file_digest, _group_model_sources, _model_diagnostic_sources, _model_sources, _source_file, audit_diagnostic_separation,
    )

    if task == "classification":
        specs = {
            "page1": [
                ("_confusion_matrix.png", "Confusion Matrix", report_figure_caption("confusion_matrix")),
                ("_roc_curve.png", "ROC Curve", report_figure_caption("roc_curve")),
            ],
            "page2": [
                ("_publication_metrics.png", "Evaluation Metrics", report_figure_caption("classification_metrics")),
                ("_nested_cv_f1_auc.png", "Nested Cross Validation", report_figure_caption("classification_nested_cv")),
            ],
            "diagnostics": [
                ("_learning_curve.png", "Learning Curve", report_figure_caption("learning_validation")),
                ("_training_size_curve.png", "Training Size Diagnostic", report_figure_caption("training_size")),
            ],
        }
    else:
        specs = {
            "page1": [
                ("_overall_prediction.png", "Observed vs Predicted", report_figure_caption("observed_predicted")),
                ("_predictions.png", "Observed vs Predicted", report_figure_caption("observed_predicted")),
                ("_overall_residuals.png", "Residual Plot", report_figure_caption("residuals")),
                ("_residuals.png", "Residual Plot", report_figure_caption("residuals")),
            ],
            "page2": [
                ("_pooled_oof_metrics.png", "Evaluation Metrics", "Metrics computed on pooled held-out predictions."),
                ("_metrics_line_plot.png", "Nested Cross Validation", report_figure_caption("regression_nested_cv")),
                ("_metrics_over_folds.png", "Nested Cross Validation", report_figure_caption("regression_nested_cv")),
            ],
            "diagnostics": [
                ("_learning_curve.png", "Learning Curve", report_figure_caption("learning_validation")),
                ("_training_size_curve.png", "Training Size Diagnostic", report_figure_caption("training_size")),
                ("_validation_curve.png", "Validation Curve", report_figure_caption("validation_curve")),
                ("_optuna_optimization_history.png", "Optuna Optimization History", report_figure_caption("optuna_history")),
                ("_boosting_iteration.png", "Boosting Iteration Diagnostic", report_figure_caption("boosting_iteration")),
            ],
        }
    specs["missingness"] = [
        ("_missingness_landscape.png", "Model Input Missingness", "Descriptive missingness of the input biomarkers for this model."),
        ("_missingness_retention_stability.png", "Fold-local Feature Retention", report_figure_caption("missingness_retention")),
    ]
    specs["evaluation"] = [("_mean_fold_metrics.png", "Mean Outer-Fold Metrics",
                            "Arithmetic means across each metric's valid outer folds; not pooled OOF scores.")]
    model_dirs = _model_sources(Path("."), task, prefix) if prefix else []
    groups = _group_model_sources(model_dirs, task, prefix)
    owners = {directory: owner for owner, directories in groups.items() for directory in directories}
    for model_dir, directories in groups.items():
        audit_diagnostic_separation(model_dir, prefix, directories=directories)
    from engines.report.publication_export import _model_export_name

    publication_names = {
        "_roc_curve.png": "ROC.png",
        "_publication_metrics.png": "Evaluation_Metrics.png",
        "_pooled_oof_metrics.png": "Evaluation_Metrics.png",
        "_mean_fold_metrics.png": "Mean_Fold_Metrics.png",
        "_missingness_landscape.png": "Missingness_Landscape.png",
        "_missingness_retention_stability.png": "Missingness_Retention_Stability.png",
    }
    metric_tables = {
        "_publication_metrics.png": "_publication_metrics.csv",
        "_pooled_oof_metrics.png": "_final_validation_metrics.csv",
        "_mean_fold_metrics.png": "_mean_fold_metrics.csv",
    }
    pages: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
    for page, page_specs in specs.items():
        for suffix, title, caption in page_specs:
            if not prefix:
                continue
            sources = _model_diagnostic_sources(model_dirs, prefix, suffix)
            items = []
            for model_dir in model_dirs:
                source = sources.get(model_dir)
                options = {"roc_input": source} if source is not None and suffix == "_roc_curve.png" else {}
                published = (_verified_final_figure(prefix, Path(_model_export_name(owners[model_dir], task))
                                                    / publication_names[suffix], task=task, **options)
                             if suffix in publication_names else None)
                if published and source is not None and suffix.startswith("_missingness_"):
                    if not _same_report_content([source, Path(published)]):
                        raise ValueError(f"Stale Final model missingness figure: {source}")
                if published and suffix in metric_tables:
                    current = _source_file(model_dir, prefix, (metric_tables[suffix],), model=model_dir.name)
                    if current is not None and _file_digest(current) != _file_digest(Path(published).with_suffix(".csv")):
                        raise ValueError(f"Stale Final evaluation metrics: {current}")
                if not published and source is not None and suffix in metric_tables:
                    data = _source_file(model_dir, prefix, (metric_tables[suffix],), model=model_dir.name)
                    record = source.with_suffix(".figure-formats.json")
                    if data is None or not record.is_file():
                        continue  # Final recovery can redraw verified tables; no unbound metric panel here.
                    digest = json.loads(record.read_text(encoding="utf-8")).get("metric_table_sha256")
                    if digest is None:
                        continue
                    if digest != _file_digest(data):
                        raise ValueError(f"Report metric figure does not match its scientific table: {source}")
                if published or source is not None:
                    items.append((published or str(source), owners[model_dir].name, source))
            for path, model_name, source in items:
                phased_neural = (task == "classification" and str(model_name).lower() == "vae") or (
                    task == "regression" and _normalize_model_name(model_name) in {"vaereg", "mlpvaereg", "vaemlpreg", "mlpinvaereg"}
                )
                if phased_neural and suffix == "_learning_curve.png":
                    curated = _verified_final_figure(prefix, Path(_model_export_name(Path(model_name), task))
                                                      / "Learning_Curve.png", task=task, phase_input=source)
                    path = curated or _vae_phase_report_figure(str(source), task=task)
                artifact_title = _learning_progression_report_title(path, title)
                pages.setdefault(model_name, {section: [] for section in specs})
                if path not in [item[0] for item in pages[model_name][page]]:
                    pages[model_name][page].append((path, artifact_title, caption))
    if prefix:
        from engines.report.publication_export import _report_model_key, _shap_model_names

        existing = {_report_model_key(name, task) for name in pages}
        for model in _shap_model_names(Path("."), prefix, task):
            if model not in existing:
                pages[model] = {section: [] for section in specs}
        if _archived_report_task(Path("."), prefix) == task:
            from core.task_interfaces import supported_models
            from engines.report.publication_export import _archived_model_folder

            index = _final_figure_index_for_run(prefix, task)
            names = {
                **publication_names,
                "_confusion_matrix.png": "Confusion_Matrix.png", "_roc_curve.png": "ROC.png",
                "_overall_prediction.png": "Observed_vs_Predicted.png", "_overall_residuals.png": "Residuals.png",
                "_nested_cv_f1_auc.png": "Nested_Cross_Validation.png", "_metrics_line_plot.png": "Nested_Cross_Validation.png",
                "_learning_curve.png": "Learning_Curve.png", "_training_size_curve.png": "Training_Size_Diagnostic.png",
                "_validation_curve.png": "Validation_Curve.png", "_optuna_optimization_history.png": "Optuna_Optimization_History.png",
                "_boosting_iteration.png": "Boosting_Iteration.png",
            }
            for model in supported_models(task):
                folder = _archived_model_folder(index, model, task)
                if folder is None:
                    continue
                pages[model] = {section: [] for section in specs}
                for section, entries in specs.items():
                    for suffix, title, caption in entries:
                        if suffix in names:
                            path = _verified_final_figure(prefix, folder / names[suffix], task=task)
                            if path:
                                pages[model][section].append((path, title, caption))
    order = {_normalize_model_name(model): index for index, model in enumerate(_ranking_order(prefix, task))}
    return dict(
        sorted(
            pages.items(),
            key=lambda item: (order.get(_normalize_model_name(item[0]), 10_000), item[0].lower()),
        )
    )


def _model_interpretability_items(prefix: str | None, model: str, task: str, *,
                                  isolate=False) -> list[tuple[str, str, str]]:
    from core.overall_benchmark import _model_identity
    from engines.report.publication_export import _file_digest, _model_shap_source, _rejected_report_shap_models, _shap_blocked

    seen: set[str] = set()
    directional = {}
    rejected = (_rejected_report_shap_models(Path.cwd(), prefix, task, model=model, strict_display=not isolate,
                                             directional_sources=directional if task == "classification" else None)
                if prefix else set())
    items = []
    grouped = None
    if (prefix and task == "classification" and not _shap_blocked(rejected, model, "global")
            and not _shap_blocked(rejected, model, "top")):
        try:
            folder = _report_final_model_folder(prefix, model, task)
            relative = folder / "Grouped_Average_SHAP.png"
            grouped = _verified_final_figure(prefix, relative, task=task)
            if grouped:
                binding = json.loads(_final_figure_index_for_run(prefix, task).loc[relative.as_posix(), "GroupedSHAPSource"])
                top = _model_shap_source(Path("classification_shap") / model, prefix, ("_top_shap_biomarkers.csv",))
                if top is not None and _file_digest(top) != binding["top_sha256"]:
                    raise ValueError("Grouped SHAP no longer matches the current global Top SHAP ranking.")
                for _, record in directional.get(_model_identity(model), ()):
                    source = record["shap_evidence"]
                    if (binding["table_sha256"], binding["cohort_sha256"], binding["fit_sha256"]) != (
                            source["table_sha256"], source["cohort"]["sha256"], source["fitted_manifest"]["sha256"]):
                        raise ValueError("Grouped SHAP no longer matches the current explanation cohort.")
        except (ValueError, OSError) as exc:
            if not isolate:
                raise
            grouped = None
            warnings.warn(f"Rejected grouped SHAP figure; retaining separate valid evidence: {exc}",
                          RuntimeWarning, stacklevel=2)
        if grouped:
            items.append((grouped, _GROUPED_SHAP_TITLE,
                          "Mean signed SHAP over the same explanation cohort for each output; rows follow global Top SHAP rank."))
    for component in ("beeswarm", "class"):
        if component == "class" and (task != "classification" or grouped):
            continue
        if _shap_blocked(rejected, model, component):
            continue
        for prefer_final in (True, False):
            try:
                if component == "beeswarm":
                    items.extend(_model_shap_items(prefix, model, task, prefer_final=prefer_final))
                else:
                    items.extend(_model_per_class_shap_items(prefix, model, seen, prefer_final=prefer_final,
                                                              isolate=isolate))
                break
            except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
                if not isolate:
                    raise
                warnings.warn(f"{prefix}/{task}/{model}: rejected SHAP {component}: {exc}",
                              RuntimeWarning, stacklevel=2)
                if not Path("Final").is_dir():
                    break
    items.extend(_model_stability_items(prefix, model, seen))
    if prefix and not _shap_blocked(rejected, model, "global") and not _shap_blocked(rejected, model, "top"):
        folder = _report_final_model_folder(prefix, model, task)
        for name, caption in (("Top_SHAP_Biomarkers", "Top global SHAP importance for this fitted model."),
                              ("Top_Biomarker_Importance", "Top model-specific importance; not SHAP.")):
            try:
                path = _verified_final_figure(prefix, folder / f"{name}.png", task=task)
            except (ValueError, OSError) as exc:
                if not isolate:
                    raise
                warnings.warn(f"Rejected independent global importance figure: {exc}", RuntimeWarning, stacklevel=2)
                continue
            if path:
                items.append((path, name.replace("_", " "), caption))
    return items


def _model_shap_items(prefix, model, task, *, prefer_final=True):
    from core.shap_plotting import read_shap_device_record, require_shap_device_binding
    from engines.report.publication_export import _file_digest, _model_shap_source, _source_file, _validate_report_shap_fit

    items: list[tuple[str, str, str]] = []
    if prefix:
        if prefer_final:
            relative = _report_final_model_folder(prefix, model, task) / "Official_SHAP_Beeswarm.png"
            published = _verified_final_figure(prefix, relative, task=task)
        else:
            published = None
        root = Path(f"{task}_shap")
        directories = [root, *(path for path in root.glob("*/") if
                               _normalize_model_name(path.name) in _model_aliases_for_report(model))]
        resolved = _model_shap_source(root / model, prefix, ("_shap_summary_beeswarm.png",))
        source = str(resolved) if resolved is not None else None
        path = published or source
        if path:
            if published:
                row = _final_figure_index_for_run(prefix, task).loc[relative.as_posix()]
                field = row.get("SHAPOutput", "")
                scope = json.loads(field) if field else None
                snapshot_binding = json.loads(row.get("SHAPEvidence") or "{}")
                require_shap_device_binding(read_shap_device_record(root, prefix, model),
                                            snapshot_binding.get("fitted_manifest"), relative,
                                            table_digest=snapshot_binding.get("table_sha256"))
                if source is None and row.get("SHAPEvidence"):
                    binding = snapshot_binding
                    fit = binding.get("fitted_manifest")
                    _validate_report_shap_fit(Path.cwd(), prefix, task, model, _model_aliases_for_report(model),
                                              [fit] if fit is not None else [])
                    for directory in directories:
                        table = _source_file(directory, prefix, ("_shap_values.csv",), model=model)
                        if table and binding.get("table_sha256") and _file_digest(table) != binding["table_sha256"]:
                            raise ValueError(f"Final SHAP figure no longer matches the current attribution table: {table}")
                elif source and row.get("SHAPEvidence"):
                    current = Path(source).with_suffix(".figure-formats.json")
                    record = _read_json(str(current) if current.is_file() else None)
                    if record.get("shap_evidence") != json.loads(row["SHAPEvidence"]) or record.get("shap_output") != scope:
                        raise ValueError(f"Final SHAP figure no longer matches the current attribution source: {source}")
            else:
                declaration = Path(source).with_suffix(".figure-formats.json")
                record = _read_json(str(declaration) if declaration.is_file() else None)
                scope = record.get("shap_output")
                snapshot_binding = record.get("shap_evidence") or {}
            caption = report_figure_caption("shap_beeswarm")
            if scope is not None:
                if not isinstance(scope, dict) or scope.get("task") != task:
                    raise ValueError(f"Incorrect task in SHAP output evidence for {path}.")
                if task == "classification":
                    name = scope.get("class")
                    if scope.get("scope") != "one_class" or not isinstance(name, str) or not name:
                        raise ValueError(f"Invalid class identity in SHAP output evidence for {path}.")
                    output = {"predict_proba": "predict_proba", "tree_explainer_default": "the tree explainer's native output",
                              "linear_explainer_default": "the linear explainer's native output",
                              "classification_probability": "class probability",
                              "classification_raw_margin": "raw decision margin",
                              "classification_decision_logit": "linear decision logit",
                              "classification_probability_conditional_latent": "class probability conditional on a fixed latent draw",
                              }.get(scope.get("output"))
                    if output is None:
                        raise ValueError(f"Invalid explained output in SHAP evidence for {path}.")
                    caption += f" Displayed class: {name}; explained output: {output}."
                elif scope.get("output") == "regression_prediction_conditional_latent":
                    caption += " Explained output: regression prediction conditional on a fixed latent draw."
                if scope.get("display_features") == "biomarkers_only":
                    caption += " Only biomarker features are shown; full-model evidence retains covariate contributions."
                else:
                    caption += " Historical display; a protein-only feature scope was not declared."
                sampling = (snapshot_binding.get("cohort", {}).get("explainer") or {}).get("sampling")
                if sampling:
                    labels = {"class-proportional-v1": "class-proportional sampling",
                              "vae-class-proportional-v1": "class-proportional sampling",
                              "target-quantile-v1": "target-quantile sampling",
                              "vae-target-quantile-v1": "target-quantile sampling",
                              "uniform-no-target-v1": "uniform sampling; historical targets unavailable"}
                    if (not isinstance(sampling, dict) or not isinstance(sampling.get("policy"), str)
                            or sampling["policy"] not in labels or type(sampling.get("explanation_rows")) is not int
                            or sampling["explanation_rows"] < 1):
                        raise ValueError(f"Invalid archived SHAP sampling declaration: {path}")
                    caption += f" Cohort: {sampling['explanation_rows']} rows ({labels[sampling['policy']]})."
                if published and scope.get("evidence_scope") == "complete_explanation_cohort" and source is None:
                    caption += " Archived figure; the original explanation cohort is not available here for re-verification."
            items.append((path, "Official SHAP Beeswarm", caption))
    return items


def _model_per_class_shap_items(prefix: str | None, model: str, seen: set[str], *,
                                prefer_final=True, isolate=False) -> list[tuple[str, str, str]]:
    from core.data_contracts import read_per_class_shap_evidence
    from core.shap_plotting import read_shap_device_record
    from engines.report.publication_export import _file_digest, _final_figure_errors, _merge_figure_members, _shap_owner_matches

    items = {}
    tables = {}
    ambiguous = set()
    aliases = _model_aliases_for_report(model)
    source_directories = _report_search_dirs("classification_shap")
    paths = sorted(path for directory in source_directories for path in directory.glob("*.png"))
    replacements = {}
    index = _final_figure_index_for_run(prefix, "classification") if prefer_final else None
    if index is not None:
        curated = _report_final_model_folder(prefix, model, "classification") / "Per_Class_SHAP"
        for name, row in index.iterrows():
            relative = Path(name)
            if relative.parent != curated:
                continue
            try:
                errors = _final_figure_errors(Path("Final"), relative, row, prefix=prefix, task="classification")
                if errors:
                    raise ValueError("Invalid Final scientific figure: " + "; ".join(errors))
                if row.get("ClassSource"):
                    binding = json.loads(row["ClassSource"])
                    digest = binding.get("source_sha256")
                    if digest:
                        sources = [directory / binding["table"] for directory in source_directories if
                                   directory.parent.name != "classification_shap"
                                   or _normalize_model_name(directory.name) in aliases]
                        if any(path.is_file() and _file_digest(path) != digest for path in sources):
                            raise ValueError(f"Final per-class SHAP does not match its current scientific source: {relative}")
                if prefix and read_shap_device_record(Path("classification_shap"), prefix, model) is not None:
                    if not row.get("ClassSource") or not digest or not any(path.is_file() for path in sources):
                        raise ValueError(f"No verified current per-class source for archived SHAP: {relative}")
                replacements[relative.name] = Path("Final") / relative
            except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
                if not isolate:
                    raise
                warnings.warn(f"Rejected per-class SHAP figure {relative}: {exc}", RuntimeWarning, stacklevel=2)
                continue
    paths = [path for path in paths if path.name not in replacements] + list(replacements.values())
    class_sources = {}
    for path in paths:
        lower = path.name.lower()
        if not lower.endswith(".png") or "_per_class_shap_" not in lower:
            continue
        if prefix and not lower.startswith(prefix.lower() + "_"):
            continue
        stem = _path_stem_without_prefix(path, prefix)
        if "_per_class_shap_" not in stem:
            continue
        model_key, class_name = stem.split("_per_class_shap_", 1)
        if prefix and not _shap_owner_matches(path.parent, path.stem.split("_per_class_shap_", 1)[0], prefix):
            continue
        if _normalize_model_name(model_key) not in aliases:
            continue
        key = str(path)
        if key in seen:
            continue
        try:
            if path.parent.parent.name == "classification_shap" and _normalize_model_name(path.parent.name) not in aliases:
                raise ValueError(f"Wrong model directory for per-class SHAP artifact '{path}'.")
            pair = path.with_name(path.stem.removesuffix("_" + class_name) + ".csv")
            if not pair.is_file():
                global_path = pair.with_name(pair.name.removesuffix("_per_class_shap.csv") + "_shap_values.csv")
                global_table = _read_csv(str(global_path)) if global_path.is_file() else pd.DataFrame()
                if {"Model", "Task", "IsTrueSHAP", "AttributionScale"}.issubset(global_table) and (
                        global_table["IsTrueSHAP"].astype(str).str.casefold().eq("true").any()):
                    raise ValueError(f"Missing current per-class SHAP evidence: '{pair}'.")
                continue  # An orphan historical image cannot establish a class identity.
            if path.name not in replacements:
                _merge_figure_members(path, ())
            if pair not in tables:
                tables[pair] = read_per_class_shap_evidence(pair)
            table = tables[pair]
            if "ClassFigureKey" in table:
                matches = table.loc[table["ClassFigureKey"].eq(class_name), "ClassName"].drop_duplicates()
                if len(matches) != 1 or pd.isna(matches.iloc[0]):
                    raise ValueError(f"Missing or ambiguous SHAP figure class identity for '{path}'.")
                display_class = str(matches.iloc[0])
            else:
                labels = table["ClassName"].drop_duplicates().tolist()
                matches = [label for label in labels if _normalize_model_name(label) == _normalize_model_name(class_name)]
                if len(matches) != 1:
                    raise ValueError(f"Missing or ambiguous historical SHAP figure class identity for '{path}'.")
                display_class = matches[0]
        except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
            if not isolate:
                raise
            warnings.warn(f"Rejected per-class SHAP figure {path}: {exc}", RuntimeWarning, stacklevel=2)
            continue
        if display_class in ambiguous:
            continue
        if display_class in class_sources:
            prior_figure, prior_table = class_sources[display_class]
            try:
                if not _same_report_content([prior_figure, path]) or not _same_report_content([prior_table, pair]):
                    raise ValueError(f"Ambiguous report artifact for {model}/{display_class}: '{prior_figure}', '{path}'")
                _merge_figure_members(prior_figure, (path,))
            except (ValueError, RuntimeError, OSError, EOFError, BadZipFile) as exc:
                if not isolate:
                    raise
                ambiguous.add(display_class)
                items.pop(display_class)
                warnings.warn(f"Rejected per-class SHAP figure {path}: {exc}", RuntimeWarning, stacklevel=2)
            continue
        class_sources[display_class] = path, pair
        title = f"Average SHAP per Class: {display_class}"
        caption = report_figure_caption("per_class_shap", class_name=display_class)
        interpretation = _per_class_shap_interpretation(path, display_class, table=table, source_path=pair)
        if interpretation:
            caption = f"{caption} {interpretation}"
        items[display_class] = (str(path), title, caption)
    seen.update(item[0] for item in items.values())
    return list(items.values())


def _per_class_shap_interpretation(
    path: str | Path, class_name: str, *, table: pd.DataFrame | None = None, source_path: Path | None = None,
) -> str:
    """Summarize existing signed SHAP effects for a concise report caption."""
    figure = Path(path)
    marker = "_per_class_shap_"
    figure_prefix = figure.name.split(marker, 1)[0] if marker in figure.name else ""
    matching_table = source_path or (figure.parent / f"{figure_prefix}_per_class_shap.csv" if figure_prefix else None)
    if matching_table is None or not matching_table.exists():
        return ""
    if table is None:
        from core.data_contracts import read_per_class_shap_evidence

        table = read_per_class_shap_evidence(matching_table)
    class_key = _normalize_model_name(class_name)
    labels = table["ClassName"].astype(str)
    matched = labels.eq(str(class_name))
    if not matched.any():
        matched = labels.map(_normalize_model_name).eq(class_key)
        if labels[matched].nunique() > 1:
            raise ValueError(f"Ambiguous SHAP report class identity in {matching_table}.")
    rows = table.loc[matched]
    scales = set(rows["AttributionScale"].dropna().astype(str)) - {""} if "AttributionScale" in rows else set()
    if len(scales) > 1:
        raise ValueError(f"Conflicting explained output units in {matching_table}.")
    units = {"classification_raw_margin": "raw margin",
             "classification_decision_logit": "decision logit",
             "classification_probability": "class probability",
             "classification_probability_conditional_latent": "class probability conditional on a fixed latent draw"}
    output = units.get(next(iter(scales), ""))
    return f"Explained output: {output}." if output else ""


def _model_stability_items(prefix: str | None, model: str, seen: set[str]) -> list[tuple[str, str, str]]:
    from engines.reliability.biomarker_reliability import stability_artifact_key
    from engines.report.publication_export import _source_file

    if not prefix:
        return []
    key = stability_artifact_key(model)
    task = "regression" if key.endswith("_reg") else "classification"
    filename = f"{prefix}_{key}_top_marker_stability.png"
    published = _verified_final_figure(prefix, _report_final_model_folder(prefix, model, task) / filename, task=task)
    source = _source_file(Path("biomarker_reliability"), prefix, (f"_{key}_top_marker_stability.png",), exact_run=True)
    path = published or (str(source) if source is not None else None)
    if not path or path in seen:
        return []
    seen.add(path)
    return [(path, "Top Marker Stability", report_figure_caption("top_marker_stability"))]


def _is_per_class_shap_item(item: tuple[str, str, str]) -> bool:
    return item[1].startswith("Average SHAP per Class")


def _interpretation_page_items(items):
    grouped = [item for item in items if item[1] == _GROUPED_SHAP_TITLE]
    historical = [item for item in items if _is_per_class_shap_item(item) and item not in grouped]
    priorities = {"Official SHAP Beeswarm": 0, "Top SHAP Biomarkers": 1, "Top Marker Stability": 2}
    overview = sorted((item for item in items if not _is_per_class_shap_item(item)),
                      key=lambda item: priorities.get(item[1], 3))
    return overview, grouped, historical


def _grouped_shap_page_inches(path):
    from PIL import Image

    with Image.open(path) as image:
        aspect = image.height / image.width
    return 15.0, max(10.0, 2.0 + 13.5 * aspect)


def _ppi_metadata_tables(prefix: str | None) -> list[tuple[str, pd.DataFrame, str]]:
    specifications = [
        (
            "ppi_expansion_diagnostics.csv",
            "PPI Retrieval and Seed Evidence",
            ["ActualSeedCount", "MappedSeedCount", "StandardRetrievalStatus", "ExpansionRetrievalStatus",
             "StandardRetrievalFailureCategory", "MeasuredRetrievalFailureCategory", "FinalExpandedEdgeCount"],
            "Missing seeds, unresolved identifiers, offline execution and incomplete retrieval are not evidence of biological absence.",
        ),
        (
            "ppi_network_nodes.csv",
            "Standard PPI Node Metadata",
            ["Protein", "GeneSymbol", "ImportanceValue", "ImportanceType", "SHAP", "ConsensusScore", "StabilityScore", "SupportFrequency", "Degree", "Betweenness", "Closeness", "Community", "HubRank"],
            "Model-attribution provenance and network centrality for nodes in the Standard PPI; SHAP is populated only for genuine SHAP values.",
        ),
        (
            "ppi_network_edges.csv",
            "Standard PPI Edge Metadata",
            ["Source", "Target", "EdgeType", "STRINGScore", "CoexpressionScore", "Confidence"],
            "Interaction type and confidence for edges connecting recommended biomarkers.",
        ),
        (
            "ppi_expanded_network_nodes.csv",
            "Expanded PPI Node Evidence",
            [
                "Protein", "GeneSymbol", "IsSeedBiomarker", "IsExpandedInteractor", "ConnectedSeedProtein",
                "STRINGConfidence", "CorrelationCoefficient", "CorrelationMethod", "ImportanceValue", "ImportanceType", "SHAP", "ConsensusScore",
                "StabilityScore", "SupportFrequency",
            ],
            "Seed status, expansion evidence, and provenance-aware biomarker attribution in the Expanded PPI; SHAP is populated only for genuine SHAP values.",
        ),
        (
            "ppi_expanded_network_nodes.csv",
            "Expanded PPI Node Centrality",
            ["Protein", "GeneSymbol", "Degree", "Betweenness", "Closeness", "Community", "HubRank"],
            "Network centrality and modularity assignments where available; components are not communities.",
        ),
        (
            "ppi_expanded_network_edges.csv",
            "Expanded PPI Edge Metadata",
            [
                "Source", "Target", "EdgeType", "STRINGScore", "CoexpressionScore", "Confidence",
                "IsExpandedEdge", "ConnectedSeedProtein", "STRINGConfidence", "CorrelationCoefficient", "CorrelationMethod",
            ],
            "STRING confidence and expression-correlation support for Standard and expanded interactions.",
        ),
    ]
    tables = []
    for filename, title, columns, caption in specifications:
        table = _read_csv(_find_csv(filename, prefix))
        available = [column for column in columns if column in table.columns]
        if available:
            tables.append(
                (
                    title,
                    table[available].rename(
                        columns={
                            "IsSeedBiomarker": "Seed",
                            "IsExpandedInteractor": "Expanded",
                            "ConnectedSeedProtein": "SeedProtein",
                            "STRINGConfidence": "STRING",
                            "CorrelationCoefficient": "Correlation",
                            "CorrelationMethod": "Method",
                            "ConsensusScore": "Consensus",
                            "StabilityScore": "Stability",
                            "SupportFrequency": "Support",
                        }
                    ),
                    caption,
                )
            )
    return tables


def _ppi_retrieval_summary(prefix):
    table = _read_csv(_find_csv("ppi_expansion_diagnostics.csv", prefix))
    if table.empty:
        return []
    if len(table) != 1:
        raise ValueError("PPI retrieval evidence must describe a single run.")
    row = table.iloc[0]
    fields = (("RequestedSeedCount", "Requested seed limit"), ("ActualSeedCount", "Selected seeds"),
              ("MappedSeedCount", "Mapped seeds"), ("SeedMappingComplete", "Seed mapping complete"),
              ("StandardRetrievalStatus", "Standard STRING status"),
              ("StandardRetrievalComplete", "Standard STRING requests complete"),
              ("ExpansionRetrievalStatus", "Expanded network status"),
              ("MeasuredRetrievalComplete", "Expansion STRING requests complete"),
              ("StandardRetrievalFailureCategory", "Standard retrieval limitation"),
              ("MeasuredRetrievalFailureCategory", "Expansion retrieval limitation"))
    return [(label, str(row[field]).replace("_", " ")) for field, label in fields
            if field in row and pd.notna(row[field])]


_PPI_RETRIEVAL_CAPTION = (
    "Workflow completion does not imply complete seed mapping or STRING retrieval. "
    "An empty complete response differs from partial mapping, failed requests or offline execution."
)


def _archived_report_task(root, prefix):
    """Use the verified snapshot only when there are no current-run source inputs."""
    final = root / "Final"
    if not (final / "Run_Identity.csv").is_file():
        return None
    if any(p.is_file() for name in _REPORT_TASK_DIRS if name != "Final"
           for p in (root / name).rglob(f"{prefix}_*")) or any(
               p.is_file() and p.suffix in {".csv", ".json", ".png", ".npz"} for p in root.glob(f"{prefix}_*")):
        return None
    for task in ("classification", "regression", ""):
        if _final_figure_index_for_run(prefix, task, root=final) is not None:
            return task
    return None


def _report_final_model_folder(prefix, model, task):
    from engines.report.publication_export import _archived_model_folder, _model_export_name

    index = _final_figure_index_for_run(prefix, task)
    if index is not None:
        folder = _archived_model_folder(index, model, task)
        if folder is not None:
            return folder
    return Path(_model_export_name(Path(model), task))


def _report_tasks(prefix: str | None) -> tuple[str, ...]:
    if prefix is None:
        return ("classification", "regression")
    from engines.report.publication_export import _final_export_task

    task = _final_export_task(Path.cwd(), prefix) or _archived_report_task(Path.cwd(), prefix)
    return (task,) if task in {"classification", "regression"} else ()


def _report_model_execution_status(path, dataset, task, retained, requested):
    from core.data_contracts import file_sha256
    from core.sample_feasibility import MODEL_FIT_STATES
    from core.task_interfaces import supported_models

    if not path.exists() and not path.is_symlink():
        if requested is not None:
            raise ValueError(f"Missing requested-model execution inventory: {path}")
        return {}
    table = _read_csv(str(path))
    columns = {"Status", "Reason", "OOFStatus", "FinalFitStatus", "FinalFitReason", "EvaluatedSamples", "EvaluatedFolds"}
    if requested is None and not columns.intersection(table.columns):
        return {}  # Legacy localization sometimes supplies only model/input identifiers.
    if table.empty or not (columns | {"Model", "Task", "InputSHA256"}).issubset(table.columns):
        raise ValueError(f"Incomplete model execution inventory: {path}")
    models = table["Model"].tolist()
    if (table[["Model", "Status", "FinalFitStatus", "OOFStatus"]].isna().any().any()
            or not set(models).issubset(supported_models(task)) or not table["Model"].is_unique
            or not table["Task"].eq(task).fillna(False).all()
            or not table["InputSHA256"].eq(file_sha256(dataset)).fillna(False).all()):
        raise ValueError(f"Invalid model, task or input identity in execution inventory: {path}")
    records = {}
    for row in table.to_dict("records"):
        model = row["Model"]
        counts = [str(row[name]) for name in ("EvaluatedSamples", "EvaluatedFolds")]
        if any(not re.fullmatch(r"[0-9]+", count) for count in counts):
            raise ValueError(f"{model}: invalid evaluation counts in {path}")
        samples, folds = map(int, counts)
        fit, oof = row["FinalFitStatus"], row["OOFStatus"]
        fit_reason = "" if pd.isna(row["FinalFitReason"]) else str(row["FinalFitReason"])
        reason = "" if pd.isna(row["Reason"]) else str(row["Reason"])
        available = fit == "available" or oof != "UNAVAILABLE_OOF"
        if (fit not in MODEL_FIT_STATES or oof not in {"COMPLETE_OOF", "PARTIAL_VALID_OOF", "UNAVAILABLE_OOF"}
                or row["Status"] != ("available" if available else fit)
                or (fit != "available" and not fit_reason.strip())
                or (not available and reason != fit_reason)
                or (oof == "UNAVAILABLE_OOF" and (samples or folds))
                or (oof != "UNAVAILABLE_OOF" and not 1 <= folds <= samples)):
            raise ValueError(f"{model}: inconsistent model availability in {path}")
        records[model] = dict(OOFStatus=oof, FinalFitStatus=fit, FinalFitReason=fit_reason,
                              EvaluatedSamples=samples, EvaluatedFolds=folds)
    available_models = [model for model, row in zip(models, table["Status"]) if row == "available"]
    if requested is not None:
        if models != requested or retained != available_models:
            raise ValueError(f"Requested or retained model list disagrees with execution inventory: {path}")
    elif retained not in (available_models, models):
        raise ValueError(f"Workflow model list disagrees with execution inventory: {path}")
    return records


def _scientific_availability_tables(prefix: str | None, task: str):
    """Report exceptional coverage using the same validators as the model and SHAP handoffs."""
    from core.workflow_tasks import (
        _classification_model_keys, _model_artifact, _model_completion_files, _regression_model_keys,
        _validate_completed_model_outputs,
    )
    from engines.report.publication_export import (
        _group_recommendation_required, _model_shap_source, _rejected_report_shap_models, _report_model_key,
        _shap_blocked,
    )

    if not prefix:
        return []
    root = Path.cwd()
    workflow = root / "workflow" / f"{prefix}_workflow_manifest.csv"
    dataset = root / "workflow" / "input" / f"{prefix}_input.csv"
    if not workflow.is_file() or not dataset.is_file():
        return []  # Historical/localized reports need not include workflow input provenance.
    params = _manifest_parameters(_read_csv(str(workflow)))
    if params.get("Task") != task:
        return []

    def manifest_models(name):
        models = [_report_model_key(model, task) for model in params.get(name, "").split(";") if model]
        if None in models or len(set(models)) != len(models):
            raise ValueError(f"Invalid {name} model identities: {workflow}")
        return models

    retained = manifest_models("Models")
    requested = manifest_models("RequestedModels") if "RequestedModels" in params else None
    status = _report_model_execution_status(root / task / f"{prefix}_model_execution_status.csv",
                                            dataset, task, retained, requested)
    models = list(status) if status else retained
    keys = (_classification_model_keys if task == "classification" else _regression_model_keys)(models)
    manifests = {}
    for model, key in zip(models, keys):
        name, predictions, _, _ = _model_completion_files(prefix, task, model, key)
        path = _model_artifact(root / task, model, name, required=False)
        if path is not None:
            manifests[model] = (path, _read_json(str(path)))
        elif model in status:
            row = status[model]
            if row["OOFStatus"] != "UNAVAILABLE_OOF" or row["FinalFitStatus"] == "available":
                raise ValueError(f"Missing prediction manifest for requested model {model}: {workflow}")
            directory = root / task / model
            stems = {name.removesuffix("_manifest.json"), predictions.removesuffix("_predictions.csv"),
                     f"{prefix}_{key}"}
            if (directory.is_symlink() or (directory.exists() and not directory.is_dir())
                    or any(directory.glob(f"{prefix}_*"))
                    or any(next((root / task).glob(f"{stem}_*"), None) is not None for stem in stems)):
                raise ValueError(f"{model}: unexpected model artifacts without a prediction manifest")
    limited_manifest = any(
        m.get("evaluation_coverage", {}).get("status") in {"UNAVAILABLE_OOF", "PARTIAL_VALID_OOF"}
        or m.get("final_fit", {}).get("status", "available") != "available" for _, m in manifests.values()
    )
    limited_status = any(row["OOFStatus"] != "COMPLETE_OOF" or row["FinalFitStatus"] != "available"
                         for row in status.values())
    if not (limited_manifest or limited_status):
        return []  # Keep ordinary report layout unchanged.
    fit_count = oof_count = shap_count = biomarker_folds = exploratory = 0
    model_rows, reasons = [], []
    for model in models:
        if model in manifests:
            path, manifest = manifests[model]
            info = _validate_completed_model_outputs(path.parent, prefix, [model], task, dataset, {}, [model])[model]
            if model in status and any(info[name] != value for name, value in status[model].items()):
                raise ValueError(f"{model}: execution status contradicts prediction evidence: {path}")
        else:
            if model not in status:
                raise ValueError(f"Missing prediction manifest for requested model {model}: {workflow}")
            info, manifest = status[model], {}  # Publisher may record an isolated failure without model artifacts.
        fit = info["FinalFitStatus"] == "available"
        oof = info["OOFStatus"]
        fold_count = info["EvaluatedFolds"]
        fit_count += fit
        oof_count += fold_count > 0
        biomarker_folds += info.get("BiomarkerFolds", 0)
        shap_status = "Unavailable"
        shap_scope = "-"
        if fit:
            shap_dir = root / f"{task}_shap" / model
            source = _model_shap_source(shap_dir, prefix, ("_shap_values.csv",))
            if source is not None and not _shap_blocked(
                _rejected_report_shap_models(root, prefix, task, model=model), model, "global"
            ):
                evidence = _read_csv(str(source))
                if (not evidence.empty and {"FeatureRole", "MeanAbsSHAP", "IsTrueSHAP"}.issubset(evidence)
                        and evidence["IsTrueSHAP"].eq(True).fillna(False).all()):
                    proteins = evidence.loc[evidence["FeatureRole"].eq("BIOMARKER"), "MeanAbsSHAP"]
                    if not proteins.empty and proteins.notna().all():
                        shap_count += 1
                        exploratory += oof == "UNAVAILABLE_OOF"
                        shap_status = "Available (zero protein SHAP)" if proteins.eq(0).all() else "Available"
                        shap_scope = "Exploratory final model" if oof == "UNAVAILABLE_OOF" else "Final model"
        label = _pretty_model_name(model)
        model_rows.append((label, "Available" if fit else "Unavailable",
                           {"COMPLETE_OOF": "Available", "PARTIAL_VALID_OOF": "Partial",
                            "UNAVAILABLE_OOF": "Unavailable"}[oof], fold_count, shap_status, shap_scope))
        details = []
        if not fit:
            details.append(f"Final fitting: {info['FinalFitReason']}")
        if oof != "COMPLETE_OOF":
            coverage = manifest.get("evaluation_coverage")
            if coverage is None:
                causes = {info["FinalFitReason"]: None}
            else:
                causes = dict.fromkeys(fold["reason"] for fold in coverage["folds"] if fold["status"] != "available")
                if coverage.get("reason"):
                    causes[coverage["reason"]] = None
            details.append("OOF: " + "; ".join(causes))
        if details:
            reasons.append((label, " ".join(details)))

    summary_path = _find_csv("consensus_biomarker_summary.csv", prefix)
    from engines.reliability.biomarker_reliability import read_biomarker_analysis

    analysis = read_biomarker_analysis(_read_csv(summary_path))
    recommendation_path = _find_csv("recommended_biomarkers.csv", prefix)
    recommendation = _read_csv(recommendation_path)
    if _group_recommendation_required(root, prefix):
        if not recommendation_path:
            raise ValueError(f"Missing canonical Recommendation for {prefix}.")
        if recommendation.empty:
            from core.selected_proteins import eligible_selected_proteins

            eligible_selected_proteins(recommendation, (), 0)  # Header-only still has a required evidence schema.
    benchmark = _read_json(_find_json(f"{task}_best_model_summary.json", prefix))
    n = len(models)
    overview = [
        ("Final model fitting", f"Available for {fit_count} of {n} requested models."),
        ("Out-of-fold performance", f"Available (including partial) for {oof_count} of {n} requested models."
         if oof_count else f"Unavailable for all {n} requested models."),
        ("Overall Benchmark", ("Unavailable: " + str(benchmark.get("Reason") or "No held-out model metrics."))
         if benchmark.get("ComparisonScope") == "unavailable" or not oof_count else "See held-out Benchmark evidence."),
        ("Individual SHAP analysis", f"Available for {shap_count} of {fit_count} fitted models."),
        ("Consensus biomarker analysis", "Unavailable" if analysis and analysis[0] == "unavailable"
         else "Not applicable to single-model evidence" if analysis and analysis[0] == "single_model"
         else "See model-selection evidence" if analysis else "Not recorded"),
        ("Biomarker stability", "Unavailable: no valid outer-fold biomarker evidence." if not biomarker_folds
         else "See valid outer-fold biomarker evidence."),
        ("Integrated biomarker recommendation", "Not recorded" if not recommendation_path else
         "Unavailable: no eligible Recommendation rows." if recommendation.empty else "See Recommendation evidence."),
    ]
    _, coexpression_note = _coexpression_report_item(prefix)
    if coexpression_note:
        overview.append(("Coexpression", coexpression_note))
    ppi = _read_csv(_find_csv("ppi_expansion_diagnostics.csv", prefix))
    if len(ppi) == 1 and ppi.iloc[0].get("ExpansionRetrievalStatus") == "no_eligible_seeds":
        overview.append(("PPI", "No eligible recommended seeds; biological absence is not inferred."))
    caption = ("SHAP evidence scope: Exploratory full-development-cohort attribution for fitted models with "
               "no held-out evaluation. These attributions explain the fitted model; they do not establish "
               "independently validated predictive performance or biomarker generalizability.") if exploratory else ""
    return [
        ("Scientific Evidence Availability", pd.DataFrame(overview, columns=["Evidence", "Availability"]), caption),
        ("Individual Model Availability", pd.DataFrame(
            model_rows, columns=["Model", "Final fit", "OOF", "OOF folds", "SHAP", "SHAP scope"]), ""),
        ("Model Feasibility Details", pd.DataFrame(reasons, columns=["Model", "Recorded reason"]), ""),
    ]


_LIMITATIONS_TITLE = "Scientific Evidence Availability and Limitations"
_EXPLORATORY_SHAP_CAPTION = "Exploratory final-model attribution; held-out performance unavailable."


def _exploratory_shap_models(tables):
    if not tables:
        return set()
    models = tables[1][1]
    return set(models.loc[models["SHAP scope"].eq("Exploratory final model"), "Model"])


def _report_interpretation_items(prefix, model, task, exploratory):
    items = _model_interpretability_items(prefix, model, task, isolate=True)
    if _pretty_model_name(model) not in exploratory:
        return items
    # Prefer the main overview panel and the separate class presentation.
    overview, grouped, historical = _interpretation_page_items(
        [item for item in items if _is_report_png(item[0])]
    )
    labelled = set([next((item for item in overview if "SHAP" in item[1]), None), *(grouped or historical[:1])])
    return [
        (path, title, f"{caption} {_EXPLORATORY_SHAP_CAPTION}")
        if (path, title, caption) in labelled else (path, title, caption)
        for path, title, caption in items
    ]


def _grouped_feasibility_reasons(reasons, task):
    from engines.report.publication_export import _report_model_key

    grouped = {}
    for model, reason in reasons.itertuples(index=False, name=None):
        fit_reason, _, oof_reason = reason.partition(" OOF: ")
        if reason.startswith("OOF: "):
            fit_reason, oof_reason = "", reason.removeprefix("OOF: ")
        for scope, text in (("Final fitting", fit_reason.removeprefix("Final fitting: ")), ("OOF", oof_reason)):
            if not text:
                continue
            owner, separator, body = text.partition(": ")
            if separator and _pretty_model_name(_report_model_key(owner, task) or "") == model:
                text = body  # The owning model is already named in this entry.
            grouped.setdefault((scope, text), []).append(model)
    return [f"{scope} ({', '.join(models)}): {reason}" for (scope, reason), models in grouped.items()]


def _limitations_blocks(availability, deferred):
    """Render complete verified data, grouping only identical feasibility explanations."""
    remaining = dict(deferred)
    for task, tables in availability.items():
        if not tables:
            continue
        (_, overview, caption), (_, models, _), (_, reasons, _) = tables
        if len(availability) > 1:
            yield "heading", task.title()
        fits = models["Final fit"].eq("Available").sum()
        shap = models["SHAP scope"].ne("-").sum()
        oof = models["OOF folds"].gt(0).sum()
        yield "text", (f"Requested models: {len(models)}; Final fitted models: {fits}; "
                       f"OOF-evaluated models: {oof}; Individual SHAP models: {shap}.")
        for evidence, result in overview.itertuples(index=False, name=None):
            if evidence in {"Final model fitting", "Individual SHAP analysis"}:
                continue
            key = f"{task.title()} Overall Benchmark" if evidence == "Overall Benchmark" else evidence
            if key in remaining:
                result = remaining.pop(key)
            yield "text", f"{evidence}: {result}"
        yield "heading", "Individual Model Availability"
        yield "table", models.drop(columns="SHAP scope")
        if caption:
            labels = [model for model in models["Model"] if model in _exploratory_shap_models(tables)]
            yield "text", f"{caption} Applies to: {', '.join(labels)}."
        if not reasons.empty:
            yield "heading", "Model Feasibility Details"
            for line in _grouped_feasibility_reasons(reasons, task):
                yield "text", line
    for label, reason in remaining.items():
        yield "text", f"{label}: {reason}"


def _measured_lines(value, width, measure):
    """Wrap in the renderer's physical units, including identifiers without spaces."""
    lines = []
    for paragraph in value.split("\n"):
        line = ""
        for word in paragraph.split():
            candidate = f"{line} {word}" if line else word
            if measure(candidate) <= width:
                line = candidate
                continue
            if line:
                lines.append(line)
            while measure(word) > width:
                end = next(i for i in range(1, len(word) + 1) if measure(word[:i]) > width) - 1
                end = max(1, end)
                lines.append(word[:end])
                word = word[end:]
            line = word
        lines.append(line)
    return lines


def _layout_limitations(blocks, measure, width, height):
    """Lay out this appendix only, in points, using the drawing font's widths."""
    pages = []
    font, line, pad = 10, 13, 4
    y = 0

    def new_page():
        nonlocal y
        title = _LIMITATIONS_TITLE + (" (continued)" if pages else "")
        pages.append([("text", 0, 0, title, 15, True)])
        y = 25

    def text(lines, size, bold=False):
        nonlocal y
        for value in lines:
            if y + line > height:
                new_page()
            pages[-1].append(("text", 0, y, value, size, bold))
            y += line

    def cells(values, widths, bold=False):
        return [_measured_lines(str(value), w - 2 * pad, lambda s: measure(s, font, bold))
                for value, w in zip(values, widths)]

    def row(wrapped, widths, bold=False):
        nonlocal y
        row_h = line * max(map(len, wrapped)) + 2 * pad
        x = 0
        for values, w in zip(wrapped, widths):
            pages[-1].append(("rect", x, y, w, row_h))
            for index, value in enumerate(values):
                pages[-1].append(("text", x + pad, y + pad + index * line, value, font, bold))
            x += w
        y += row_h

    for kind, value in blocks:
        if not pages:
            new_page()
        if kind == "table":
            widths = [width * fraction for fraction in (.27, .15, .15, .10, .33)]
            header = cells(value.columns, widths, bold=True)
            header_h = line * max(map(len, header)) + 2 * pad
            need_header = True
            for values in value.itertuples(index=False, name=None):
                wrapped = cells(values, widths)
                if y + (header_h if need_header else 0) + line * max(map(len, wrapped)) + 2 * pad > height:
                    new_page()
                    need_header = True
                if need_header:
                    row(header, widths, bold=True)
                    need_header = False
                capacity = int((height - y - 2 * pad) // line)
                while max(map(len, wrapped)) > capacity:
                    row([cell[:capacity] for cell in wrapped], widths)
                    wrapped = [cell[capacity:] for cell in wrapped]
                    new_page()
                    row(header, widths, bold=True)
                    capacity = int((height - y - 2 * pad) // line)
                row(wrapped, widths)
            y += 6
        else:
            bold = kind == "heading"
            if bold and y + 5 * line > height:
                new_page()
            size = 11 if bold else font
            text(_measured_lines(value, width, lambda s: measure(s, size, bold)), size, bold)
            y += 3
    return pages


def _add_limitations(pdf, availability, deferred):
    points = 72 / 25.4
    left, right, bottom = pdf.l_margin, pdf.r_margin, pdf.b_margin

    def measure(value, size, bold):
        pdf.set_font("Arial", "B" if bold else "", size)
        return pdf.get_string_width(value) * points

    pages = _layout_limitations(_limitations_blocks(availability, deferred), measure,
                                (210 - left - right) * points, (297 - 28 - bottom) * points)
    for page in pages:
        pdf.add_page(orientation="P", **({"format": "A4"} if _fpdf_supports_custom_pages() else {}))
        for kind, x, y, *args in page:
            x, y = left + x / points, 28 + y / points
            if kind == "rect":
                pdf.rect(x, y, args[0] / points, args[1] / points)
            else:
                value, size, bold = args
                pdf.set_font("Arial", "B" if bold else "", size)
                # Draw measured lines directly; multi_cell would wrap again using c_margin.
                FPDF.text(pdf, x, y + size / points, value)


def _matplotlib_limitations(pdf, availability, deferred):
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextToPath

    metrics = TextToPath()

    def font(size, bold):
        return FontProperties(family="DejaVu Sans", size=size, weight="bold" if bold else "normal")

    def measure(value, size, bold):
        return metrics.get_text_width_height_descent(value, font(size, bold), ismath=False)[0]

    w, h, margin = 8.27 * 72, 11.69 * 72, 34
    for page in _layout_limitations(_limitations_blocks(availability, deferred), measure, w - 2 * margin, h - 2 * margin):
        fig = plt.figure(figsize=(w / 72, h / 72))
        try:
            for kind, x, y, *args in page:
                x, y = (margin + x) / w, 1 - (margin + y) / h
                if kind == "rect":
                    fig.add_artist(Rectangle((x, y - args[1] / h), args[0] / w, args[1] / h,
                                             transform=fig.transFigure, fill=False, linewidth=.45))
                else:
                    value, size, bold = args
                    fig.text(x, y, value, va="top", fontproperties=font(size, bold), parse_math=False)
            _save_pdf_page(pdf, fig)
        finally:
            plt.close(fig)


def _open_report_pdf(output: str):
    from matplotlib.backends.backend_pdf import PdfPages

    return PdfPages(output)


def _build_report_with_matplotlib(prefix: str | None, output: str, *, offline: bool = False) -> None:
    tasks = _report_tasks(prefix)
    availability = {task: _scientific_availability_tables(prefix, task) for task in tasks}
    deferred = []
    with _open_report_pdf(output) as pdf:
        _matplotlib_cover_page(pdf, prefix, availability=availability)
        _matplotlib_figure_pages(pdf, "Dataset Overview", _dataset_overview_items(prefix), per_page=1)
        _matplotlib_figure_pages(pdf, "Exploratory Analysis", _exploratory_report_items(prefix), per_page=2)
        for task in tasks:
            _matplotlib_benchmark_pages(pdf, prefix, task, deferred=deferred)
            _matplotlib_model_pages(pdf, prefix, task, exploratory=_exploratory_shap_models(availability[task]))
        _matplotlib_figure_pages(pdf, "Biomarker Reproducibility Across Models", _global_stability_items(prefix), per_page=2)
        _matplotlib_figure_pages(pdf, "Archived Biomarker Attribution", _archived_attribution_items(prefix), per_page=2)
        _matplotlib_figure_pages(pdf, "Consensus Model Selection", _consensus_selection_items(prefix), per_page=1)
        if _consensus_available(prefix):
            _matplotlib_figure_pages(pdf, "Consensus Biomarkers", _consensus_items(prefix), per_page=2)
        _matplotlib_suggested_biomarker_page(
            pdf,
            _recommended_items(prefix),
            None,
        )
        for title, table, caption in _group_recommendation_report_tables(prefix):
            _matplotlib_table_page(pdf, title, table, caption, max_rows=10)
        coexpression_figure, coexpression_note, ppi, retrieval = _network_report_content(prefix, deferred)
        if coexpression_figure:
            _matplotlib_figure_pages(pdf, "Selected Protein Coexpression", [coexpression_figure], per_page=1)
        elif coexpression_note:
            _matplotlib_table_page(pdf, "Selected Protein Coexpression", pd.DataFrame([{"Result": coexpression_note}]), "")
        _matplotlib_figure_pages(pdf, "Biological Network Interpretation", ppi, per_page=1)
        if retrieval:
            _matplotlib_table_page(pdf, "PPI Retrieval and Seed Evidence",
                                   pd.DataFrame(retrieval, columns=["Item", "Value"]), _PPI_RETRIEVAL_CAPTION)
        _matplotlib_final_biomarker_summary(pdf, prefix, offline=offline)
        _matplotlib_limitations(pdf, availability, deferred)


def _save_pdf_page(pdf, fig) -> None:
    import matplotlib as mpl

    with mpl.rc_context({"savefig.bbox": None}):
        pdf.savefig(fig)


def _matplotlib_cover_page(pdf, prefix: str | None, *, availability=None) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    ax.text(0.5, 0.75, "BiomarkerML Publication Report", ha="center", fontsize=22, fontweight="bold")
    ax.text(0.5, 0.67, "Analysis Overview", ha="center", fontsize=15, fontweight="bold")
    if prefix:
        ax.text(0.5, 0.62, f"Run: {prefix}", ha="center", fontsize=11, fontweight="bold")
    ax.text(0.08, .54, _analysis_overview(prefix, availability=availability), fontsize=11, va="top", linespacing=1.5)
    _save_pdf_page(pdf, fig)
    plt.close(fig)


def _matplotlib_table_page(pdf, title: str, df: pd.DataFrame, caption: str, *, max_rows: int = 12, note: str | None = None) -> None:
    if df.empty:
        return
    import matplotlib.pyplot as plt

    formatted = df.astype(object)
    formatted = formatted.map(_format_table_value) if hasattr(formatted, "map") else formatted.applymap(_format_table_value)
    manifest_columns = {"Name", "Status", "StartTime", "EndTime", "ElapsedTime"}
    is_manifest = manifest_columns.issubset(formatted.columns)
    wide = is_manifest or len(formatted.columns) > 6 or any(formatted[column].astype(str).str.len().max() > 45 for column in formatted.columns)
    page_size = (11.69, 8.27) if wide else (8.27, 11.69)
    if is_manifest:
        manifest_weights = {"Name": 28.0, "Status": 18.0, "StartTime": 31.0, "EndTime": 31.0, "ElapsedTime": 16.0}
        raw_widths = [manifest_weights.get(column, 16.0) for column in formatted.columns]
        widths = [width / sum(raw_widths) for width in raw_widths]
    else:
        widths = _table_widths_from_data(formatted, 1.0)
    font_size = max(8.5, min(10.5, 70.0 / max(1, len(formatted.columns))))
    usable_width_points = page_size[0] * 72.0 * 0.92
    width_points = [width * usable_width_points for width in widths]
    line_budget = 28 if wide else 42
    pages: list[list[int]] = []
    current_page: list[int] = []
    current_lines = 0
    for row_index, (_, row) in enumerate(formatted.iterrows()):
        line_count = max(len(lines) for lines in _wrapped_table_lines(row.tolist(), width_points, font_size))
        if current_page and (len(current_page) >= max_rows or current_lines + line_count > line_budget):
            pages.append(current_page)
            current_page = []
            current_lines = 0
        current_page.append(row_index)
        current_lines += line_count
    if current_page:
        pages.append(current_page)

    for page_index, row_indices in enumerate(pages):
        table = formatted.iloc[row_indices].copy()
        fig, ax = plt.subplots(figsize=page_size)
        ax.axis("off")
        page_title = title if page_index == 0 else f"{title} (continued)"
        if note:
            table_y = 0.06
            table_h = 0.66
        else:
            table_y = 0.08
            table_h = 0.78

        wrapped_rows = []
        row_line_counts = []
        for _, row in table.iterrows():
            lines = _wrapped_table_lines(row.tolist(), width_points, font_size)
            wrapped_rows.append(["\n".join(cell_lines) for cell_lines in lines])
            row_line_counts.append(max(len(cell_lines) for cell_lines in lines))
        header_lines = _wrapped_table_lines(list(table.columns), width_points, font_size)
        column_labels = ["\n".join(lines) for lines in header_lines]
        rendered = ax.table(
            cellText=wrapped_rows,
            colLabels=column_labels,
            colWidths=widths,
            loc="center",
            cellLoc="center",
            colLoc="center",
            bbox=[0.04, table_y, 0.92, table_h],
        )
        rendered.auto_set_font_size(False)
        rendered.set_fontsize(font_size)
        height_weights = [max(len(lines) for lines in header_lines)] + row_line_counts
        height_total = sum(max(1, value) for value in height_weights)
        for row_index, line_count in enumerate(height_weights):
            row_height = table_h * max(1, line_count) / height_total
            for column_index in range(len(table.columns)):
                cell = rendered[(row_index, column_index)]
                cell.set_height(row_height)
                cell.set_text_props(wrap=True, fontweight="bold" if row_index == 0 else "normal")
        fig.text(0.05, 0.96, page_title, va="top", fontsize=16, fontweight="bold")
        fig.text(0.05, 0.91, caption, va="top", fontsize=9, wrap=True)
        if note:
            fig.text(0.05, 0.86, note, va="top", fontsize=8.5, wrap=True)
        _save_pdf_page(pdf, fig)
        plt.close(fig)


def _wide_report_figure(section, title):
    return (section in {"Selected Protein Coexpression", "Recommended Biomarkers", "Consensus Model Selection"}
            or title in {"PPI Network of Selected Proteins", "Expanded PPI Network of Selected Proteins",
                         "All-model ROC Comparison"})


def _matplotlib_figure_pages(pdf, section: str, figures: list[tuple[str | None, str, str]], *, per_page: int = 4) -> None:
    existing = [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
    if not existing:
        return
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    for start in range(0, len(existing), per_page):
        chunk = existing[start : start + per_page]
        grouped = len(chunk) == 1 and chunk[0][1] == _GROUPED_SHAP_TITLE
        wide_page = len(chunk) == 1 and _wide_report_figure(section, chunk[0][1])
        heatmap_layout = _coexpression_page_geometry(chunk[0][0]) if len(chunk) == 1 and section == "Selected Protein Coexpression" else None
        size = (heatmap_layout["page_inches"] if heatmap_layout else _grouped_shap_page_inches(chunk[0][0])
                if grouped else (17.5, 11.69) if wide_page or section == "Consensus Biomarkers" else (8.27, 11.69))
        fig = plt.figure(figsize=size)
        section_text = textwrap.fill(
            str(section),
            width=62,
            break_long_words=False,
            break_on_hyphens=False,
        )
        fig.text(0.05, 0.965, section_text, va="top", fontsize=16, fontweight="bold", linespacing=1.15)
        if heatmap_layout:
            page_w, page_h = heatmap_layout["page_inches"]
            image_w, image_h = heatmap_layout["image_inches"]
            positions = [(0.4 / page_w, (page_h - 1.8 - image_h) / page_h, image_w / page_w, image_h / page_h)]
        else:
            positions = [(0.04, 0.055, 0.92, 0.79)] if wide_page or grouped else _model_page_slots(section, chunk)
        for (path, title, caption), (x, y, w, h) in zip(chunk, positions):
            if not heatmap_layout:
                _matplotlib_add_panel(fig, (path, title, caption), (x, y, w, h), title_y=y + h + 0.055)
                continue
            fig.text(x, y + h + 0.055, _wrap_figure_text(title, w, title=True), va="top", fontsize=10.5, fontweight="bold")
            fig.text(x, y + h + 0.025, _wrap_figure_text(caption, w), va="top", fontsize=7.8)
            ax = fig.add_axes([x, y, w, h])
            try:
                ax.imshow(mpimg.imread(path))
            except Exception:
                ax.text(0.5, 0.5, f"Failed to load {path}", ha="center", va="center", fontsize=8)
            ax.axis("off")
        _save_pdf_page(pdf, fig)
        plt.close(fig)


def _matplotlib_suggested_biomarker_page(
    pdf,
    figures: list[tuple[str | None, str, str]],
    explanation: str | None,
) -> None:
    _matplotlib_figure_pages(pdf, "Recommended Biomarkers", figures[:1], per_page=1)


def _matplotlib_interpretation_pages(pdf, section: str, figures: list[tuple[str | None, str, str]]) -> None:
    existing = _dedupe_figure_list(
        [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
    )
    overview, grouped, historical = _interpretation_page_items(existing)
    if overview:
        _matplotlib_figure_pages(pdf, section, overview[:3], per_page=3)
    if len(overview) > 3:
        _matplotlib_figure_pages(pdf, f"{section} (continued)", overview[3:], per_page=4)
    if grouped:
        _matplotlib_figure_pages(pdf, f"{section}: Average SHAP per Class", grouped, per_page=1)
    elif historical:
        _matplotlib_figure_pages(pdf, f"{section}: Average SHAP per Class", historical, per_page=4)


def _model_page_slots(section, items):
    if section == "Consensus Biomarkers":
        if len(items) == 2:
            return [(.04, .06, .445, .78), (.515, .06, .445, .78)]
        if len(items) == 1:
            return [(.14, .06, .72, .78)]
    if section.endswith(" Diagnostics") and 1 <= len(items) <= 4:
        from PIL import Image

        ratios = []
        for path, _, _ in items:
            try:
                with Image.open(path) as image:
                    ratios.append(image.width / image.height)
            except OSError:
                ratios.append(0.)
        for index, (_, title, _) in enumerate(items):
            if title != "Learning Curve" or ratios[index] < 2:
                continue
            if len(items) == 1:
                return [(.045, .50, .91, .36)]
            if len(items) == 4:
                # Retain the other panels' usable widths; revert to the previous grid
                # for taller images that do not fit into the compact three-row page.
                slots = [(.045, .343, .435, .208), (.52, .343, .435, .208), (.28, .048, .44, .206)]
                slots.insert(index, (.045, .64, .91, .215))
                original = _matplotlib_grid_positions(len(items), items)
                def image_width(slot, ratio):
                    return min(slot[2] * 8.27, slot[3] * 11.69 * ratio)
                if (all(ratios) and image_width(slots[index], ratios[index]) > image_width(original[index], ratios[index])
                        and all(image_width(new, ratio) >= image_width(old, ratio)
                                for i, (new, old, ratio) in enumerate(zip(slots, original, ratios, strict=True)) if i != index)):
                    return slots
                return original
            lower = [(.085, .05, .83, .34)] if len(items) == 2 else [(.045, .05, .435, .34), (.52, .05, .435, .34)]
            lower.insert(index, (.045, .50, .91, .36))
            return lower
    if len(items) == 3 and section.endswith(" Performance"):
        return [(0.06, .55, .42, .31), (.52, .55, .42, .31), (.10, .055, .80, .37)]
    if items and items[0][1] == "Official SHAP Beeswarm":
        if len(items) == 3:
            return [(.045, .50, .91, .36), (.045, .047, .435, .345), (.52, .047, .435, .345)]
        if len(items) == 2:
            return [(.045, .50, .91, .36), (.08, .047, .84, .345)]
    return _matplotlib_grid_positions(len(items), items)


def _matplotlib_add_panel(fig, item: tuple[str, str, str], position: tuple[float, float, float, float], *, title_y: float) -> None:
    import matplotlib.image as mpimg

    path, title, caption = item
    x, y, width, height = position
    heading = fig.text(x, title_y, _wrap_figure_text(title, width, title=True), va="top", fontsize=10.5, fontweight="bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    caption_top = heading.get_window_extent(renderer).y0 / fig.bbox.height - 0.008
    description = fig.text(x, caption_top, _wrap_figure_text(caption, width), va="top", fontsize=9.0)
    fig.canvas.draw()
    image_top = min(y + height, description.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height - 0.008)
    ax = fig.add_axes([x, y, width, max(0.02, image_top - y)])
    ax.set_anchor("NW")
    try:
        ax.imshow(mpimg.imread(path))
    except Exception:
        ax.text(0.5, 0.5, "Figure could not be rendered", ha="center", va="center", fontsize=8)
    ax.axis("off")


def _wrap_figure_text(value: str, panel_width: float, *, title: bool = False) -> str:
    chars = max(24, int(panel_width * (88 if title else 115)))
    return textwrap.fill(str(value), width=chars, break_long_words=title, break_on_hyphens=False)


def _matplotlib_grid_positions(count: int, figures=None) -> list[tuple[float, float, float, float]]:
    if figures:
        from PIL import Image
        columns = 1 if count <= 2 else 2
        width = 0.88 if columns == 1 else 0.40
        rows = [figures[index:index + columns] for index in range(0, count, columns)]
        desired = []
        for row in rows:
            ratios = []
            for path, _, _ in row:
                try:
                    with Image.open(path) as image:
                        ratios.append(image.height / image.width)
                except OSError:
                    ratios.append(.75)
            desired.append(max(ratios) * width * 8.27 / 11.69)
        factor = min(1.0, (0.78 - 0.12 * (len(rows) - 1)) / sum(desired))
        top, positions = 0.84, []
        for row, wanted in zip(rows, desired):
            height = wanted * factor
            for column, _ in enumerate(row):
                x = 0.06 if columns == 1 else 0.30 if len(row) == 1 else 0.07 + column * 0.46
                positions.append((x, top - height, width, height))
            top -= height + 0.12
        return positions
    if count == 1:
        return [(0.06, 0.06, 0.88, 0.76)]
    if count == 2:
        return [(0.08, 0.55, 0.84, 0.28), (0.08, 0.13, 0.84, 0.28)]
    if count == 3:
        return [(0.07, 0.55, 0.40, 0.28), (0.53, 0.55, 0.40, 0.28), (0.30, 0.13, 0.40, 0.28)]
    return [(0.07, 0.55, 0.40, 0.28), (0.53, 0.55, 0.40, 0.28), (0.07, 0.13, 0.40, 0.28), (0.53, 0.13, 0.40, 0.28)]


def _benchmark_report_content(prefix, task):
    paths = _benchmark_paths(prefix, task)
    summary = _read_json(paths["summary_json"])
    if not summary and prefix and _archived_report_task(Path("."), prefix) == task:
        archived = Path("Final/Benchmark/Selection.csv")
        rows = _read_csv(str(archived)) if archived.is_file() else pd.DataFrame()
        if len(rows) == 1:
            summary = rows.iloc[0].dropna().to_dict()
    note = _benchmark_summary_text(summary) if summary else ""
    figures = [item for item in _benchmark_figure_items(prefix, task) if _is_report_png(item[0])]
    if figures and note:
        path, title, caption = figures[0]
        figures[0] = path, title, f"{caption} {note}"
    empty = (summary.get("ComparisonScope") == "unavailable" and not figures
             and not summary.get("BestModel") and not summary.get("Metrics")
             and not any(not _read_csv(path).empty for path in (
                 paths["comparison_csv"], paths["ranking_csv"],
                 *(_find_csv(f"{task}_{suffix}.csv", prefix) for suffix in
                   ("individual_oof_metrics", "group_oof_metrics", "descriptive_group_metrics")),
             )))
    return figures, note, (str(summary.get("Reason") or "No held-out model metrics.") if empty else None)


def _matplotlib_benchmark_pages(pdf, prefix: str | None, task: str, *, deferred=None) -> None:
    title = f"{task.title()} Overall Benchmark"
    figures, note, absent = _benchmark_report_content(prefix, task)
    if absent and deferred is not None:
        deferred.append((title, f"Unavailable: {absent}"))
        return
    if figures:
        _matplotlib_figure_pages(pdf, title, figures, per_page=1)
    elif note:
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(.07, .94, title, fontsize=16, weight="bold")
        fig.text(.07, .89, textwrap.fill(note, 80), fontsize=11, va="top")
        _save_pdf_page(pdf, fig)
        plt.close(fig)


def _matplotlib_benchmark_ranking_page(pdf, section: str, figures: list[tuple[str | None, str, str]]) -> None:
    existing = [(path, title, caption) for path, title, caption in figures if _is_report_png(path)]
    if not existing:
        return
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg

    positions = [
        (0.07, 0.55, 0.40, 0.29),
        (0.53, 0.55, 0.40, 0.29),
        (0.30, 0.14, 0.40, 0.29),
    ]
    for start in range(0, len(existing), len(positions)):
        fig = plt.figure(figsize=(8.27, 11.69))
        try:
            fig.text(0.05, 0.965, section, va="top", fontsize=16, fontweight="bold")
            for (path, title, caption), (x, y, w, h) in zip(existing[start:], positions):
                heading = fig.text(x, y + h + 0.042, _wrap_figure_text(title, w, title=True), va="top", fontsize=9.2, fontweight="bold")
                fig.canvas.draw()
                caption_top = min(y + h + 0.016, heading.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height - 0.008)
                description = fig.text(x, caption_top, _wrap_figure_text(caption, w), va="top", fontsize=6.8)
                fig.canvas.draw()
                image_top = min(y + h, description.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height - 0.008)
                ax = fig.add_axes([x, y, w, max(0.02, image_top - y)])
                try:
                    ax.imshow(mpimg.imread(path))
                except Exception:
                    ax.text(0.5, 0.5, f"Failed to load {path}", ha="center", va="center", fontsize=8)
                ax.axis("off")
            _save_pdf_page(pdf, fig)
        finally:
            plt.close(fig)


def _matplotlib_model_pages(pdf, prefix: str | None, task: str, *, exploratory=()) -> None:
    pages = _structured_model_pages(prefix, task)
    section = "Classification Individual Models" if task == "classification" else "Regression Individual Models"
    for model, model_pages in pages.items():
        label = _pretty_model_name(model)
        page1, page2 = _model_report_pages(model_pages)
        _matplotlib_figure_pages(pdf, f"{section}: {label} Performance", page1, per_page=3)
        _matplotlib_figure_pages(pdf, f"{section}: {label} Diagnostics", page2, per_page=4)
        _matplotlib_figure_pages(pdf, f"{section}: {label} Missingness", _presentation_missingness(prefix, model_pages), per_page=2)
        _matplotlib_interpretation_pages(
            pdf,
            f"{section}: {label} SHAP & Stability",
            _report_interpretation_items(prefix, model, task, exploratory),
        )
    for title, table, caption in _archived_pooled_fallback(prefix, task, pages):
        _matplotlib_table_page(pdf, title, table, caption, max_rows=16)


def _matplotlib_final_biomarker_summary(pdf, prefix: str | None, *, offline: bool = False) -> None:
    df = _read_csv(_find_csv("recommended_biomarkers.csv", prefix))
    if df.empty:
        return
    top, evidence = _recommended_summary_resolved(df, prefix=prefix, offline=offline)
    _matplotlib_table_page(
        pdf,
        "Final Biomarker Summary",
        top,
        "Top biomarkers ranked by the existing integrated BiomarkerML recommendation output.",
        max_rows=10,
        note=_recommended_summary_note(prefix, df, evidence=evidence),
    )


def _add_cover(pdf: PDFReport, prefix: str | None, *, availability=None) -> None:
    pdf.add_page()
    pdf.set_font("Arial", "B", 24)
    pdf.cell(0, 18, "BiomarkerML Publication Report", 0, 1, "C")
    pdf.set_font("Arial", size=11)
    pdf._full_width_text(7, "Analysis Overview", align="C")
    if prefix:
        pdf.ln(5)
        pdf.set_font("Arial", "B", 12)
        pdf._full_width_text(8, f"Run: {prefix}", align="C")
    pdf.ln(8)
    pdf.text(_analysis_overview(prefix, availability=availability))


def _analysis_overview(prefix, *, availability=None):
    summary = _workflow_summary_table(prefix)
    fields = {"Task", "Dataset", "Samples", "Original Protein Features", "Original Covariates",
              "Original Predictive Inputs", "Models", "Feature Selection", "Nested Cross Validation"}
    inventory = next((tables[1][1] for tables in (availability or {}).values() if tables), None)
    counts = []
    if inventory is not None:
        fitted = inventory["Final fit"].eq("Available")
        available = fitted | inventory["OOF folds"].gt(0)
        if not fitted.all():
            counts = [f"Requested models: {len(inventory)}", f"Final fitted models: {fitted.sum()}"]
            if available.sum() != fitted.sum():
                counts.insert(1, f"Available models (final fit or OOF): {available.sum()}")
    lines = []
    for row in summary.itertuples(index=False):
        if row.Item == "Models" and counts:
            lines.extend(counts)
        elif row.Item in fields and row.Value:
            lines.append(textwrap.fill(f"{row.Item}: {row.Value}", 80))
    for title, file in (("Standard PPI", "Recommended_Figure_Status.csv"), ("Expanded PPI", "Expanded_Figure_Status.csv")):
        path = Path("Final/PPI") / file
        if _final_figure_index_for_run(prefix, None) is not None and path.is_file():
            lines.append(f"{title}: figure unavailable; scientific network tables retained.")
    return "\n".join(lines)


def _add_workflow_summary(pdf: PDFReport, prefix: str | None) -> None:
    summary = _workflow_summary_table(prefix)
    if summary.empty:
        return
    rows = [(str(row["Item"]), str(row["Value"])) for _, row in summary.iterrows()]
    pdf.add_key_value_page("Workflow Summary", rows, "Scientifically relevant workflow configuration for this BiomarkerML run.")


def _add_benchmark_overview(pdf: PDFReport, prefix: str | None, task: str, *, deferred=None) -> None:
    title = f"{task.title()} Overall Benchmark"
    figures, note, absent = _benchmark_report_content(prefix, task)
    if absent and deferred is not None:
        deferred.append((title, f"Unavailable: {absent}"))
        return
    if figures:
        pdf.add_full_width_figure_pages(title, figures)
    elif note:
        pdf.add_page()
        pdf.title_line(title)
        pdf.set_font("Arial", size=11)
        pdf._full_width_text(6, note)


def _benchmark_summary_text(summary: dict) -> str:
    metrics = summary.get("Metrics", {}) or {}
    metric_text = ", ".join(f"{_metric_label(key)}: {_format_table_value(value)}" for key, value in metrics.items() if value is not None)
    parts = [
        f"Best model: {summary['BestModel']}" if summary.get("BestModel") else "No comparative ranking.",
        f"Reason: {summary.get('Reason', '')}",
    ]
    if summary.get("EvaluatedSamples") is not None:
        parts.append(f"Comparison basis: {summary.get('ComparisonScope', 'OOF')}; {summary['EvaluatedSamples']} samples.")
    elif summary.get("PairedComparison") is False:
        parts.append("Descriptive comparison on each model's valid held-out samples; sample and fold coverage may differ. Not a paired comparison.")
    if metric_text:
        parts.append(metric_text)
    return "\n".join(parts)


def _metric_label(value: str) -> str:
    return "R²" if str(value) == "R2" else str(value)


def _add_individual_models(pdf: PDFReport, prefix: str | None, task: str, *, exploratory=()) -> None:
    pages = _structured_model_pages(prefix, task)
    section = "Classification Individual Models" if task == "classification" else "Regression Individual Models"
    for model, model_pages in pages.items():
        label = _pretty_model_name(model)
        page1, page2 = _model_report_pages(model_pages)
        pdf.add_figure_grid_pages(f"{section}: {label} Performance", page1, per_page=3)
        pdf.add_figure_grid_pages(f"{section}: {label} Diagnostics", page2, per_page=4)
        pdf.add_figure_grid_pages(f"{section}: {label} Missingness", _presentation_missingness(prefix, model_pages), per_page=2)
        pdf.add_model_interpretation_pages(
            f"{section}: {label} SHAP & Stability",
            _report_interpretation_items(prefix, model, task, exploratory),
        )
    for title, table, caption in _archived_pooled_fallback(prefix, task, pages):
        pdf.add_table_page(title, table, caption, max_rows=16)


def _archived_pooled_fallback(prefix, task, pages):
    illustrated = {_pretty_model_name(name) for name, content in pages.items()
                   if any(title == "Evaluation Metrics" and _is_report_png(path)
                          for path, title, _ in content.get("page2", ()))}
    for title, table, caption in _archived_model_tables(prefix, task):
        model, _, scope = title.rpartition(": ")
        if scope == "Pooled OOF Metrics" and model not in illustrated:
            yield title, table, caption


def _presentation_missingness(prefix, model_pages):
    def rates(path):
        table = _read_csv(str(path)) if path.is_file() else pd.DataFrame()
        if not {"Feature", "OverallMissingRate"}.issubset(table):
            return pd.DataFrame()
        return (table[["Feature", "OverallMissingRate"]].drop_duplicates()
                .sort_values(["Feature", "OverallMissingRate"]).reset_index(drop=True))

    global_path = Path("preprocess") / f"{prefix}_missingness_landscape.csv"
    if not global_path.is_file():
        global_path = Path("Final/Dataset/Missingness_Landscape.csv")
    global_rates = rates(global_path)
    result = []
    for path, title, caption in model_pages.get("missingness", ()):
        if title == "Fold-local Feature Retention":
            figure = Path(path)
            qc = (figure.with_name("Missingness_QC.csv") if figure.name == "Missingness_Retention_Stability.png" else
                  figure.with_name(figure.name.removesuffix("_missingness_retention_stability.png") + "_missingness_qc.csv"))
            if _retention_is_uniform(qc):
                continue
        if title == "Model Input Missingness" and not global_rates.empty:
            qc = Path(path).with_name(Path(path).name.removesuffix("_missingness_landscape.png") + "_missingness_qc.csv")
            if Path(path).name == "Missingness_Landscape.png":
                qc = Path(path).with_name("Missingness_QC.csv")
            if global_rates.equals(rates(qc)):
                continue
        result.append((path, title, caption))
    return result


def _retention_is_uniform(path):
    if not path.is_file():
        return False
    try:
        rows = _read_csv(str(path))
    except ValueError as exc:
        logging.warning("Cannot establish that the retention figure is redundant: %s", exc)
        return False
    required = {"Feature", "Role", "Fold", "Retained", "RetentionFrequency"}
    if rows.empty or not required.issubset(rows) or rows[list(required)].isna().any().any():
        return False
    if not rows["Role"].eq("BIOMARKER").all() or rows.duplicated(["Fold", "Feature"]).any():
        return False
    folds = pd.to_numeric(rows["Fold"], errors="coerce")
    if folds.nunique() < 2 or not (np.isfinite(folds) & folds.gt(0) & folds.mod(1).eq(0)).all():
        return False
    # Require a complete witnessed feature-by-fold grid, not merely a mean of one.
    return (not pd.DataFrame({"fold": folds, "feature": rows["Feature"]}).duplicated().any()
            and len(rows) == folds.nunique() * rows["Feature"].nunique()
            and rows["Retained"].astype(str).str.casefold().isin({"true", "1", "1.0"}).all()
            and pd.to_numeric(rows["RetentionFrequency"], errors="coerce").eq(1).all())


def _model_report_pages(model_pages: dict[str, list[tuple[str, str, str]]]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    performance_metrics, remaining_page2 = _take_first_title(model_pages["page2"], "Evaluation Metrics")
    nested_cv, other_page2 = _take_first_title(remaining_page2, "Nested Cross Validation")
    page1 = _dedupe_figure_list(model_pages["page1"] + performance_metrics)
    diagnostics = _prioritize_diagnostic_figures(nested_cv + other_page2 + model_pages["diagnostics"])
    return page1, diagnostics


def _vae_phase_report_figure(path: str, output: Path | None = None, *, task: str = "classification") -> str:
    """Render only authoritative phase history; never infer a legacy boundary."""
    from core.publication_utils import commit_figure_files, configure_publication_plots, plot_training_history
    from core.data_contracts import file_sha256
    from tempfile import TemporaryDirectory
    from engines.report.publication_export import _figure_members, _figure_provenance
    import matplotlib.pyplot as plt

    source = Path(path)
    history_path = source.with_name(source.name.replace("_learning_curve.png", "_training_history.csv"))
    source_hash = file_sha256(source) if source.is_file() else None
    history_hash = file_sha256(history_path) if history_path.is_file() else None
    history = _read_csv(str(history_path)) if history_path.exists() else pd.DataFrame()
    target = output or Path("pdf_report") / "ReportDiagnostics" / task / source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    # Report-only diagnostics must not mutate an already published Final tree.
    with TemporaryDirectory(prefix=".phase-", dir=target.parent) as directory:
        directory = Path(directory)
        staged = directory / target.name
        phased = {"Phase", "PhaseEpoch", "Objective", "MonitoringMetric", "PhaseBestEpoch"}.issubset(history.columns)
        ambiguous_legacy = phased and "Fold" not in history and history.duplicated(["Phase", "PhaseEpoch"]).any()
        if phased and history["Phase"].nunique() > 1 and not ambiguous_legacy:
            if not {"Epoch", "TrainingLoss", "ValidationLoss"}.issubset(history.columns):
                raise ValueError(f"Incomplete phase-history scientific schema: {history_path}")
            plot_training_history(history, "VAE Phase-specific Diagnostics", staged)
        else:
            configure_publication_plots()
            fig, ax = plt.subplots(figsize=(8, 4))
            try:
                ax.axis("off")
                missing = ("Outer-fold membership is unavailable in this legacy history." if ambiguous_legacy
                           else "Authoritative phase boundaries are unavailable in this legacy history.")
                ax.text(0.5, 0.5, f"VAE pretraining and supervised {task} use different objectives.\n{missing}\n"
                        "A continuous mixed-objective loss curve is not shown.", ha="center", va="center", wrap=True)
                fig.savefig(staged, dpi=200, bbox_inches="tight")
            finally:
                plt.close(fig)
        members = _figure_members(staged, complete=True)
        if _figure_provenance(staged, members) != "three-format-v1":
            raise ValueError(f"Missing phase figure format declaration: {staged}")
        declaration = staged.with_suffix(".figure-formats.json")
        record = json.loads(declaration.read_text(encoding="utf-8"))
        if ((file_sha256(source) if source.is_file() else None) != source_hash
                or (file_sha256(history_path) if history_path.is_file() else None) != history_hash):
            raise ValueError(f"Phase diagnostic source changed while rendering: {source}")
        record["phase_source"] = {
            "task": task, "figure": source.name, "history": history_path.name,
            "figure_sha256": source_hash, "history_sha256": history_hash,
        }
        declaration.write_text(json.dumps(record) + "\n", encoding="utf-8")
        commit_figure_files({
            **{target.with_suffix(suffix): member for suffix, member in members.items()},
            target.with_suffix(".figure-formats.json"): declaration,
        })
    return str(target)


def _learning_progression_report_title(path: str, default: str) -> str:
    if not str(path).lower().endswith("_learning_curve.png"):
        return default
    table_path = Path(path).with_suffix(".csv")
    if not table_path.is_file():
        return default
    table = _read_csv(str(table_path))
    if table.empty:
        return default
    diagnostic = (
        str(table["DiagnosticType"].dropna().iloc[0]).lower()
        if "DiagnosticType" in table.columns and table["DiagnosticType"].notna().any()
        else ""
    )
    progression = (
        str(table["ProgressionLabel"].dropna().iloc[0]).lower()
        if "ProgressionLabel" in table.columns and table["ProgressionLabel"].notna().any()
        else ""
    )
    if "epoch" in diagnostic or "epoch" in progression:
        return "Learning Curve"
    if "regular" in diagnostic or "regular" in progression:
        return "Regularization Validation"
    return "Model Complexity Validation"


def _take_first_title(items: list[tuple[str, str, str]], title: str) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    selected: list[tuple[str, str, str]] = []
    remaining: list[tuple[str, str, str]] = []
    for item in items:
        if item[1] == title and not selected:
            selected.append(item)
        else:
            remaining.append(item)
    return selected, remaining


def _prioritize_diagnostic_figures(items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    priority = {
        "Nested Cross Validation": 0,
        "Learning Curve": 1,
        "Regularization Validation": 1,
        "Model Complexity Validation": 1,
        "Training Size Diagnostic": 2,
        "Validation Curve": 4,
        "Optuna Optimization History": 5,
        "Boosting Iteration Diagnostic": 6,
    }
    deduped = _dedupe_figure_list(items)
    return sorted(deduped, key=lambda item: (priority.get(item[1], 100), item[1], item[0]))


def _dedupe_figure_list(items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    seen_paths: set[str] = set()
    seen_titles: set[str] = set()
    clean: list[tuple[str, str, str]] = []
    for item in items:
        path, title, _ = item
        key = str(Path(path).resolve())
        if key in seen_paths:
            continue
        if title in seen_titles:
            continue
        seen_paths.add(key)
        seen_titles.add(title)
        clean.append(item)
    return clean


def _consensus_candidate_table(prefix: str | None) -> pd.DataFrame:
    table = _read_csv(_find_csv("consensus_candidate_model_metrics.csv", prefix))
    if table.empty:
        table = _read_csv(_find_csv("consensus_model_candidates.csv", prefix))
    if table.empty:
        return table
    columns = ["Model", "OuterFolds", "MeanAUC", "ValidAUCFolds", "MeanWeightedF1", "ValidWeightedF1Folds",
               "MeanRMSE", "ValidRMSEFolds", "MeanMAE", "ValidMAEFolds", "MeanR2", "ValidR2Folds",
               "IsConsensusCandidate", "IsPerformanceSelected", "SelectionLevel", "RelativePerformanceScore",
               "SelectionReason", "ContributesToConsensus"]
    return table[[name for name in columns if name in table]].rename(columns={
        "OuterFolds": "OOF Folds", "MeanAUC": "Mean Fold AUC", "MeanWeightedF1": "Mean Fold Weighted F1",
        "MeanRMSE": "Mean Fold RMSE", "MeanMAE": "Mean Fold MAE", "MeanR2": "Mean Fold R2",
        "ValidAUCFolds": "AUC n", "ValidWeightedF1Folds": "F1 n",
        "ValidRMSEFolds": "RMSE n", "ValidMAEFolds": "MAE n", "ValidR2Folds": "R2 n",
        "IsConsensusCandidate": "Confirmed candidate",
        "IsPerformanceSelected": "Selected",
        "SelectionLevel": "Level",
        "RelativePerformanceScore": "Relative score",
        "SelectionReason": "Selection reason",
        "ContributesToConsensus": "Contributes to Consensus",
    })


def _consensus_comparison_table(prefix: str | None) -> pd.DataFrame:
    table = _read_csv(_find_csv("consensus_comparative_metrics.csv", prefix))
    columns = ["ComparisonGroup", "Model", "CommonFoldIDs", "CommonSamples", "MeanAUC", "ValidAUCFolds",
               "MeanWeightedF1", "MeanRMSE", "MeanMAE", "MeanR2", "ValidR2Folds", "GroupStatus", "SelectedWithinGroup",
               "ContributesWithinGroup", "CandidateStatus"]
    columns.extend(name for name in table if name.endswith("Condition"))
    return table[[name for name in columns if name in table]].rename(columns={
        "ComparisonGroup": "Group", "CommonFoldIDs": "Common Folds", "CommonSamples": "Samples",
        "ValidAUCFolds": "AUC n", "ValidR2Folds": "R2 n", "SelectedWithinGroup": "Confirmed candidate",
        "ContributesWithinGroup": "Group criterion",
    })


def _consensus_available(prefix: str | None) -> bool:
    _, analysis = _report_biomarker_analysis(prefix)
    table = _read_csv(_find_csv("consensus_biomarkers.csv", prefix))
    return (not table.empty if analysis is None else
            analysis[0] == "multi_model" and not table.empty and table["ConsensusScore"].notna().any())


def _report_biomarker_analysis(prefix):
    from engines.reliability.biomarker_reliability import read_biomarker_analysis

    summary = _read_csv(_find_csv("consensus_biomarker_summary.csv", prefix))
    return summary, read_biomarker_analysis(summary)


def _matching_model_row(df: pd.DataFrame, model: str) -> pd.Series | None:
    if df.empty or "Model" not in df.columns:
        return None
    aliases = _model_aliases_for_report(model)
    matches = df[df["Model"].astype(str).map(_normalize_model_name).isin(aliases)]
    return matches.iloc[0] if not matches.empty else None


def _as_bool(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes"}


_INDIVIDUAL_OOF_CAPTION = "Each model uses all its valid held-out predictions. The comparison table separately identifies any shared ranking cohort."
_GROUP_OOF_CAPTION = "Each rank uses one verified group's common held-out cohort. Ranks are not comparable across groups."
_DESCRIPTIVE_OOF_CAPTION = "Each verified source group uses model-specific held-out samples. These are not paired ranks or ranks across groups."
_STABILITY_EVIDENCE_CAPTION = "Stability uses all validated biomarker folds, including valid empty selections. Unavailable correlations are not zero."


def _benchmark_group_tables(prefix: str | None, task: str, *, descriptive: bool = False):
    kind = "descriptive_group_metrics" if descriptive else "group_oof_metrics"
    table = _read_csv(_find_csv(f"{task}_{kind}.csv", prefix))
    if table.empty:
        return
    fields = ["ComparisonGroup", "WithinGroupRank", "Model", "EvaluatedSamples", "EvaluatedFolds"]
    fields += ["OOF AUC", "OOF Micro AUC", "Weighted F1", "Accuracy"] if task == "classification" else ["RMSE", "MAE", "R2"]
    display = table[fields].rename(columns={"ComparisonGroup": "Group", "WithinGroupRank": "Group Rank",
                                           "EvaluatedSamples": "OOF Samples", "EvaluatedFolds": "OOF Folds"})
    for start in range(0, len(display), 16):
        yield display.iloc[start:start + 16]


def _consensus_report_tables(prefix: str | None):
    candidates = _consensus_candidate_table(prefix)
    if not candidates.empty:
        for start in range(0, len(candidates), 16):
            yield "Individual Outer-fold Evidence", candidates.iloc[start:start + 16], _consensus_rule_text(candidates)
    summary, analysis = _report_biomarker_analysis(prefix)
    if analysis is not None:
        yield "Biomarker Analysis Selection", summary, "Unified descriptive selection; this is not paired statistical inference."
        sources = _read_csv(_find_csv("consensus_candidate_model_metrics.csv", prefix))
        fields = ["Model", "SelectionReason", "ConsensusAttributionSource"]
        if not sources.empty and {*fields, "IsPerformanceSelected"}.issubset(sources):
            used = sources.loc[sources["IsPerformanceSelected"].map(_as_bool), fields]
            if not used.empty:
                yield ("Selected Model Attribution", used,
                       "Final-model global SHAP is preferred. An unavailable source does not erase performance selection.")
        if analysis[0] == "single_model":
            detail = [
                ("Selected-model Importance", "consensus_biomarkers.csv", ["Protein", "NormalizedImportance", "ImportanceSource", "Rank"]),
                ("Selected-model Stability", "consensus_selected_model_stability.csv",
                 ["Protein", "StabilityScore", "EvaluatedBiomarkerFolds", "Frequency"]),
            ]
            for title, filename, columns in detail:
                table = _read_csv(_find_csv(filename, prefix))
                if not table.empty:
                    yield title, table[columns].head(16), f"Evidence for {analysis[1][0]} only; no cross-model Consensus score."
    comparison = _consensus_comparison_table(prefix)
    if not comparison.empty:
        for start in range(0, len(comparison), 16):
            yield ("Consensus Valid-Fold Comparisons", comparison.iloc[start:start + 16],
                   "Within each verified source group, means and SDs use each metric's valid folds. "
                   "This diagnostic does not select unified Consensus models or establish paired inference.")
    groups = _read_csv(_find_csv("consensus_group_summary.csv", prefix))
    if not groups.empty:
        columns = ["ComparisonGroup", "ContributingModels", "AttributionScope", "EvaluatedAttributionModels",
                   "ConsensusBiomarkers", "ScoredBiomarkers", "Status"]
        if "EvaluatedSelectionModels" in groups:
            columns.insert(3, "EvaluatedSelectionModels")
        display = groups[columns].rename(columns={"ComparisonGroup": "Group",
                                                  "EvaluatedSelectionModels": "Selection Models",
                                                  "EvaluatedAttributionModels": "Attribution Models" if "EvaluatedSelectionModels" in groups else "Models",
                                                  "ConsensusBiomarkers": "Proteins", "ScoredBiomarkers": "Scored"})
        for start in range(0, len(display), 16):
            yield ("Biomarker Consensus by Group", display.iloc[start:start + 16],
                   "Model support is calculated independently within each comparison group.")
    yield from _group_recommendation_report_tables(prefix)


def _group_recommendation_report_tables(prefix):
    from engines.report.publication_export import read_group_recommendations, resolve_group_recommendation_source

    ranking_path, _ = (resolve_group_recommendation_source(Path.cwd(), prefix)
                       if "recommendation" not in _report_shap_derived_exclusions(prefix) else (None, None))
    if ranking_path is None and prefix and _archived_report_task(Path("."), prefix) is not None:
        archived = Path("Final/SHAP/Group_Recommendations.csv")
        ranking_path = archived if archived.is_file() else None
    ranking = read_group_recommendations(ranking_path)
    if not ranking.empty:
        for group, table in ranking.groupby("ComparisonGroup", sort=True):
            columns = ["Protein", "NormalizedImportance", "ConsensusScore", "StabilityScore", "RecommendedBiomarkerScore"]
            display = table[columns].head(10).rename(columns={
                "NormalizedImportance": "Importance",
                "ConsensusScore": "Consensus", "StabilityScore": "Stability",
                "RecommendedBiomarkerScore": "Recommendation",
            })
            labels = _recommended_summary_display_names(display, "Protein", prefix=prefix, offline=True)
            display.insert(1, "Display Label", display["Protein"].map(labels))
            yield (f"Biomarker Evidence: Group {group}", display,
                   "Top recommendations from this evidence group. Scores are not pooled across groups.")


def _consensus_rule_text(candidates: pd.DataFrame) -> str:
    if candidates.empty:
        return ""
    if "Selected" in candidates:
        included = candidates.loc[candidates["Selected"].map(_as_bool), "Model"].astype(str)
        return (f"Performance-selected models: {', '.join(included) or 'none'}. "
                "Primary selection uses each model's valid outer folds. Benchmark fallback is not a joint-threshold "
                "pass, and the relative score is descriptive, not an equivalence test.")
    flags = candidates.get("Confirmed candidate", pd.Series(False, index=candidates.index)).map(_as_bool)
    included = candidates.loc[flags, "Model"].astype(str).tolist()
    models = ", ".join(included) if included else "none"
    return (
        f"Performance candidates for shared Consensus: {models}. "
        "Candidate selection uses available performance thresholds within a verified source group. "
        "Descriptive contributors are not confirmed to have passed unavailable conditions."
    )


def _global_stability_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    items = [
        (_find_suffix("_stability_heatmap.png", prefix), "Global Biomarker Stability", report_figure_caption("global_stability")),
        (
            _verified_final_figure(prefix, Path("SHAP/Stability.png")) or _find_suffix("_biomarker_frequency_plot.png", prefix),
            "Cross-model Biomarker Frequency",
            report_figure_caption("biomarker_frequency"),
        ),
    ]
    selected = _verified_final_figure(prefix, Path("SHAP/Selected_Model_Stability.png"))
    if selected:
        items.append((selected, "Selected-model Biomarker Stability",
                      "Reproducibility across the selected model's valid biomarker folds."))
    return items


def _consensus_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    return [
        (
            _verified_final_figure(prefix, Path("SHAP/Consensus.png")) or _find_suffix("_consensus_biomarker_ranking.png", prefix),
            "Consensus Biomarker Ranking",
            report_figure_caption("consensus_ranking"),
        ),
        (
            _verified_final_figure(prefix, Path("SHAP/Consensus_Support.png")) or _find_suffix("_consensus_frequency_plot.png", prefix),
            "Consensus Support Frequency",
            report_figure_caption("consensus_frequency"),
        ),
    ]


def _consensus_selection_items(prefix):
    if "consensus" in _report_shap_derived_exclusions(prefix):
        return []
    figure = _verified_final_figure(prefix, Path("SHAP/Consensus_Selection.png"))
    return [(figure, "Saved model selection", "Selection uses all applicable saved criteria; no model is reselected in the report.")]


def _report_shap_derived_exclusions(prefix):
    from engines.report.publication_export import _device_derived_shap_exclusions

    return _device_derived_shap_exclusions(Path.cwd(), prefix)[0] if prefix else set()


def _recommended_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    if "recommendation" in _report_shap_derived_exclusions(prefix):
        return []
    note = _single_model_consensus_note(prefix)
    caption = report_figure_caption("recommended", note=f" {note}" if note else "")
    integrated = _verified_final_figure(prefix, Path("SHAP/Suggested_Biomarkers.png"))
    return [
        (
            integrated or _find_suffix("_recommended_biomarkers.png", prefix),
            "Suggested Biomarkers",
            caption,
        )
    ]


def _recommended_explanation_item(prefix: str | None) -> str | None:
    if "recommendation" in _report_shap_derived_exclusions(prefix):
        return None
    return _verified_final_figure(prefix, Path("SHAP/Suggested_Biomarkers_Explanation.png"))


def _resolve_ppi_figure(
    prefix: str | None,
    canonical_name: str,
    runtime_name: str,
    suffix: str,
) -> str | None:
    """Resolve current-run PPI figures before retaining legacy recursive fallback."""
    run_directory = Path(prefix) if prefix else Path(".")
    tags = {"Recommended_Biomarkers_PPI.png": "ppi_network", "Expanded_PPI.png": "ppi_expanded_network"}
    current = _verified_final_figure(prefix, Path("PPI") / canonical_name)
    if current:
        return current
    verified = Path("Final") / "PPI" / f"{tags.get(canonical_name, '')}_publication_geometry.csv"
    identity_path = Path("Final") / "Run_Identity.csv"
    identity = pd.read_csv(identity_path, dtype=str, keep_default_na=False) if prefix and identity_path.is_file() else None
    legacy_scope = identity is None or ("FigureIndexSHA256" not in identity and identity["RunPrefix"].iat[0] == prefix)
    if prefix and legacy_scope and verified.is_file():
        try:
            table = pd.read_csv(verified, dtype={"RunPrefix": str}, keep_default_na=False)
        except (ValueError, OSError) as exc:
            warnings.warn(f"Could not establish PPI publication geometry scope: {exc}", RuntimeWarning, stacklevel=2)
        else:
            published = verified.with_name(canonical_name)
            if len(table) == 1 and "RunPrefix" in table and table["RunPrefix"].iat[0] == prefix and published.is_file():
                return str(published)
    for candidate in (
        run_directory / "Final" / "PPI" / canonical_name,
        run_directory / "ppi" / runtime_name,
    ):
        if candidate.is_file():
            return str(candidate)
    return _find_suffix(suffix, prefix)


def _ppi_items(prefix: str | None) -> list[tuple[str | None, str, str]]:
    statistics = _read_csv(_find_csv("ppi_report.csv", prefix))

    def community_note(section):
        if {"Section", "Metric", "Value"}.issubset(statistics):
            status = statistics.loc[statistics["Section"].eq(section) &
                                    statistics["Metric"].eq("Modularity Communities"), "Value"]
            if status.eq("unavailable").any():
                return " Modularity communities unavailable; connected components describe connectivity only."
        return ""

    standard_figure = _resolve_ppi_figure(
        prefix,
        "Recommended_Biomarkers_PPI.png",
        f"{prefix}_ppi_network.png" if prefix else "ppi_network.png",
        "_ppi_network.png",
    )
    expanded_figure = _resolve_ppi_figure(
        prefix,
        "Expanded_PPI.png",
        f"{prefix}_ppi_expanded_network.png" if prefix else "ppi_expanded_network.png",
        "_ppi_expanded_network.png",
    )
    def hub_figure(network, name, suffix):
        current = _verified_final_figure(prefix, Path("PPI") / name)
        if current:
            return current
        if network:
            legacy = Path(network).with_name(name)
            if legacy.parent != Path("Final/PPI") and legacy.is_file():
                return str(legacy)
        return _find_suffix(suffix, prefix)

    return [
        (standard_figure, "PPI Network of Selected Proteins", report_figure_caption("ppi_standard")
         + _ppi_geometry_note(prefix, "ppi_network", standard_figure, isolate=True) + community_note("Recommended Biomarkers PPI")),
        (
            hub_figure(standard_figure, "Recommended_Biomarkers_Hub_Proteins.png", "_ppi_network_hub_proteins.png"),
            "Recommended Biomarkers: Hub Proteins",
            report_figure_caption("ppi_hubs"),
        ),
        (expanded_figure, "Expanded PPI Network of Selected Proteins", report_figure_caption("ppi_expanded")
         + _ppi_geometry_note(prefix, "ppi_expanded_network", expanded_figure, isolate=True) + community_note("Expanded PPI")),
        (
            hub_figure(expanded_figure, "Expanded_PPI_Hub_Proteins.png", "_ppi_expanded_network_hub_proteins.png"),
            "Expanded PPI: Hub Proteins",
            report_figure_caption("ppi_hubs"),
        ),
    ]


def _ppi_geometry_note(prefix, tag, figure, *, isolate=False):
    from core.data_contracts import read_identity_csv
    from engines.ppi.protein_network import PPI_GEOMETRY_COUNTS, validate_ppi_geometry_summary
    from engines.report.publication_export import _read_ppi_network_geometry

    if not figure:
        return ""
    figure = Path(figure)
    publication_path = figure.with_name(f"{tag}_publication_geometry.csv")
    source_stem = f"{prefix}_{tag}" if prefix else tag
    try:
        if publication_path.is_file():
            path = publication_path
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
            expected = {"ppi_network": "Recommended_Biomarkers_PPI.png", "ppi_expanded_network": "Expanded_PPI.png"}
            if (len(table) != 1 or not {"RunPrefix", "figure_sha256"}.issubset(table)
                    or table["RunPrefix"].iat[0] != prefix):
                raise ValueError(f"PPI publication geometry has the wrong run identity: {path}")
            if expected.get(tag) != figure.name:
                raise ValueError(f"PPI publication geometry has the wrong network identity: {path}")
            edges_path = figure.with_name("Recommended_Edges.csv" if tag == "ppi_network" else "Expanded_Edges.csv")
            evidence = table.iloc[0].to_dict()
            for field in (*PPI_GEOMETRY_COUNTS, "rendered_nodes", "rendered_edges"):
                if field in evidence:
                    value = evidence[field]
                    evidence[field] = int(value) if re.fullmatch(r"[0-9]+", value) else None if value == "" else value
            complete = "rendering_status" in evidence
            edge_count = len(pd.read_csv(edges_path)) if edges_path.is_file() else None
            status = validate_ppi_geometry_summary(evidence, source=path, complete=complete, rendered_edges=edge_count)
            if hashlib.sha256(figure.read_bytes()).hexdigest() != evidence.get("figure_sha256"):
                raise ValueError(f"PPI geometry does not match the current figure: {path}")
        elif figure.stem == source_stem and (path := figure.with_suffix(".geometry.json")).is_file():
            # Original geometry must describe the same saved graph, not just the same PNG bytes.
            nodes_path = figure.with_name(f"{source_stem}_nodes.csv")
            edges_path = figure.with_name(f"{source_stem}_edges.csv")
            nodes = read_identity_csv(nodes_path, ("Protein",))
            edges = read_identity_csv(edges_path, ("Source", "Target"))
            if "Protein" not in nodes:
                raise ValueError(f"Missing PPI node identity for renderer geometry: {path}")
            formats = figure.with_suffix(".figure-formats.json")
            current = False
            if formats.is_file():
                declaration = json.loads(formats.read_text(encoding="utf-8"))
                current = isinstance(declaration, dict) and declaration.get("contract") == "three-format-v1"
            evidence = _read_ppi_network_geometry(path, figure, nodes["Protein"], edges, current=current)
            status = evidence["validation_status"]
        else:
            return " Renderer geometry has not been verified for this artifact."
    except (ValueError, OSError) as exc:
        if not isolate:
            raise
        warnings.warn(f"Rejected PPI renderer geometry: {exc}", RuntimeWarning, stacklevel=2)
        return " Renderer geometry could not be verified; the figure is shown without a geometry assessment."
    if status == "unresolved_geometry":
        detail = (f"label-edge={evidence['label_edge']}, unrelated node-edge={evidence['node_edge']}, "
                  f"overlapping segments={evidence['overlapping_segments']}, decorations={evidence['decoration_conflicts']}")
        additional = ", ".join(f"{name.replace('_', '-')}={evidence[name]}"
                               for name in ("node_node", "label_label", "label_node", "clipping") if evidence.get(name))
        return f" Scientifically valid graph; residual figure conflicts: {detail}{', ' + additional if additional else ''}."
    if status == "not_applicable_empty":
        return " Empty-network geometry is not applicable; no zero-conflict network validation is claimed."
    return " Edge-edge crossings do not imply additional biological interactions."


def _coexpression_report_item(
    prefix: str | None, *, run_root: Path = Path("."), prefer_final: bool = True,
) -> tuple[tuple[str, str, str] | None, str | None]:
    from engines.coexpression import (
        COEXPRESSION_DISPLAY_EVIDENCE, COEXPRESSION_MATRIX_CONTRACT, HEATMAP_STEM,
        coexpression_contract_limits, validate_coexpression_matrix,
    )
    from engines.report.publication_export import _file_digest, _merge_figure_members, _verified_final_coexpression

    if not prefix:
        return None, None
    directory = run_root / "coexpression"
    manifest_path = directory / f"{prefix}_selected_coexpression_manifest.json"
    if not manifest_path.is_file():
        if prefer_final and _archived_report_task(run_root, prefix) is not None:
            final = run_root / "Final"
            identity = pd.read_csv(final / "Run_Identity.csv", dtype=str, keep_default_na=False).iloc[0]
            evidence = _verified_final_coexpression(final, prefix, declaration_hash=identity.get("CoexpressionEvidenceSHA256"))
            if evidence is not None:
                figure = _verified_final_figure(prefix, Path("Coexpression/Coexpression_Heatmap.png"), root=final)
                if figure:
                    all_vs_all = evidence.get("AnalysisMode") == "all_vs_all"
                    title = ("Pairwise Spearman Correlation of Measured Proteins" if all_vs_all
                             else "Selected Protein-Coexpressed Protein Correlation Heatmap")
                    caption = (f"Archived signed Spearman correlations. Mode: {evidence.get('AnalysisMode')}; "
                               f"strict absolute threshold: {evidence.get('CorrelationThreshold')}.")
                    return (figure, title, caption), None
                reason = evidence.get("EmptyReason") or evidence.get("Status") or "not available"
                return None, f"No archived coexpression heatmap: {reason.replace('_', ' ')}."
        return None, None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("Prefix") != prefix:
        raise ValueError(f"Coexpression manifest has the wrong run prefix: {manifest_path}")
    all_vs_all = manifest.get("analysis_mode") == "all_vs_all"
    matrix_contract = manifest.get("MatrixEvidenceContract")
    _, seed_limit = coexpression_contract_limits(manifest)
    if matrix_contract:
        input_name, input_digest = manifest.get("Input"), manifest.get("InputSHA256")
        if (not isinstance(input_name, str) or not Path(input_name).is_absolute()
                or not isinstance(input_digest, str) or re.fullmatch(r"[0-9a-f]{64}", input_digest) is None):
            raise ValueError(f"Invalid coexpression expression-input provenance: {manifest_path}")
        original_input = Path(input_name)
        if original_input.exists() and (not original_input.is_file() or _file_digest(original_input) != input_digest):
            raise ValueError(f"Coexpression expression input does not match its declared hash: {original_input}")
    matrix_name = manifest.get("MatrixCSV")
    if all_vs_all or matrix_contract or matrix_name is not None:
        role = "measured" if all_vs_all else "selected"
        if matrix_name != f"{prefix}_{role}_protein_spearman_matrix.csv" or not (directory / matrix_name).is_file():
            raise FileNotFoundError(f"Current-run complete protein correlation matrix is missing: {manifest_path}")
    selected_source = run_root / "biomarker_reliability" / f"{prefix}_recommended_biomarkers.csv"
    if not all_vs_all and not selected_source.is_file():
        raise FileNotFoundError(f"Coexpression report requires current-run recommendations: {selected_source}")
    digest = hashlib.sha256()
    if selected_source.is_file():
        with selected_source.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    if not all_vs_all and digest.hexdigest() != manifest.get("RecommendedInputSHA256"):
        raise ValueError(f"Coexpression recommendations do not match the current-run artifact: {manifest_path}")
    if not all_vs_all and matrix_contract == COEXPRESSION_MATRIX_CONTRACT:
        from core.selected_proteins import TRUE_SHAP_SOURCE_COUNTS, eligible_selected_proteins

        selected, count = eligible_selected_proteins(_read_csv(str(selected_source)), manifest["MeasuredProteins"], seed_limit)
        split = (selected[["Protein", *TRUE_SHAP_SOURCE_COUNTS]].to_dict("records")
                 if set(TRUE_SHAP_SOURCE_COUNTS).issubset(selected) else None)
        if (selected["Protein"].tolist() != manifest.get("SelectedProteins") or count != manifest.get("EligibleTrueSHAPCount")
                or split != manifest.get("SelectedTrueSHAPSourceCounts")):
            raise ValueError(f"Coexpression seed order does not match the bound Recommendation: {manifest_path}")
    pairs_name = manifest.get("PairCSV")
    expected_pairs = f"{prefix}_measured_protein_coexpressed_pairs.csv" if all_vs_all else f"{prefix}_selected_coexpressed_pairs.csv"
    if not isinstance(pairs_name, str) or pairs_name != expected_pairs or not (directory / pairs_name).is_file():
        raise FileNotFoundError(f"Current-run coexpression pair table is missing or invalid: {manifest_path}")
    display = manifest.get("DisplayEvidence")
    if display is not None and not isinstance(display, dict):
        raise ValueError(f"Invalid coexpression display evidence in {manifest_path}")
    display = display or {}
    if matrix_contract and (not manifest.get("PairSHA256") or not manifest.get("MatrixSHA256")
                            or (display and not display.get("matrix_sha256"))):
        raise ValueError(f"Missing complete coexpression matrix or pair binding: {manifest_path}")
    for filename, expected_hashes in (
        (pairs_name, (manifest.get("PairSHA256"), display.get("pairs_sha256"))),
        (matrix_name, (manifest.get("MatrixSHA256"), display.get("matrix_sha256"))),
    ):
        declared_hashes = [value for value in expected_hashes if value is not None]
        if declared_hashes and (filename is None or any(_file_digest(directory / filename) != value
                                                         for value in declared_hashes)):
            raise ValueError(f"Coexpression table does not match its declared hash: {filename}")
    if matrix_contract and not display:
        authoritative = validate_coexpression_matrix(directory, manifest)
        from engines.coexpression import heatmap_matrix

        if not heatmap_matrix(authoritative, pd.DataFrame({"Protein": list(authoritative.columns)}),
                              float(manifest["CorrelationThreshold"])).empty:
            raise ValueError(f"Missing coexpression heatmap for validated displayable evidence: {manifest_path}")
    if matrix_contract and bool(display) != (manifest.get("Status") == "success"):
        raise ValueError(f"Coexpression status disagrees with display availability: {manifest_path}")
    reason = manifest.get("EmptyReason")
    reasons = {
        "no_eligible_seeds": "No measured proteins met the eligible positive true-SHAP seed criteria.",
        "no_eligible_candidates": "No eligible non-selected measured proteins were available for correlation analysis.",
        "no_usable_pairwise_correlations": "No usable pairwise Spearman correlations could be estimated.",
        "insufficient_measured_proteins": "At least two measured proteins are required for between-protein correlation analysis.",
        "no_qualifying_pairs": f"No measured non-selected proteins exceeded the absolute Spearman correlation threshold of {manifest.get('CorrelationThreshold')} for the {manifest.get('ActualSelectedCount')} selected proteins.",
    }
    if reason in reasons and manifest.get("ResultStatus"):
        if matrix_contract and display:
            raise ValueError(f"Coexpression empty reason contradicts its declared display: {manifest_path}")
        count = manifest.get("MeasuredProteinCount") if all_vs_all else manifest.get("ActualSelectedCount")
        return None, f"{reasons[reason]} Mode: {manifest.get('analysis_mode')}; {'measured' if all_vs_all else 'selected'} proteins: {count}; absolute threshold: {manifest.get('CorrelationThreshold')}."
    if manifest.get("Status") == "no_qualifying_pairs":
        if all_vs_all:
            return None, "No usable off-diagonal pairwise correlation could be estimated from the measured proteins."
        return None, "No measured non-selected proteins exceeded the prespecified Spearman correlation threshold."
    if manifest.get("Status") == "no_displayable_pairs":
        return None, "No qualifying coexpressed proteins were found for the displayed top-ranked selected proteins; additional qualifying pairs remain in the complete CSV."
    if manifest.get("Status") != "success":
        raise ValueError(f"Invalid coexpression status in {manifest_path}")
    declared_figures = manifest.get("Heatmap")
    if not isinstance(declared_figures, dict):
        raise ValueError(f"Invalid coexpression heatmap declaration in {manifest_path}")
    filename = declared_figures.get("png")
    if filename != f"{prefix}_{HEATMAP_STEM}.png":
        raise ValueError(f"Invalid coexpression heatmap reference in {manifest_path}")
    figure = directory / filename
    if not figure.is_file():
        raise FileNotFoundError(f"Current-run coexpression heatmap is missing: {figure}")
    members, _ = _merge_figure_members(figure, ())
    for fmt, declared in declared_figures.items():
        member = members.get(f".{fmt}")
        if member is None or member.name != declared:
            raise ValueError(f"Missing or invalid declared coexpression figure format {fmt}: {manifest_path}")
    png_hash = _file_digest(figure)
    if "figure_sha256" in display and display["figure_sha256"] != png_hash:
        raise ValueError(f"Coexpression heatmap does not match its display evidence: {figure}")
    contract_path = figure.with_suffix(".figure-formats.json")
    figure_record = _read_json(str(contract_path)) if contract_path.is_file() else {}
    if matrix_contract or manifest.get("DisplayEvidenceContract") is not None or "coexpression_display_sha256" in figure_record:
        from engines.coexpression import _display_digest, validate_coexpression_display

        expected_display_contract = (COEXPRESSION_DISPLAY_EVIDENCE if matrix_contract == COEXPRESSION_MATRIX_CONTRACT
                                     else "signed-spearman-display-v1")
        if (manifest.get("DisplayEvidenceContract") != expected_display_contract
                or not display or _display_digest(display) != figure_record.get("coexpression_display_sha256")):
            raise ValueError(f"Coexpression heatmap display declaration is missing or changed: {figure}")
        validate_coexpression_display(directory, manifest)
    layout_name = manifest.get("HeatmapLayout")
    if layout_name is not None:
        layout = figure.with_suffix(".layout.json")
        if layout_name != layout.name or not layout.is_file() or _read_json(str(layout)).get("image_sha256") != png_hash:
            raise ValueError(f"Missing or mismatched coexpression heatmap layout: {layout}")
    title = "Pairwise Spearman Correlation of Measured Proteins" if all_vs_all else "Selected Protein-Coexpressed Protein Correlation Heatmap"
    caption = (f"All {manifest.get('MeasuredProteinCount')} measured proteins are included; the strict absolute Spearman threshold {manifest.get('CorrelationThreshold')} controls pair export and numeric annotations, not protein inclusion."
               if all_vs_all else f"Correlations for {manifest.get('ActualSelectedCount', 'historical')} selected proteins; qualifying pairs use a strict absolute Spearman threshold of {manifest.get('CorrelationThreshold')}.")
    published = run_root / "Final" / "Coexpression" / "Coexpression_Heatmap.png"
    verified = (_verified_final_figure(prefix, Path("Coexpression") / published.name, root=run_root / "Final")
                if prefer_final else None)
    if verified:
        identity = pd.read_csv(run_root / "Final" / "Run_Identity.csv", dtype=str, keep_default_na=False).iloc[0]
        row = _verified_final_coexpression(run_root / "Final", prefix,
                                           declaration_hash=identity.get("CoexpressionEvidenceSHA256"))
        if row is None:
            raise ValueError("Missing scientific evidence accompanying the Final coexpression heatmap.")
        matches = (row["InputSHA256"] == (manifest.get("InputSHA256") or "")
                   and row["RecommendedInputSHA256"] == (manifest.get("RecommendedInputSHA256") or "")
                   and row["PairSHA256"] == _file_digest(directory / pairs_name)
                   and row.get("SourceFigureSHA256", "") == png_hash
                   and (matrix_name is None or row.get("MatrixSHA256", "") == _file_digest(directory / matrix_name)))
        if matches:
            figure = published
    return (str(figure), title, caption), None


def _single_model_consensus_note(prefix: str | None) -> str:
    summary, analysis = _report_biomarker_analysis(prefix)
    if analysis is not None:
        mode, models, _ = analysis
        if mode == "single_model":
            return (f"Single-model biomarker analysis: {models[0]}. Cross-model Consensus is not applicable. "
                    "Recommendation = (0.40 × normalized importance + 0.25 × stability) / 0.65.")
        if mode == "multi_model":
            return ("Multi-model biomarker analysis. Recommendation = 0.40 × normalized importance "
                    "+ 0.35 × Consensus + 0.25 × stability.")
        return "Biomarker analysis unavailable: no selected model provided usable attribution."
    manifest = _read_csv(_find_csv("workflow_manifest.csv", prefix))
    if manifest.empty or not {"RecordType", "Name", "Status"}.issubset(manifest.columns):
        return ""
    rows = manifest[(manifest["RecordType"] == "Stage") & (manifest["Name"] == "Consensus")]
    if rows.empty or str(rows.iloc[0]["Status"]).upper() != "SKIPPED":
        return ""
    detail = str(rows.iloc[0].get("Detail", ""))
    if "one" not in detail.lower() and "single" not in detail.lower():
        return ""
    return "Consensus biomarker analysis was skipped because only one predictive model was executed."


def _zero_seed_ppi_placeholder(prefix, retrieval):
    status = dict(retrieval)
    if (status.get("Expanded network status") != "no eligible seeds"
            or status.get("Selected seeds") != "0" or status.get("Mapped seeds") != "0"):
        return False
    archived = bool(prefix) and _archived_report_task(Path("."), prefix) is not None
    for network, name in (("ppi_network", "Recommended"), ("ppi_expanded_network", "Expanded")):
        for kind, columns in (("nodes", {"Protein"}), ("edges", {"Source", "Target"})):
            path = _find_csv(f"{network}_{kind}.csv", prefix)
            if not path and archived:
                candidate = Path("Final/PPI") / f"{name}_{kind.title()}.csv"
                path = str(candidate) if candidate.is_file() else None
            table = _read_csv(path)
            if not columns.issubset(table.columns) or not table.empty:
                return False
    return True


def _zero_seed_coexpression_note(prefix, note):
    # The caller has already validated the current manifest or the Final archive binding.
    live = Path("coexpression") / f"{prefix}_selected_coexpression_manifest.json"
    if live.is_file():
        manifest = _read_json(str(live))
        if (manifest.get("analysis_mode") in {"selected_vs_coexpressed", "selected_vs_nonselected"}
                and manifest.get("ResultStatus") == "no_eligible_seeds"
                and manifest.get("ActualSelectedCount") == 0):
            return note
    elif _archived_report_task(Path("."), prefix) is not None:
        path = Path("Final/Coexpression/Analysis_Availability.csv")
        rows = _read_csv(str(path)) if path.is_file() else pd.DataFrame()
        if len(rows) == 1:
            row = rows.iloc[0].dropna()
            if (row.get("AnalysisMode") in {"selected_vs_coexpressed", "selected_vs_nonselected"}
                    and row.get("Status") == "no_eligible_seeds" and str(row.get("SelectedProteins")) == "0"):
                return row.get("Reason") or note
    return None


def _network_report_content(prefix, deferred):
    figure, note = _coexpression_report_item(prefix)
    ppi = _ppi_items(prefix)  # Resolve and verify figures even when their placeholders are not embedded.
    retrieval = _ppi_retrieval_summary(prefix)
    if deferred is not None:
        if not figure and note and (empty_note := _zero_seed_coexpression_note(prefix, note)):
            deferred.append(("Coexpression", empty_note))
            note = None
        if _zero_seed_ppi_placeholder(prefix, retrieval):
            deferred.append(("PPI", "No eligible recommended seeds (0 selected; 0 mapped). "
                             "Biological absence of protein interactions is not inferred."))
            ppi, retrieval = [], []
    return figure, note, ppi, retrieval


def _add_global_biomarker_sections(pdf: PDFReport, prefix: str | None, *, deferred=None) -> None:
    pdf.add_figure_pair_page("Biomarker Reproducibility Across Models", _global_stability_items(prefix))
    archived_attribution = _archived_attribution_items(prefix)
    if archived_attribution:
        pdf.add_figure_pair_page("Archived Biomarker Attribution", archived_attribution)
    pdf.add_full_width_figure_pages("Consensus Model Selection", _consensus_selection_items(prefix))
    if _consensus_available(prefix):
        pdf.add_figure_pair_page("Consensus Biomarkers", _consensus_items(prefix))
    recommended = _recommended_items(prefix)
    pdf.add_full_width_figure_pages("Recommended Biomarkers", recommended[:1])
    for title, table, caption in _group_recommendation_report_tables(prefix):
        pdf.add_table_page(title, table, caption, max_rows=10)
    coexpression_figure, coexpression_note, ppi, retrieval = _network_report_content(prefix, deferred)
    if coexpression_figure:
        pdf.add_full_width_figure_pages("Selected Protein Coexpression", [coexpression_figure])
    elif coexpression_note:
        pdf.add_key_value_page("Selected Protein Coexpression", [("Result", coexpression_note)], "")
    pdf.add_full_width_figure_pages("Biological Network Interpretation", ppi)
    if retrieval:
        pdf.add_key_value_page("PPI Retrieval and Seed Evidence", retrieval, _PPI_RETRIEVAL_CAPTION)


def _archived_attribution_items(prefix):
    if not prefix or _archived_report_task(Path("."), prefix) is None:
        return []
    items = []
    for name, title, caption in (
        ("Top_SHAP_Biomarkers", "Top SHAP Biomarkers", "Published SHAP attribution evidence."),
        ("Top_Biomarker_Importance", "Top Biomarker Importance", "Published model-specific importance, not necessarily SHAP."),
        ("Selected_Model_Stability", "Selected Model Stability", "Evidence for the selected model only."),
    ):
        path = _verified_final_figure(prefix, Path("SHAP") / f"{name}.png")
        if path:
            items.append((path, title, caption))
    return items


def _archived_evidence_tables(prefix):
    if not prefix or _archived_report_task(Path("."), prefix) is None:
        return
    for title, relative in (
        ("Biomarker Attribution Summary", "SHAP/Top_SHAP_Biomarkers.csv"),
        ("Model-specific Biomarker Importance", "SHAP/Top_Biomarker_Importance.csv"),
        ("Independent Biomarker Evidence", "SHAP/Independent_Biomarker_Evidence.csv"),
        ("Biological Network Statistics", "PPI/Network_Statistics.csv"),
        ("Protein Annotation Coverage", "Annotation_Coverage.csv"),
    ):
        path = Path("Final") / relative
        if path.is_file():
            table = _read_csv(str(path))
            if not table.empty:
                yield title, table.head(16), "Published archive evidence; statistics have not been recomputed."


def _archived_model_tables(prefix, task):
    if not prefix or _archived_report_task(Path("."), prefix) != task:
        return
    from core.task_interfaces import supported_models
    from core.publication_utils import POOLED_OOF_SCOPE
    from engines.reliability.biomarker_reliability import _validate_supplied_identity
    from engines.report.publication_export import _archived_model_folder

    index = _final_figure_index_for_run(prefix, task)
    for model in supported_models(task):
        folder = _archived_model_folder(index, model, task, include_tables=True)
        if folder is None:
            continue
        for name, title, caption in (
            ("Evaluation_Metrics", "Pooled OOF Metrics", "Metrics on pooled held-out predictions."),
            ("Mean_Fold_Metrics", "Mean-Fold Metrics", "Descriptive means across each metric's valid outer folds."),
            ("Learning_Curve_Availability", "Learning Curve Availability", "Published diagnostic status."),
            ("Training_Size_Availability", "Training Size Availability", "Published diagnostic status."),
        ):
            path = Path("Final") / folder / f"{name}.csv"
            if path.is_file():
                table = _read_csv(str(path))
                if not table.empty:
                    _validate_supplied_identity(table, model, task, context=str(path))
                    scope = {"Evaluation_Metrics": POOLED_OOF_SCOPE,
                             "Mean_Fold_Metrics": "Arithmetic mean of valid outer-fold metrics"}.get(name)
                    if scope and ("MetricScope" not in table or not table["MetricScope"].eq(scope).all()):
                        raise ValueError(f"Wrong archived evaluation metric scope: {path}")
                    yield f"{_pretty_model_name(model)}: {title}", table.head(16), caption


def _add_manifest_section(pdf: PDFReport, prefix: str | None) -> None:
    stages = _manifest_stages_for_report(prefix)
    if stages.empty:
        return
    columns = [column for column in ["Name", "Status", "StartTime", "EndTime", "ElapsedTime"] if column in stages.columns]
    pdf.add_table_page(
        "Workflow Manifest",
        stages[columns],
        "Historical workflow stage status and timing. A PDF FAIL records that workflow attempt; standalone report generation does not overwrite it.",
        max_rows=24,
    )


def _manifest_stages_for_report(prefix: str | None) -> pd.DataFrame:
    manifest = _read_csv(_find_csv("workflow_manifest.csv", prefix))
    if manifest.empty:
        return pd.DataFrame()
    stages = manifest[manifest.get("RecordType", "") == "Stage"].copy()
    if stages.empty or not {"Name", "Status"}.issubset(stages.columns):
        return stages
    pdf_row = stages["Name"].astype(str) == "PDF"
    if pdf_row.any():
        complete_pdf = ~stages["Status"].astype(str).eq("RUNNING")
        for column in ["EndTime", "ElapsedTime"]:
            if column in stages.columns:
                complete_pdf &= stages[column].fillna("").astype(str).str.strip().ne("")
        stages = stages.loc[~pdf_row | complete_pdf].copy()
        historical_failure = stages["Name"].astype(str).eq("PDF") & stages["Status"].astype(str).eq("FAIL")
        stages.loc[historical_failure, "Status"] = "Historical FAIL"
    for column in ["StartTime", "EndTime"]:
        if column in stages.columns:
            stages[column] = (
                stages[column]
                .fillna("")
                .astype(str)
                .str.replace("T", " ", regex=False)
                .str.replace("+00:00", " UTC", regex=False)
            )
    return stages


def _add_final_biomarker_summary(pdf: PDFReport, prefix: str | None, *, offline: bool = False) -> bool:
    path = _find_csv("recommended_biomarkers.csv", prefix)
    df = _read_csv(path)
    if df.empty:
        return False
    top, evidence = _recommended_summary_resolved(df, prefix=prefix, offline=offline)
    pdf.add_table_page(
        "Final Biomarker Summary",
        top,
        "Top biomarkers ranked by the existing integrated BiomarkerML recommendation output. "
        + _recommended_summary_note(prefix, df, evidence=evidence),
        max_rows=10,
    )
    return True


def _recommended_summary_display_names(
    df: pd.DataFrame,
    source_column: str,
    *,
    prefix: str | None = None,
    offline: bool = False,
    evidence: dict | None = None,
) -> dict[str, str]:
    """Resolve summary labels through the canonical publication annotation path."""
    from engines.report.publication_export import _publication_display_names

    identifiers = df[source_column].fillna("").astype(str).tolist()
    inline = df.rename(columns={source_column: "Protein"})
    extra = {}
    if prefix and _archived_report_task(Path("."), prefix) is not None:
        annotation = Path("Final/Protein_Annotation.csv")
        archived = _read_csv(str(annotation) if annotation.is_file() else None)
        if not archived.empty:
            inline = archived
            if "AnnotationSpecies" in archived:
                values = pd.to_numeric(archived["AnnotationSpecies"], errors="raise").dropna().unique()
                if len(values) > 1 or any(not np.isfinite(x) or x <= 0 or x != int(x) for x in values):
                    raise ValueError(f"Invalid or conflicting archived annotation species: {annotation}")
                if len(values):
                    extra["annotation_species"] = int(values[0])
        offline = True
    return _publication_display_names(
        Path.cwd(),
        identifiers,
        prefix=prefix,
        inline_annotations=inline,
        offline=offline,
        evidence=evidence,
        **extra,
    )


def _recommended_summary_table(
    df: pd.DataFrame,
    *,
    prefix: str | None = None,
    offline: bool = False,
    display_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    source_column = next(
        (column for column in ("Protein", "Feature", "UniProtID") if column in df.columns),
        None,
    )
    view = df.head(10).copy()
    if source_column is not None:
        if display_names is None:
            display_names = _recommended_summary_display_names(
                view, source_column, prefix=prefix, offline=offline,
            )
        source_values = view[source_column].fillna("").astype(str)
        view.insert(
            0,
            "Biomarker",
            [display_names.get(identifier, identifier) for identifier in source_values],
        )
    elif "GeneSymbol" in view.columns:
        view.insert(0, "Biomarker", view["GeneSymbol"].fillna("").astype(str))

    preferred = [
        "Biomarker",
        "NormalizedImportance",
        "MeanImportance",
        "MeanAbsSHAP",
        "MeanSHAP",
        "StabilityScore",
        "ConsensusScore",
        "SupportFrequency",
        "RecommendedBiomarkerScore",
    ]
    if "NormalizedImportance" in view and view["NormalizedImportance"].notna().any():
        preferred = [column for column in preferred if column not in {"MeanImportance", "MeanAbsSHAP", "MeanSHAP"}]
    columns = [column for column in preferred if column in view.columns]
    if not columns:
        columns = list(view.columns[:6])
    return view[columns[:8]].copy().rename(
        columns={
            "MeanImportance": "Mean importance",
            "NormalizedImportance": "Normalized importance",
            "MeanAbsSHAP": "Mean |SHAP|",
            "MeanSHAP": "Mean |SHAP|",
            "StabilityScore": "Stability",
            "ConsensusScore": "Consensus",
            "SupportFrequency": "Support",
            "SupportingModels": "Models",
            "RecommendedBiomarkerScore": "Recommendation",
        }
    )


def _recommended_summary_resolved(
    df: pd.DataFrame, *, prefix: str | None, offline: bool
) -> tuple[pd.DataFrame, dict]:
    source = next((column for column in ("Protein", "Feature", "UniProtID") if column in df), None)
    evidence: dict = {}
    names = (
        _recommended_summary_display_names(df.head(10), source, prefix=prefix, offline=offline, evidence=evidence)
        if source else {}
    )
    return _recommended_summary_table(df, prefix=prefix, offline=offline, display_names=names), evidence


def _recommended_summary_note(prefix: str | None, df: pd.DataFrame, *, evidence: dict | None = None) -> str:
    note = _single_model_consensus_note(prefix)
    parts = ["Values are labelled as SHAP only when their recorded provenance is SHAP."]
    if note:
        parts.append(note)
    else:
        parts.append("Recommendations summarize model attribution or importance, biomarker stability, and consensus support.")
    source = next((column for column in ("Protein", "Feature", "UniProtID") if column in df), None)
    resolve_evidence = evidence is None
    if resolve_evidence:
        evidence = {}
    if source and resolve_evidence:
        _recommended_summary_display_names(df.head(10), source, prefix=prefix, offline=True, evidence=evidence)
    has_mapping = bool(evidence.get("mapped_identifiers"))
    has_other_labels = bool(set(evidence.get("display_mapped_identifiers", ())) - set(evidence.get("mapped_identifiers", ())))
    if has_mapping:
        parts.append("Gene Symbols are shown where mapped. Gene Symbol mapping does not establish functional annotation or enrichment.")
    if has_other_labels:
        parts.append("Verified protein names or updated accessions are used where Gene Symbols are unavailable.")
    parts.append("Original protein identifiers are retained for unresolved entries." if has_mapping or has_other_labels
                 else "Original protein identifiers are shown; no Gene Symbol mapping was available for this table.")
    parts.append("Additional GO annotations are recorded in the resolved evidence; this does not establish an enrichment analysis." if evidence.get("functional_annotation") else "No additional functional/GO annotation is recorded in the resolved table evidence.")
    status = _workflow_stage_status(prefix, "PPI")
    if status:
        parts.append(f"PPI stage status: {status}.")
    return " ".join(parts)


def _workflow_stage_status(prefix: str | None, stage: str) -> str:
    manifest = _read_csv(_find_csv("workflow_manifest.csv", prefix))
    if manifest.empty or not {"RecordType", "Name", "Status"}.issubset(manifest.columns):
        return ""
    rows = manifest[(manifest["RecordType"] == "Stage") & (manifest["Name"] == stage)]
    return str(rows.iloc[0]["Status"]) if not rows.empty else ""


def build_report(
    prefix: str | None = None,
    output: str = "model_reports.pdf",
    *,
    offline: bool = False,
    refresh_ppi_layout: bool = False,
) -> None:
    from core.recovery import verify_recovery_for_report
    from engines.ppi.protein_network import publication_annotation_run

    verify_recovery_for_report(Path.cwd(), prefix)
    with publication_annotation_run(Path(output).resolve().parent, prefix or Path(output).stem):
        _build_report(prefix, output, offline=offline, refresh_ppi_layout=refresh_ppi_layout)


def _fpdf_supports_custom_pages():
    import inspect

    return FPDF is not None and "format" in inspect.signature(FPDF.add_page).parameters


def _build_report(prefix: str | None, output: str, *, offline: bool, refresh_ppi_layout=False) -> None:
    archived = bool(prefix) and _archived_report_task(Path.cwd(), prefix) is not None
    if prefix and not archived:
        from engines.report.publication_export import generate_final_export

        options = {"refresh_ppi_layout": True} if refresh_ppi_layout else {}
        generate_final_export(Path.cwd(), prefix, offline=offline, **options)
    elif archived and refresh_ppi_layout:
        logging.warning("Final-only archive: no live verified PPI geometry to redraw; preserving the archived figures.")
    dedicated_heatmap = ((Path("Final/Coexpression/Heatmap_Layout.csv").is_file() if archived else False)
                         or any(Path("coexpression").glob(f"{prefix}_*.layout.json")))
    legacy_heatmap_backend = (FPDF is not None and not _fpdf_supports_custom_pages()
                              and dedicated_heatmap)
    if FPDF is None or legacy_heatmap_backend:
        if legacy_heatmap_backend:
            logging.warning("Using Matplotlib report backend: installed FPDF cannot place dedicated readable heatmap pages.")
        _build_report_with_matplotlib(prefix, output, offline=offline)
        print(f"PDF report saved to {output}")
        return
    pdf = PDFReport()
    pdf.set_auto_page_break(auto=True, margin=12)
    availability = {task: _scientific_availability_tables(prefix, task) for task in _report_tasks(prefix)}
    deferred = []
    _add_cover(pdf, prefix, availability=availability)
    pdf.add_full_width_figure_pages("Dataset Overview", _dataset_overview_items(prefix))
    pdf.add_figure_pair_page("Exploratory Analysis", _exploratory_report_items(prefix))
    for task, tables in availability.items():
        _add_benchmark_overview(pdf, prefix, task, deferred=deferred)
        _add_individual_models(pdf, prefix, task, exploratory=_exploratory_shap_models(tables))
    _add_global_biomarker_sections(pdf, prefix, deferred=deferred)
    _add_final_biomarker_summary(pdf, prefix, offline=offline)
    _add_limitations(pdf, availability, deferred)
    pdf.output(output)
    print(f"PDF report saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a BiomarkerML PDF report from workflow outputs.")
    parser.add_argument("--input", default=None, help="Task input directory containing workflow outputs.")
    parser.add_argument("-p", "--prefix", default=None)
    parser.add_argument("--outdir", default=".", help="Base output directory")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("-o", "--output", default="publication_report.pdf")
    parser.add_argument("--offline", action="store_true", help="Reuse local annotation without external requests.")
    args = parser.parse_args()
    prefix = build_output_prefix(args.input, args.prefix)
    set_global_seed(args.seed)
    outdir = task_output_dir(args.outdir, "pdf_report")
    search_root = Path(args.input).resolve() if args.input and Path(args.input).is_dir() else Path(args.outdir).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = outdir / output.name
    previous = Path.cwd()
    os.chdir(search_root)
    try:
        build_report(prefix, str(output), offline=args.offline)
    finally:
        os.chdir(previous)


if __name__ == "__main__":
    main()
