"""Independent selected-protein versus measured-protein Spearman analysis."""

from __future__ import annotations

import csv
import hashlib
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from core.selected_proteins import TRUE_SHAP_SOURCE_COUNTS, eligible_selected_proteins, require_current_recommendation_source
from core.publication_utils import commit_figure_files, enable_publication_figure_formats


PAIR_COLUMNS = ["SelectedProtein", "CoexpressedProtein", "SpearmanRho", "AbsSpearmanRho", "NPairwise"]
HEATMAP_STEM = "selected_coexpressed_heatmap"
MEASURED_ALL_VS_ALL_LIMIT = 50
RECOMMENDATION_SEED_LIMIT = 50
DISPLAY_EXTERNAL_LIMIT = 30
COEXPRESSION_MATRIX_CONTRACT = "complete-signed-spearman-v2"
COEXPRESSION_DISPLAY_CONTRACT = "strict_50_measured_or_30_by_50"
COEXPRESSION_DISPLAY_EVIDENCE = "signed-spearman-display-v2"
HISTORICAL_MATRIX_CONTRACT = "complete-signed-spearman-v1"


def coexpression_contract_limits(record):
    """Return measured/seed limits for the producer version, not today's defaults."""
    matrix, display = record.get("MatrixEvidenceContract"), record.get("DisplayContract")
    if matrix == COEXPRESSION_MATRIX_CONTRACT and display == COEXPRESSION_DISPLAY_CONTRACT:
        return MEASURED_ALL_VS_ALL_LIMIT, RECOMMENDATION_SEED_LIMIT
    if matrix in (None, HISTORICAL_MATRIX_CONTRACT) and display in (None, "strict_30_by_30"):
        return 30, 30
    raise ValueError("Incompatible Coexpression matrix and display contracts.")


def _checked_csv(path: Path, *, identities=()) -> pd.DataFrame:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), [])
    if not header or len(header) != len(set(header)):
        raise ValueError(f"Missing or duplicate CSV columns: {path}")
    from core.data_contracts import read_identity_csv

    return read_identity_csv(path, identities)


def _checked_proteins(names: list[str], description: str) -> None:
    if any(not name or name.strip() != name for name in names):
        raise ValueError(f"Empty or whitespace-padded {description} identifier")
    if len(names) != len(set(names)) or len(names) != len({name.casefold() for name in names}):
        raise ValueError(f"Duplicate or ambiguous {description} identifiers")


def analyze_coexpression(
    expression: pd.DataFrame,
    recommended: pd.DataFrame,
    *,
    label: str,
    covariates: tuple[str, ...] = (),
    categorical_covariates: tuple[str, ...] = (),
    identifiers: tuple[str, ...] = ("SampleID",),
    threshold: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return every qualifying pair, full signed correlation matrix and ranked seeds."""
    identifiers = tuple(dict.fromkeys(("SampleID", *identifiers)))
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Correlation threshold must be finite and between 0 and 1")
    declared = {label, *covariates, *categorical_covariates, *identifiers}
    absent = {label, *covariates, *categorical_covariates} - set(expression.columns)
    if absent:
        raise ValueError(f"Unknown expression columns: {sorted(absent)}")
    missing_identifiers = set(identifiers) - {"SampleID"} - set(expression.columns)
    if missing_identifiers:
        raise ValueError(f"Unknown identifier columns: {sorted(missing_identifiers)}")
    if not set(categorical_covariates).issubset(covariates):
        raise ValueError("Categorical covariates must be declared covariates")
    if label in covariates or label in identifiers:
        raise ValueError("Target cannot also be a covariate or identifier")
    if set(covariates) & set(identifiers):
        raise ValueError("Identifier columns cannot also be covariates")
    for identifier in identifiers:
        if identifier in expression.columns and (expression[identifier].isna().any() or expression[identifier].duplicated().any()):
            raise ValueError(f"Identifier column '{identifier}' contains missing or duplicate values")
    if len(expression.columns) != len(set(expression.columns)):
        raise ValueError("Duplicate expression columns")
    proteins = [str(name) for name in expression.columns if name not in declared]
    _checked_proteins(proteins, "measured protein")
    measurements = {}
    for name in proteins:
        values = expression[name]
        numeric = pd.to_numeric(values, errors="coerce")
        if values.notna().sum() != numeric.notna().sum():
            raise ValueError(f"Undeclared non-protein metadata or invalid protein values in column '{name}'")
        measurements[name] = numeric.replace([np.inf, -np.inf], np.nan)
    if len(proteins) <= MEASURED_ALL_VS_ALL_LIMIT:
        selected = pd.DataFrame({"Protein": proteins})
        mode, eligible_count = "all_vs_all", None
    else:
        selected, eligible_count = eligible_selected_proteins(recommended, proteins, RECOMMENDATION_SEED_LIMIT)
        mode = "selected_vs_coexpressed"
    selected_names = selected["Protein"].tolist()
    if not set(selected_names).issubset(proteins):
        raise ValueError(f"Selected proteins are absent from original expression: {sorted(set(selected_names) - set(proteins))}")
    candidates = proteins if mode == "all_vs_all" else sorted(set(proteins) - set(selected_names))
    matrix = pd.DataFrame(index=candidates, columns=selected_names, dtype=float)
    rows = []
    for position, seed in enumerate(selected_names):
        seed_values = measurements[seed]
        for candidate in (candidates[position:] if mode == "all_vs_all" else candidates):
            candidate_values = measurements[candidate]
            pair = pd.concat([seed_values, candidate_values], axis=1).dropna()
            if len(pair) < 2 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
                continue
            rho = float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman"))
            if not np.isfinite(rho):
                continue
            matrix.loc[candidate, seed] = rho
            if mode == "all_vs_all":
                matrix.loc[seed, candidate] = rho
            if abs(rho) > threshold and seed != candidate:
                rows.append((seed, candidate, rho, abs(rho), len(pair)))
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    if mode == "all_vs_all":
        pairs = pairs.rename(columns={"SelectedProtein": "ProteinA", "CoexpressedProtein": "ProteinB"})
    if not pairs.empty:
        pair_names = ["ProteinA", "ProteinB"] if mode == "all_vs_all" else ["SelectedProtein", "CoexpressedProtein"]
        pairs = pairs.sort_values(["AbsSpearmanRho", *pair_names], ascending=[False, True, True], kind="stable").reset_index(drop=True)
    matrix.attrs.update(analysis_mode=mode, measured_proteins=proteins, eligible_count=eligible_count)
    return pairs, matrix, selected


def heatmap_matrix(matrix: pd.DataFrame, ranked: pd.DataFrame, threshold: float) -> pd.DataFrame:
    if matrix.attrs.get("analysis_mode") == "all_vs_all":
        values = matrix.to_numpy(dtype=float).copy()
        np.fill_diagonal(values, np.nan)
        return matrix if np.isfinite(values).any() else matrix.iloc[0:0, 0:0]
    x_names = ranked["Protein"].tolist()[:matrix.attrs.get("seed_limit", RECOMMENDATION_SEED_LIMIT)]
    if not x_names:
        return matrix.iloc[0:0, 0:0]
    visible = matrix.loc[:, x_names]
    maxima = visible.abs().max(axis=1, skipna=True)
    eligible = maxima[maxima > threshold].sort_values(ascending=False, kind="stable")
    names = sorted(eligible.index, key=lambda name: (-float(eligible[name]), str(name)))
    y_names = names[:DISPLAY_EXTERNAL_LIMIT]
    return visible.loc[y_names]


def draw_coexpression_heatmap(matrix: pd.DataFrame, threshold: float, output_stem: Path) -> None:
    if matrix.empty:
        raise ValueError("A heatmap requires qualifying displayed pairs")
    nrows, ncols = matrix.shape
    all_vs_all = matrix.attrs.get("analysis_mode") == "all_vs_all"
    max_rows = MEASURED_ALL_VS_ALL_LIMIT if all_vs_all else DISPLAY_EXTERNAL_LIMIT
    if nrows > max_rows or ncols > RECOMMENDATION_SEED_LIMIT or (all_vs_all and nrows != ncols):
        raise ValueError(f"Coexpression display cannot exceed {max_rows} rows or {RECOMMENDATION_SEED_LIMIT} columns")
    fig, ax = plt.subplots(figsize=(max(9, 4.5 + 0.54 * ncols), max(6, 3 + 0.28 * nrows)), layout="constrained")
    cmap = LinearSegmentedColormap.from_list(
        "selected_coexpression", ["#123A70", "#FFFFFF", "#8D1E2B"],
    ).with_extremes(bad="#D1D5DB")
    values = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    if all_vs_all:
        values = np.ma.masked_where(np.triu(np.ones(matrix.shape, dtype=bool)), values)
    image = ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), interpolation="nearest", aspect="auto")
    ax.set_xticks(range(ncols), labels=matrix.columns, rotation=90, ha="center", va="top")
    ax.set_yticks(range(nrows), labels=matrix.index)
    ax.tick_params(labelsize=12)
    ax.set_xlabel("Measured Proteins" if all_vs_all else "Selected Proteins", fontsize=13)
    ax.set_ylabel("Measured Proteins" if all_vs_all else "Coexpressed Proteins", fontsize=13)
    ax.set_title("Pairwise Spearman Correlation of Measured Proteins" if all_vs_all else "Selected Protein–Coexpressed Protein Correlation Heatmap", pad=15, fontsize=16)
    for row in range(nrows):
        for column in range(ncols):
            rho = values[row, column]
            if not np.ma.is_masked(rho) and abs(float(rho)) > threshold:
                rgb = image.cmap(image.norm(float(rho)))[:3]
                foreground = "black" if np.dot(rgb, [0.2126, 0.7152, 0.0722]) > 0.55 else "white"
                ax.text(column, row, f"{float(rho):+.2f}", ha="center", va="center", fontsize=11, color=foreground)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.78, label="Spearman rho")
    colorbar.ax.tick_params(labelsize=10)
    fig.canvas.draw()
    for _ in range(3):
        renderer = fig.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer=renderer) for text in ax.texts]
        cell_width, cell_height = ax.bbox.width / ncols, ax.bbox.height / nrows
        width_factor = max([1.0, *[(box.width + 4) / cell_width for box in boxes]])
        height_factor = max([1.0, *[(box.height + 4) / cell_height for box in boxes]])
        if width_factor <= 1 and height_factor <= 1:
            break
        width, height = fig.get_size_inches()
        fig.set_size_inches(width * max(1, width_factor * 1.04), height * max(1, height_factor * 1.04))
        fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    tick_boxes = [[text.get_window_extent(renderer=renderer) for text in labels] for labels in (ax.get_xticklabels(), ax.get_yticklabels())]
    tick_overlap = sum(a.overlaps(b) for boxes in tick_boxes for index, a in enumerate(boxes) for b in boxes[index + 1:])
    annotation_boxes = [text.get_window_extent(renderer=renderer) for text in ax.texts]
    annotation_overlap = sum(a.overlaps(b) for index, a in enumerate(annotation_boxes) for b in annotation_boxes[index + 1:])
    outside_cells = 0
    for text, box in zip(ax.texts, annotation_boxes):
        x, y = text.get_position()
        corners = ax.transData.transform([[x - 0.5, y - 0.5], [x + 0.5, y + 0.5]])
        lower, upper = corners.min(axis=0), corners.max(axis=0)
        outside_cells += int(box.x0 < lower[0] or box.y0 < lower[1] or box.x1 > upper[0] or box.y1 > upper[1])
    clipped = sum(not fig.bbox.contains(*point) for boxes in tick_boxes for box in boxes for point in box.get_points())
    if tick_overlap or annotation_overlap or clipped or outside_cells:
        plt.close(fig)
        raise RuntimeError(f"Coexpression rendered text conflicts: ticks={tick_overlap}, annotations={annotation_overlap}, clipping={clipped}, outside_cells={outside_cells}")
    enable_publication_figure_formats()
    fig.savefig(Path(f"{output_stem}.png"), dpi=220, bbox_inches="tight", pad_inches=0.12,
                _publication_uniform_dpi=True)
    from PIL import Image
    with Image.open(Path(f"{output_stem}.png")) as saved:
        dpi = saved.info.get("dpi", (220, 220))
        saved_inches = [saved.width / dpi[0], saved.height / dpi[1]]
    layout = {"rows": nrows, "columns": ncols, "source_inches": fig.get_size_inches().tolist(),
              "saved_inches": saved_inches, "axis_font_pt": 12, "annotation_font_pt": 11,
              "tick_overlap": int(tick_overlap), "annotation_overlap": int(annotation_overlap), "clipping": int(clipped),
              "annotation_outside_cell": outside_cells,
              "image_sha256": _digest(Path(f"{output_stem}.png"))}
    Path(f"{output_stem}.layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    plt.close(fig)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_digest(display) -> str:
    return hashlib.sha256(json.dumps(display, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _read_coexpression_matrix(directory: Path, record: dict, rows: list[str], columns: list[str]) -> pd.DataFrame:
    from core.data_contracts import read_identity_csv

    key = record.get("MatrixIndexColumn", "Protein")
    table = read_identity_csv(directory / record["MatrixCSV"], (key,), float_precision="round_trip")
    if key not in table:
        raise ValueError("Missing measured-protein matrix index identity.")
    matrix = table.set_index(key)
    if list(matrix.index) != rows or list(matrix.columns) != columns:
        raise ValueError("Invalid complete Spearman matrix axes.")
    values = matrix.to_numpy(dtype=float)
    if np.isinf(values).any() or (np.abs(values) > 1).any():
        raise ValueError("Invalid complete Spearman matrix values.")
    return matrix


def validate_coexpression_matrix(directory: Path, record: dict) -> pd.DataFrame:
    """Verify current complete matrix evidence, including runs with no heatmap."""
    from core.data_contracts import read_identity_csv

    mode = record["analysis_mode"]
    if mode not in {"all_vs_all", "selected_vs_coexpressed"}:
        raise ValueError("Invalid coexpression matrix analysis mode.")
    all_vs_all = mode == "all_vs_all"
    measured_limit, seed_limit = coexpression_contract_limits(record)
    measured = record["MeasuredProteins"]
    columns = measured if all_vs_all else record["SelectedProteins"]
    for axis in (measured, columns):
        if not isinstance(axis, list) or any(not isinstance(name, str) for name in axis):
            raise ValueError("Invalid measured or selected Spearman matrix identities.")
        _checked_proteins(axis, "coexpression matrix")
    if all_vs_all != (len(measured) <= measured_limit):
        raise ValueError("Coexpression analysis mode contradicts the total measured-protein count.")
    if (not set(columns).issubset(measured) or len(columns) > (measured_limit if all_vs_all else seed_limit)
            or len(measured) != record["MeasuredProteinCount"]):
        raise ValueError("Invalid measured or selected Spearman matrix axes.")
    rows = measured if all_vs_all else sorted(set(measured) - set(columns))
    if not all_vs_all and (len(columns) != record["ActualSelectedCount"] or len(rows) != record["CandidateCount"]):
        raise ValueError("Invalid coexpression candidate or selected count.")
    if record.get("MatrixEvidenceContract") == COEXPRESSION_MATRIX_CONTRACT:
        if all_vs_all and record.get("RequestedSeedLimit") is not None:
            raise ValueError("All-versus-all coexpression does not use a Recommendation seed limit.")
        if not all_vs_all and (record.get("RequestedSeedLimit") != seed_limit
                               or type(record.get("EligibleTrueSHAPCount")) is not int
                               or min(seed_limit, record["EligibleTrueSHAPCount"]) != len(columns)):
            raise ValueError("Coexpression selected proteins disagree with the declared seed limit.")
    threshold = float(record["CorrelationThreshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid coexpression matrix threshold.")
    matrix = _read_coexpression_matrix(directory, record, rows, columns)
    raw = matrix.to_numpy(dtype=float)
    if all_vs_all and not np.array_equal(raw, raw.T, equal_nan=True):
        raise ValueError("Complete all-versus-all Spearman matrix is not symmetric.")
    evaluated = raw[np.tril_indices(len(rows), -1)] if all_vs_all else raw.ravel()
    above = np.abs(raw) > threshold
    if all_vs_all:
        above = np.tril(above, -1)
    expected = {(columns[j], rows[i]): raw[i, j] for i, j in zip(*np.nonzero(above))}
    left, right = ("ProteinA", "ProteinB") if all_vs_all else ("SelectedProtein", "CoexpressedProtein")
    pairs = read_identity_csv(directory / record["PairCSV"], (left, right), float_precision="round_trip")
    if list(pairs.columns) != [left, right, "SpearmanRho", "AbsSpearmanRho", "NPairwise"] or pairs.duplicated([left, right]).any():
        raise ValueError("Invalid complete coexpression pair schema or identities.")
    observed = {(a, b): rho for a, b, rho in pairs[[left, right, "SpearmanRho"]].itertuples(index=False, name=None)}
    counts = pairs["NPairwise"].to_numpy(dtype=float)
    if (expected != observed
            or not np.array_equal(pairs["SpearmanRho"].abs(), pairs["AbsSpearmanRho"])
            or not np.isfinite(counts).all() or (counts < 2).any() or (counts != np.floor(counts)).any()
            or (counts > record["InputRowCount"]).any()
            or (evaluated.size, int(np.isfinite(evaluated).sum()), len(pairs)) != (
                record["EvaluatedUniquePairs"], record["DefinedCorrelations"], record["QualifyingPairCount"])):
        raise ValueError("Complete Spearman matrix disagrees with its qualifying signed Spearman pairs or counts.")
    matrix.attrs.update(analysis_mode=mode, seed_limit=seed_limit)
    return matrix


def validate_coexpression_display(directory: Path, record: dict) -> pd.DataFrame:
    """Check the plotted numbers against the matching ordered matrix/pair evidence."""
    from core.data_contracts import read_identity_csv

    display = record["DisplayEvidence"]
    rows, cols, measured = display["rows"], display["columns"], record["MeasuredProteins"]
    for axis in (rows, cols, measured):
        if not isinstance(axis, list) or any(not isinstance(name, str) for name in axis):
            raise ValueError("Invalid protein axis in coexpression display evidence.")
        _checked_proteins(axis, "coexpression display")
    matrix = pd.DataFrame(display["values"], index=rows, columns=cols, dtype=float)
    raw = matrix.to_numpy()
    all_vs_all = record["analysis_mode"] == "all_vs_all"
    measured_limit, seed_limit = coexpression_contract_limits(record)
    if (not set(rows + cols).issubset(measured)
            or not 1 <= len(rows) <= (measured_limit if all_vs_all else DISPLAY_EXTERNAL_LIMIT)
            or not 1 <= len(cols) <= (measured_limit if all_vs_all else seed_limit)
            or matrix.shape != (record["DisplayedRows"], record["DisplayedColumns"])
            or np.isinf(raw).any() or np.any(np.abs(raw) > 1)
            or any(not isinstance(labels, list) or len(labels) != len(axis)
                   or any(not isinstance(label, str) or not label for label in labels)
                   for axis, labels in ((rows, display["row_labels"]), (cols, display["column_labels"])))):
        raise ValueError("Invalid coexpression display matrix or label axes.")
    threshold = float(record["CorrelationThreshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid coexpression display threshold.")
    if record.get("MatrixEvidenceContract") in (COEXPRESSION_MATRIX_CONTRACT, HISTORICAL_MATRIX_CONTRACT):
        authoritative = validate_coexpression_matrix(directory, record)
        ranked = pd.DataFrame({"Protein": list(authoritative.columns)})
        expected_display = heatmap_matrix(authoritative, ranked, threshold)
        if (list(expected_display.index) != rows or list(expected_display.columns) != cols
                or not np.array_equal(expected_display.to_numpy(dtype=float), raw, equal_nan=True)):
            raise ValueError("Coexpression display disagrees with its complete Spearman matrix and display rule.")
        return matrix
    left, right = ("ProteinA", "ProteinB") if all_vs_all else ("SelectedProtein", "CoexpressedProtein")
    pairs = read_identity_csv(directory / record["PairCSV"], (left, right), float_precision="round_trip")
    if (not {left, right, "SpearmanRho", "AbsSpearmanRho", "NPairwise"}.issubset(pairs)
            or pairs[[left, right]].isna().any().any() or pairs.duplicated([left, right]).any()):
        raise ValueError("Invalid coexpression pair evidence schema or identities.")
    if all_vs_all:
        authoritative = _read_coexpression_matrix(directory, record, rows, cols)
        if (rows != measured or cols != measured
                or not np.array_equal(authoritative.to_numpy(dtype=float), raw, equal_nan=True)
                or not np.array_equal(raw, raw.T, equal_nan=True)):
            raise ValueError("Coexpression display disagrees with its complete Spearman matrix.")
    elif (cols != record["SelectedProteins"] or set(rows) & set(cols)):
        raise ValueError("Coexpression display disagrees with its selected/non-selected protein axes.")
    for column in ("SpearmanRho", "AbsSpearmanRho", "NPairwise"):
        pairs[column] = pd.to_numeric(pairs[column], errors="raise")
    counts = pairs["NPairwise"].to_numpy(dtype=float)
    if (not np.isfinite(pairs["SpearmanRho"]).all()
            or not np.array_equal(pairs["SpearmanRho"].abs(), pairs["AbsSpearmanRho"])
            or not pairs["AbsSpearmanRho"].between(threshold, 1, inclusive="right").all()
            or not np.isfinite(counts).all() or (counts < 2).any() or (counts != np.floor(counts)).any()):
        raise ValueError("Invalid coexpression pair statistics.")
    expected = {(seed, protein): matrix.iat[i, j] for j, seed in enumerate(cols) for i, protein in enumerate(rows)
                if (not all_vs_all or j < i) and abs(matrix.iat[i, j]) > threshold}
    observed = {(seed, protein): rho for seed, protein, rho in pairs[[left, right, "SpearmanRho"]].itertuples(index=False, name=None)
                if seed in cols and protein in rows}
    if expected != observed:
        raise ValueError("Coexpression display disagrees with its qualifying signed Spearman pairs.")
    return matrix


def run_coexpression(
    input_csv: str | Path,
    recommended_csv: str | Path | None,
    *,
    label: str,
    prefix: str,
    outdir: str | Path,
    covariates: tuple[str, ...] = (),
    categorical_covariates: tuple[str, ...] = (),
    identifiers: tuple[str, ...] = ("SampleID",),
    threshold: float = 0.8,
) -> dict:
    if not prefix or Path(prefix).name != prefix or prefix in {".", ".."}:
        raise ValueError("A nonempty filename-safe current-run prefix is required")
    destination = Path(outdir).resolve()
    names = [f"{prefix}_{name}.csv" for name in ("measured_protein_coexpressed_pairs",
                                                 "selected_coexpressed_pairs", "measured_protein_spearman_matrix",
                                                 "selected_protein_spearman_matrix")]
    names.extend(f"{prefix}_{HEATMAP_STEM}.{ext}" for ext in ("png", "pdf", "tiff", "layout.json", "figure-formats.json"))
    manifest = f"{prefix}_selected_coexpression_manifest.json"
    names.append(manifest)
    if any((destination / name).exists() or (destination / name).is_symlink() for name in names):
        raise FileExistsError(f"Coexpression output already exists for prefix '{prefix}' in {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".coexpression-stage-", dir=destination) as directory:
        stage = Path(directory)
        record = _stage_coexpression(input_csv, recommended_csv, label=label, prefix=prefix, destination=stage,
                                      covariates=covariates, categorical_covariates=categorical_covariates,
                                      identifiers=identifiers, threshold=threshold)
        required = {record["PairCSV"], manifest}
        if record["MatrixCSV"] is not None:
            required.add(record["MatrixCSV"])
        if record["Heatmap"]:
            required.update(record["Heatmap"].values())
            required.update({record["HeatmapLayout"], f"{prefix}_{HEATMAP_STEM}.figure-formats.json"})
        if {path.name for path in stage.iterdir()} != required:
            raise ValueError(f"Incomplete staged coexpression output set for '{prefix}'.")
        commit_figure_files({destination / name: stage / name for name in names if name in required})
    return record


def _stage_coexpression(input_csv, recommended_csv, *, label, prefix, destination,
                         covariates, categorical_covariates, identifiers, threshold):
    from core.data_contracts import read_protein_evidence

    source = Path(input_csv).resolve(strict=True)
    selected_source = Path(recommended_csv).resolve(strict=True) if recommended_csv else None
    source_hash = _digest(source)
    recommended_hash = _digest(selected_source) if selected_source else None
    expression = _checked_csv(source, identities=("SampleID", *identifiers))
    if selected_source and len(set(expression.columns) - {label, "SampleID", *identifiers, *covariates,
                                                           *categorical_covariates}) > MEASURED_ALL_VS_ALL_LIMIT:
        require_current_recommendation_source(selected_source, prefix)
    recommended = read_protein_evidence(selected_source) if selected_source else pd.DataFrame()
    pairs, full_matrix, ranked = analyze_coexpression(
        expression, recommended, label=label, covariates=covariates,
        categorical_covariates=categorical_covariates, identifiers=identifiers, threshold=threshold,
    )
    display = heatmap_matrix(full_matrix, ranked, threshold)
    all_vs_all = full_matrix.attrs["analysis_mode"] == "all_vs_all"
    display_evidence = None
    stem = f"{prefix}_"
    pairs_path = destination / f"{stem}{'measured_protein_coexpressed_pairs' if all_vs_all else 'selected_coexpressed_pairs'}.csv"
    matrix_path = destination / f"{stem}{'measured' if all_vs_all else 'selected'}_protein_spearman_matrix.csv"
    heatmap_stem = destination / f"{stem}{HEATMAP_STEM}"
    manifest_path = destination / f"{stem}selected_coexpression_manifest.json"
    pairs.to_csv(pairs_path, index=False, float_format="%.17g")
    pairs_hash = _digest(pairs_path)
    matrix_index = "Protein"
    while matrix_index in full_matrix.columns:
        matrix_index = "_" + matrix_index
    full_matrix.to_csv(matrix_path, index_label=matrix_index, float_format="%.17g")
    matrix_hash = _digest(matrix_path)
    if not display.empty:
        display_evidence = {
            "rows": display.index.tolist(), "columns": display.columns.tolist(),
            "values": [[float(value) if np.isfinite(value) else None for value in row]
                       for row in display.to_numpy(dtype=float)],
        }
        # Relabel a display copy only; expression matching and CSVs use original IDs.
        if selected_source and selected_source.parent.name == "biomarker_reliability":
            from engines.report.publication_export import _publication_display_names

            labels = _publication_display_names(selected_source.parent.parent,
                                                [*display.index, *display.columns], prefix=prefix, offline=True)
            display = display.rename(index=labels, columns=labels)
        display_evidence["row_labels"] = display.index.tolist()
        display_evidence["column_labels"] = display.columns.tolist()
        draw_coexpression_heatmap(display, threshold, heatmap_stem)
        display_evidence["pairs_sha256"] = pairs_hash
        display_evidence["figure_sha256"] = _digest(Path(f"{heatmap_stem}.png"))
        display_evidence["matrix_sha256"] = matrix_hash
    if _digest(source) != source_hash or (selected_source and _digest(selected_source) != recommended_hash):
        raise ValueError("Coexpression input evidence changed while generating outputs.")
    defined_count = int(np.isfinite(full_matrix.to_numpy()[np.tril_indices(len(full_matrix), -1)]).sum()) if all_vs_all else int(np.isfinite(full_matrix.to_numpy()).sum())
    measured_count = len(full_matrix.attrs["measured_proteins"])
    if all_vs_all:
        result_status = ("insufficient_measured_proteins" if measured_count < 2 else
                         "no_usable_pairwise_correlations" if not defined_count else
                         "successful_heatmap_with_qualifying_pairs" if len(pairs) else
                         "successful_heatmap_with_zero_qualifying_pairs")
    else:
        result_status = ("no_eligible_seeds" if ranked.empty else "no_eligible_candidates" if not len(full_matrix) else
                         "no_usable_pairwise_correlations" if not defined_count else
                         "no_qualifying_pairs" if pairs.empty else "successful_heatmap")
    report = {
        "Input": str(source), "InputSHA256": source_hash, "InputRowCount": len(expression),
        "RecommendedInput": str(selected_source) if selected_source else None, "RecommendedInputSHA256": recommended_hash,
        "analysis_mode": full_matrix.attrs["analysis_mode"],
        "MeasuredProteinCount": len(full_matrix.attrs["measured_proteins"]),
        "MeasuredProteins": full_matrix.attrs["measured_proteins"],
        "EligibleTrueSHAPCount": full_matrix.attrs["eligible_count"],
        "SelectedProteins": None if all_vs_all else ranked["Protein"].tolist(),
        "SelectedTrueSHAPSourceCounts": (
            ranked[["Protein", *TRUE_SHAP_SOURCE_COUNTS]].to_dict("records")
            if set(TRUE_SHAP_SOURCE_COUNTS).issubset(ranked) else None
        ),
        "ActualSelectedCount": None if all_vs_all else len(ranked),
        "RequestedSeedLimit": None if all_vs_all else RECOMMENDATION_SEED_LIMIT,
        "Target": label, "MatrixCSV": matrix_path.name, "MatrixIndexColumn": matrix_index,
        "MatrixEvidenceContract": COEXPRESSION_MATRIX_CONTRACT,
        "SeedSelectionRule": None if all_vs_all else f"Top {RECOMMENDATION_SEED_LIMIT} eligible positive true-SHAP proteins by canonical recommendation ranking",
        "CandidateCount": None if all_vs_all else len(full_matrix),
        "EvaluatedUniquePairs": len(full_matrix) * (len(full_matrix) - 1) // 2 if all_vs_all else full_matrix.size,
        "DefinedCorrelations": defined_count,
        "ResultStatus": result_status,
        "EmptyReason": None if result_status.startswith("successful_heatmap") else result_status,
        "DisplayContract": COEXPRESSION_DISPLAY_CONTRACT, "DisplayedRows": display.shape[0], "DisplayedColumns": display.shape[1],
        "DisplayEvidence": display_evidence,
        "Prefix": prefix, "CorrelationMethod": "spearman", "CorrelationThreshold": threshold,
        "ExcludedColumns": sorted({label, "SampleID", *covariates, *categorical_covariates, *identifiers}),
        "QualifyingPairCount": len(pairs), "DisplayedSelectedCount": display.shape[1],
        "DisplayedCoexpressedCount": display.shape[0],
        "Status": "success" if not display.empty else "no_displayable_pairs" if len(pairs) else "no_qualifying_pairs",
        "PairCSV": pairs_path.name,
        "PairSHA256": pairs_hash, "MatrixSHA256": matrix_hash,
        "Heatmap": {ext.lstrip("."): Path(f"{heatmap_stem}{ext}").name for ext in (".png", ".pdf", ".tiff")} if not display.empty else {},
        "HeatmapLayout": Path(f"{heatmap_stem}.layout.json").name if not display.empty else None,
    }
    if display_evidence:
        validate_coexpression_display(destination, report)
        declaration = Path(f"{heatmap_stem}.figure-formats.json")
        figure_record = json.loads(declaration.read_text(encoding="utf-8"))
        figure_record["coexpression_display_sha256"] = _display_digest(display_evidence)
        declaration.write_text(json.dumps(figure_record) + "\n", encoding="utf-8")
        report["DisplayEvidenceContract"] = COEXPRESSION_DISPLAY_EVIDENCE
    else:
        validate_coexpression_matrix(destination, report)
    manifest_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
