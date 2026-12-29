from __future__ import annotations

import argparse
import copy
import csv
import glob
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
import warnings
import zipfile
from collections import defaultdict, deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

import matplotlib
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D, Bbox
import networkx as nx
import numpy as np
import pandas as pd
try:
    import requests
except Exception:
    requests = None

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from core.publication_utils import (
    DEFAULT_RANDOM_STATE,
    build_output_prefix,
    configure_publication_plots,
    is_component_feature,
    is_true_shap_source,
    resolve_publication_font,
    robust_minmax,
    set_global_seed,
    stage_task_inputs,
    style_publication_axis,
    task_output_dir,
    task_run_context,
    write_artifact_alias,
)

configure_publication_plots()

STRING_API = "https://string-db.org/api/tsv"
NODE_COLUMNS = [
    "Protein",
    "GeneSymbol",
    "ProteinName",
    "DisplayLabel",
    "UniProtID",
    "VerifiedSecondaryAccession",
    "EntrezID",
    "GOAnnotations",
    "GOBiologicalProcess",
    "GOMolecularFunction",
    "GOCellularComponent",
    "STRINGID",
    "STRINGPreferredName",
    "AnnotationSource",
    "AnnotationSpecies",
    "Community",
    "IsCommunityHub",
    "IsSeedBiomarker",
    "IsExpandedInteractor",
    "ConnectedSeedProtein",
    "STRINGConfidence",
    "CorrelationCoefficient",
    "CorrelationMethod",
    "ImportanceValue",
    "ImportanceType",
    "SHAP",
    "ConsensusScore",
    "StabilityScore",
    "SupportFrequency",
    "ConfidenceScore",
    "HubStability",
    "Degree",
    "Betweenness",
    "Closeness",
    "HubRank",
]
EDGE_COLUMNS = [
    "Source",
    "Target",
    "EdgeType",
    "STRINGScore",
    "CoexpressionScore",
    "Confidence",
    "IsExpandedEdge",
    "SourceSTRINGID",
    "TargetSTRINGID",
    "ConnectedSeedProtein",
    "STRINGConfidence",
    "CorrelationCoefficient",
    "CorrelationMethod",
    "ExpandedProtein",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Python PPI network analysis using provenance-aware protein importance, consensus, stability, and STRING.")
    parser.add_argument("--input", default=None, help="Task input directory containing SHAP and biomarker reliability outputs.")
    parser.add_argument("--outdir", default=".", help="Base output directory.")
    parser.add_argument("--feature_selection", choices=["yes", "no"], default="no", help="Accepted for CLI consistency.")
    parser.add_argument("--jobs", type=int, default=1, help="Accepted for CLI consistency.")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("-s", "--score_thresholdHere", type=int, default=400)
    parser.add_argument("-c", "--combined_score_thresholdHere", type=int, default=800)
    parser.add_argument("-a", "--SHAPthresh", "--top_n", dest="SHAPthresh", type=int, default=100)
    parser.add_argument("-n", "--patternChosen", type=str, default="shap_values.csv")
    parser.add_argument("-v", "--converProId", type=str, default="TRUE")
    parser.add_argument("-x", "--proteinExpFile", "--protein_expression", dest="proteinExpFile", type=str, default="Case1.csv")
    parser.add_argument("-m", "--CorMethod", "--correlation_method", dest="CorMethod", type=str, default="spearman")
    parser.add_argument("-d", "--CorThreshold", "--correlation_threshold", dest="CorThreshold", type=float, default=0.8)
    parser.add_argument("-p", "--prefix", type=str, default="")
    parser.add_argument("--species", type=int, default=9606)
    parser.add_argument("--label", default="Label")
    parser.add_argument("--identifiers", nargs="*", default=["SampleID"])
    parser.add_argument("--background-species", type=int, default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--expanded-limit", type=int, default=5)
    return parser.parse_args()


def _read_shap(path: str) -> pd.DataFrame:
    """Read a protein-importance artifact while preserving attribution provenance."""
    from core.data_contracts import read_protein_evidence

    df = read_protein_evidence(path)
    protein_col = "Protein" if "Protein" in df.columns else "Feature" if "Feature" in df.columns else None
    if protein_col is None:
        raise ValueError(f"Missing protein identities in PPI importance evidence: {path}")
    value_column = next((column for column in ("ImportanceValue", "MeanImportance", "MeanAbsSHAP",
                                              "MeanSHAP", "Global Mean", "Mean SHAP Value") if column in df), None)
    if value_column is None:
        class_columns = [name for name in df if name.startswith("Mean SHAP Value for ")]
        if not class_columns:
            raise ValueError(f"Missing explicit importance values in PPI input: {path}")
        class_values = df[class_columns].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(class_values.to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid class-specific importance values in PPI input: {path}")
        values = class_values.abs().mean(axis=1)
    else:
        values = pd.to_numeric(df[value_column], errors="raise")
    if not np.isfinite(values.dropna()).all() or (values.isna().any() and "RecommendedBiomarkerScore" not in df):
        raise ValueError(f"Invalid importance values in PPI input: {path}")
    source_col = next(
        (column for column in ("ImportanceType", "Importance_Source", "ImportanceSource") if column in df.columns),
        None,
    )
    source = (
        df[source_col].fillna("ModelSpecificImportance").astype(str)
        if source_col
        else pd.Series(["UnverifiedLegacyImportance"] * len(df), index=df.index)
    )
    is_shap = source.map(is_true_shap_source)
    for name in ("ImportanceType", "Importance_Source", "ImportanceSource"):
        if name in df:
            is_shap &= df[name].map(is_true_shap_source)
    if "IsTrueSHAP" in df:
        is_shap &= df["IsTrueSHAP"].fillna(False).astype(str).str.casefold().isin(["true", "1"])
    out = pd.DataFrame({
        "Protein": df[protein_col].astype(str),
        "ImportanceValue": values,
        "ImportanceType": source,
        "SHAP": values.where(is_shap),
    })
    out = out.loc[values.notna() & ~out["Protein"].map(is_component_feature)]
    if "FeatureRole" in df:
        out = out.loc[df.loc[out.index, "FeatureRole"].eq("BIOMARKER")]
    if df[protein_col].isna().any() or out["Protein"].duplicated().any():
        raise ValueError(f"Missing or duplicate protein identity in PPI input: {path}")
    return out.sort_values("ImportanceValue", ascending=False)


def load_importance(prefix: str, pattern: str, top_n: int, *, measured=None) -> pd.DataFrame:
    paths = sorted(glob.glob(f"{prefix}_*{pattern}")) if prefix else sorted(glob.glob(f"*{pattern}"))
    paths = [p for p in paths if "_fold" not in Path(p).name]
    frames = []
    for path in paths:
        df = _read_shap(path)
        if measured is not None:
            df = df.loc[df["Protein"].isin(measured)].copy()
        if df.empty:
            continue
        model = Path(path).name.replace(f"{Path(prefix).name}_", "").replace("_shap_values.csv", "") if prefix else Path(path).name.replace("_shap_values.csv", "")
        df["Model"] = model
        df["NormalizedImportance"] = robust_minmax(df["ImportanceValue"])
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["Protein", "ImportanceValue", "ImportanceType", "SHAP", "Occurrence"])
    combined = pd.concat(frames, ignore_index=True)
    summary = combined.groupby("Protein").agg(
        ImportanceValue=("NormalizedImportance", "mean"),
        ImportanceType=("ImportanceType", lambda values: ";".join(sorted(set(map(str, values))))),
        SHAP=("SHAP", "mean"),
        Occurrence=("Model", "nunique"),
    ).reset_index()
    return summary.sort_values(["ImportanceValue", "Occurrence"], ascending=False).head(top_n)


def _score_column(df: pd.DataFrame, options: list[str], default: float = 0.0) -> pd.Series:
    for col in options:
        if col in df.columns:
            scores = pd.to_numeric(df[col], errors="raise")
            if not np.isfinite(scores.dropna()).all():
                raise ValueError(f"Non-finite biomarker score in {col}.")
            return scores.fillna(default)
    return pd.Series([default] * len(df), index=df.index, dtype=float)


def _first_present(df: pd.DataFrame, options: list[str], default: str = "") -> pd.Series:
    for col in options:
        if col in df.columns:
            return df[col].fillna(default).astype(str)
    return pd.Series([default] * len(df), index=df.index, dtype=str)


def _clean_annotation_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "null", "na"} else text


def _display_annotation_label(gene_symbol, protein) -> str:
    return _clean_annotation_text(gene_symbol) or str(protein)


def _disambiguated_labels(proteins, mapping):
    labels = {protein: mapping.get(protein, protein) for protein in proteins}
    collisions = defaultdict(list)
    for protein, label in labels.items():
        collisions[label].append(protein)
    for label, members in collisions.items():
        if len(members) > 1:
            for protein in members:
                if protein in mapping:
                    labels[protein] = f"{label} ({protein})"
    return labels


def _empty_annotations(proteins: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "Protein": pd.Series(proteins, dtype=object),
        "GeneSymbol": [""] * len(proteins),
        "ProteinName": [""] * len(proteins),
        "UniProtID": [""] * len(proteins),
        "VerifiedSecondaryAccession": [""] * len(proteins),
        "EntrezID": [""] * len(proteins),
        "GOAnnotations": [""] * len(proteins),
        "GOBiologicalProcess": [""] * len(proteins),
        "GOMolecularFunction": [""] * len(proteins),
        "GOCellularComponent": [""] * len(proteins),
        "STRINGID": [""] * len(proteins),
        "STRINGPreferredName": [""] * len(proteins),
        "AnnotationSource": ["input"] * len(proteins),
    })


def _merge_annotation(base: pd.DataFrame, update: pd.DataFrame, source_name: str, *, rejected=None) -> pd.DataFrame:
    if update.empty:
        return base
    if "Protein" not in update:
        logging.warning("Invalid annotation schema from %s: missing Protein identity", source_name)
        return base
    identity = ("GeneSymbol", "UniProtID", "EntrezID", "STRINGID", "STRINGPreferredName")
    go_fields = ("GOAnnotations", "GOBiologicalProcess", "GOMolecularFunction", "GOCellularComponent")
    fields = [name for name in (*identity, *go_fields, "ProteinName", "VerifiedSecondaryAccession") if name in update]
    provenance = (update.groupby("Protein")["AnnotationSource"]
                  .agg(lambda rows: ";".join(sorted({token for value in rows.map(_clean_annotation_text)
                                                     for token in value.split(";") if token and token != "input"})))
                  if "AnnotationSource" in update else pd.Series(dtype=str))
    update = update.loc[update["Protein"].isin(base["Protein"]), ["Protein", *fields]].copy()
    for name in fields:
        update[name] = update[name].map(_clean_annotation_text)
    # Multiple conflicting hits are ambiguous evidence, not extra input proteins.
    conflicting = []
    for protein, group in update.groupby("Protein", sort=False):
        for field in (name for name in identity if name in fields):
            tokens = [_annotation_identity_tokens(row, field) for row in group.to_dict("records") if row[field]]
            if tokens and not set.intersection(*tokens):
                conflicting.append(protein)
                break
    if conflicting:
        if rejected is not None:
            rejected.update(map(str, conflicting))
        logging.warning("%s: ambiguous annotation identities for %d proteins (examples: %s)",
                        source_name, len(conflicting), ", ".join(map(str, conflicting[:5])))
        update = update.loc[~update["Protein"].isin(conflicting)]
    if update.empty:
        return base
    if update["Protein"].duplicated().any():
        update = update.groupby("Protein", sort=False, as_index=False).agg({
            field: _union_annotation_terms if field in go_fields
            else lambda values: next((value for value in values if value), "") for field in fields
        })
    base_lookup = base.set_index("Protein")
    conflicts = []
    for index, incoming in update.iterrows():
        current = base_lookup.loc[incoming["Protein"]].copy()
        current["Protein"] = incoming["Protein"]
        conflict = any(
            _clean_annotation_text(current[name]) and _clean_annotation_text(incoming[name])
            and not _annotation_identity_tokens(current, name).intersection(_annotation_identity_tokens(incoming, name))
            for name in ("GeneSymbol", "UniProtID", "EntrezID", "STRINGID") if name in fields
        )
        preferred = _clean_annotation_text(current["STRINGPreferredName"])
        gene = _clean_annotation_text(incoming.get("GeneSymbol", ""))
        exact_accession = str(incoming["Protein"]) in _annotation_identity_tokens(incoming, "UniProtID")
        if (not exact_accession and preferred and gene
                and preferred not in {gene, str(incoming["Protein"]), _clean_annotation_text(incoming.get("UniProtID", ""))}):
            conflict = True
        if conflict:
            conflicts.append(index)
    if conflicts:
        proteins = update.loc[conflicts, "Protein"]
        if rejected is not None:
            rejected.update(proteins.astype(str))
        logging.warning("%s: incompatible cross-source annotation for %d proteins (examples: %s)",
                        source_name, len(proteins), ", ".join(proteins.astype(str).head(5)))
        update = update.drop(conflicts)
    if update.empty:
        return base
    merged = base.merge(update, on="Protein", how="left", suffixes=("", "_new"))
    for col in fields:
        new = f"{col}_new"
        if new in merged.columns:
            current = merged[col].fillna("").astype(str)
            incoming = merged[new].fillna("").astype(str)
            if col in go_fields:
                merged[col] = [_union_annotation_terms(pair) for pair in zip(current, incoming)]
            elif col == "UniProtID" and "VerifiedSecondaryAccession" in fields:
                verified_aliases = merged.get("VerifiedSecondaryAccession_new", merged["VerifiedSecondaryAccession"])
                upgraded = current.eq(verified_aliases) & incoming.ne("")
                merged[col] = current.where(current.ne("") & ~upgraded, incoming)
            else:
                merged[col] = current.where(current.str.len() > 0, incoming)
            merged = merged.drop(columns=[new])
    populated = update.set_index("Protein").reindex(merged["Protein"]) if "Protein" in update.columns else pd.DataFrame(index=merged.index)
    has_update = populated.reindex(columns=fields).fillna("").astype(str).apply(lambda row: any(v for v in row), axis=1) if fields else pd.Series(False, index=merged.index)
    supplied = merged["Protein"].map(provenance).replace("", np.nan).fillna(source_name)
    mask = has_update.to_numpy()
    merged.loc[mask, "AnnotationSource"] = merged.loc[mask, "AnnotationSource"].astype(str) + ";" + supplied.loc[mask]
    return merged


def _union_annotation_terms(values):
    return ";".join(sorted({token.strip() for value in values
                            for token in _clean_annotation_text(value).split(";") if token.strip()}))


def _annotation_identity_tokens(row, field):
    values = set(filter(None, _clean_annotation_text(row.get(field)).split(";")))
    if field == "UniProtID":
        verified = _clean_annotation_text(row.get("VerifiedSecondaryAccession"))
        if verified and verified == _clean_annotation_text(row.get("Protein")):
            values.add(verified)
    return values


def _string_aliases(proteins: list[str], species: int, offline: bool, *, annotation_only: bool = False) -> pd.DataFrame:
    if offline or requests is None or not proteins:
        return pd.DataFrame()
    ordered = list(dict.fromkeys(map(str, proteins)))
    rows = []
    failed_batches: set[int] = set()
    deferred = []
    for start in range(0, len(ordered), 100):
        batch = ordered[start : start + 100]
        url = f"{STRING_API}/get_string_ids"
        payload = {"identifiers": "\r".join(batch), "species": species, "limit": 2}
        response = None
        if annotation_only:
            response, error = _annotation_http(requests.post, url, data=payload)
            if response is None:
                failed_batches.add(start)
                if _annotation_request_issue(error).startswith("service unavailable"):
                    deferred = ordered[start:]
                    break
                continue
        attempts = 0 if annotation_only else 3
        for attempt in range(attempts):
            try:
                response = requests.post(url, data=payload, timeout=30)
                response.raise_for_status()
                break
            except requests.exceptions.RequestException as exc:
                transient = isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)) or (
                    isinstance(exc, requests.exceptions.HTTPError)
                    and response is not None and response.status_code in {429, 502, 503, 504}
                )
                if not transient or attempt == attempts - 1:
                    failed_batches.add(start)
                    response = None
                    break
                delay = float(attempt + 1)
                if response is not None and response.headers.get("Retry-After"):
                    try:
                        retry_after = float(response.headers["Retry-After"])
                        if 0 <= retry_after <= 10:
                            delay = retry_after
                    except ValueError:
                        pass
                time.sleep(delay)
        if response is None:
            continue
        if not isinstance(response.text, str):
            failed_batches.add(start)
            continue
        lines = response.text.splitlines()
        header = lines[0].split("\t") if lines else []
        if not {"stringId", "queryIndex"}.issubset(header) or len(set(header)) != len(header):
            failed_batches.add(start)
            continue
        for line in lines[1:]:
            values = line.split("\t")
            if len(values) != len(header):
                failed_batches.add(start)
                continue
            rec = dict(zip(header, values))
            try:
                index = int(rec.get("queryIndex", ""))
                if not 0 <= index < len(batch):
                    raise ValueError("queryIndex outside request batch")
                query = batch[index]
            except ValueError:
                failed_batches.add(start)
                continue
            string_id = rec.get("stringId", "")
            taxon = f"{int(species)}."
            if ((rec.get("queryItem") and rec["queryItem"] != query)
                    or not string_id.startswith(taxon) or not string_id[len(taxon):].strip()):
                failed_batches.add(start)
                continue
            rows.append({
                "Protein": str(query),
                "GeneSymbol": rec.get("preferredName", ""),
                "STRINGID": rec.get("stringId", ""),
                "STRINGPreferredName": rec.get("preferredName", ""),
            })
    result = pd.DataFrame(rows) if rows else pd.DataFrame()
    malformed_batches = set(failed_batches)
    conflicting = []
    if not result.empty:
        conflicting = [protein for protein, group in result.groupby("Protein")
                       if group["STRINGID"].nunique() > 1 or group["STRINGPreferredName"].nunique() > 1]
        if conflicting:
            failed_batches.update((ordered.index(protein) // 100) * 100 for protein in conflicting)
            result = result.loc[~result["Protein"].isin(conflicting)]
        result = result.drop_duplicates("Protein")
    result.attrs["MappingComplete"] = not failed_batches
    if annotation_only:
        matched = set(result.get("Protein", ()))
        malformed = {protein for start in malformed_batches for protein in ordered[start:start + 100]}
        incomplete = malformed - set(deferred) - set(conflicting) - matched
        issues = {"service unavailable or deferred": deferred, "incomplete STRING batch": sorted(incomplete),
                  "ambiguous mapping": conflicting}
        result.attrs["AnnotationIssues"] = {reason: ids for reason, ids in issues.items() if ids}
        result.attrs["VerifiedNoHits"] = sorted(set(ordered) - matched - malformed - set(conflicting) - set(deferred))
    result.attrs["FailedBatches"] = len(failed_batches)
    if annotation_only and not result.attrs["MappingComplete"]:
        logged = [_log_annotation_issue(species, "STRING aliases", reason, identifiers)
                  for reason, identifiers in result.attrs["AnnotationIssues"].items()]
        if not logged or not all(logged):
            logging.warning("STRING alias annotation incomplete: %d failed batch(es), %d identifiers requested",
                            len(failed_batches), len(ordered))
    return result


def _annotation_http(send, url, **kwargs):
    """Bound a service request to two attempts, with at most a short rate-limit delay."""
    for attempt in range(2):
        response = None
        try:
            response = send(url, timeout=(3, 5), **kwargs)
            response.raise_for_status()
            return response, ""
        except requests.exceptions.RequestException as exc:
            status = getattr(response, "status_code", None)
            retryable = isinstance(exc, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)) or status in {429, 500, 502, 503, 504}
            if not retryable or attempt:
                return None, f"HTTP {status}" if status is not None else type(exc).__name__
            wait = 0.25
            if status == 429 and (retry := getattr(response, "headers", {}).get("Retry-After")):
                try:
                    wait = float(retry)
                except ValueError:
                    return None, "HTTP 429 (Retry-After exceeds local policy)"
                if not 0 <= wait <= 2:
                    return None, "HTTP 429 (Retry-After exceeds local policy)"
            time.sleep(wait)


def _annotation_request_issue(error):
    if error.startswith(("HTTP 400", "HTTP 404", "HTTP 422")):
        return f"request rejected ({error})"
    return f"service unavailable ({error})"


def _annotation_result(rows, issues, service, *, species, no_hits=()):
    for reason, proteins in issues.items():
        if not _log_annotation_issue(species, service, reason, proteins):
            logging.warning("%s annotation: %s for %d identifiers (examples: %s)",
                            service, reason, len(proteins), ", ".join(map(str, sorted(proteins)[:5])))
    result = pd.DataFrame(rows)
    result.attrs["MappingComplete"] = not issues
    result.attrs["AnnotationIssues"] = {key: sorted(value) for key, value in issues.items()}
    result.attrs["VerifiedNoHits"] = sorted(no_hits)
    return result


def _mygene_annotations(proteins: list[str], species: int, offline: bool) -> pd.DataFrame:
    if offline or requests is None or not proteins:
        return pd.DataFrame()
    issues = defaultdict(set)
    records = []
    no_hits = set()
    proteins = list(dict.fromkeys(proteins))
    pending = deque(proteins[start:start + 100] for start in range(0, len(proteins), 100))
    while pending:
        batch = pending.popleft()
        matching, error = _mygene_batch(batch, species)
        if error:
            if error.startswith("service unavailable"):
                issues[error].update(batch)
                issues[error].update(protein for rest in pending for protein in rest)
                break
            if len(batch) > 1 and ("result window exceeded" in error or error.startswith("request rejected")):
                middle = len(batch) // 2
                pending.appendleft(batch[middle:])
                pending.appendleft(batch[:middle])
                continue
            issues[error].update(batch)
            continue
        expected = set(batch)
        missing = expected - {rec["query"] for rec in matching}
        if missing:
            issues["incomplete batch response"].update(missing)
        no_hits.update(rec["query"] for rec in matching if rec.get("notfound") is True)
        records.extend(matching)
    rows = []
    expected = set(proteins)
    for rec in records:
        protein = rec.get("query")
        if not isinstance(protein, str) or protein not in expected or rec.get("notfound") is True:
            continue
        no_hits.discard(protein)
        if str(rec.get("taxid", "")) != str(species):
            issues["incompatible taxonomy"].add(protein)
            continue
        if rec.get("symbol") is not None and not isinstance(rec.get("symbol"), str):
            issues["malformed symbol"].add(protein)
            continue
        uniprot = rec.get("uniprot", "")
        if isinstance(uniprot, dict):
            identifiers = [uniprot.get(name, []) for name in ("Swiss-Prot", "TrEMBL")]
            if any(not isinstance(item, (str, list)) for item in identifiers):
                issues["malformed UniProt evidence"].add(protein)
                continue
            uniprot = [value for item in identifiers for value in ([item] if isinstance(item, str) else item)]
        if isinstance(uniprot, list) and all(isinstance(value, str) for value in uniprot):
            uniprot = ";".join(sorted(set(uniprot)))
        if not isinstance(uniprot, str) or isinstance(rec.get("entrezgene", ""), (dict, list)):
            issues["malformed identifier fields"].add(protein)
            continue
        aliases = rec.get("alias") or []
        if isinstance(aliases, str):
            aliases = [aliases]
        if not isinstance(aliases, list) or not all(isinstance(item, str) for item in aliases):
            issues["malformed alias evidence"].add(protein)
            continue
        if protein not in {rec.get("symbol"), *aliases, *uniprot.split(";")}:
            issues["unverified input identity"].add(protein)
            continue
        go = rec.get("go", "")
        go_fields = {}
        if isinstance(go, dict):
            for key, field in (("BP", "GOBiologicalProcess"), ("MF", "GOMolecularFunction"), ("CC", "GOCellularComponent")):
                value = go.get(key)
                values = value if isinstance(value, list) else [] if value is None else [value]
                terms = [item["id"] for item in values if isinstance(item, dict)
                         and isinstance(item.get("id"), str) and re.fullmatch(r"GO:[0-9]{7}", item["id"])]
                if len(terms) != len(values):
                    issues["malformed GO evidence"].add(protein)
                go_fields[field] = _union_annotation_terms(terms)
        elif go not in (None, ""):
            issues["malformed GO evidence"].add(protein)
        rows.append({
            "Protein": protein,
            "GeneSymbol": rec.get("symbol") or "",
            "UniProtID": protein if protein in uniprot.split(";") else uniprot,
            "EntrezID": str(rec.get("entrezgene", "")),
            "GOAnnotations": _union_annotation_terms(go_fields.values()),
            **go_fields,
        })
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["Protein"]].append(row)
    ambiguous = {protein for protein, hits in by_id.items()
                 if any(len({row[field] for row in hits if row[field]}) > 1
                        for field in ("GeneSymbol", "EntrezID", "UniProtID"))}
    if ambiguous:
        issues["ambiguous mapping"].update(ambiguous)
    blocked = set().union(*(ids for reason, ids in issues.items() if reason not in
                            {"unverified input identity", "incompatible taxonomy", "malformed GO evidence"}))
    return _annotation_result([row for row in rows if row["Protein"] not in blocked], issues, "MyGene",
                              species=species, no_hits=no_hits)


def _mygene_batch(batch, species):
    size, offset, rows, expected_total = 50, 0, [], None
    seen_hits = set()
    counts = defaultdict(int)
    expected = set(batch)
    while True:
        response, error = _annotation_http(
            requests.post, "https://mygene.info/v3/query",
            json={"q": batch, "scopes": "symbol,alias,uniprot", "species": str(species),
                  "fields": "symbol,alias,taxid,entrezgene,uniprot,go",
                  "size": size, "from": offset, "with_total": True},
        )
        if response is None:
            return [], _annotation_request_issue(error)
        try:
            payload = response.json()
        except ValueError:
            return [], "malformed response"
        total = payload.get("max_total") if isinstance(payload, dict) else None
        hits = payload.get("hits") if isinstance(payload, dict) else None
        if (type(total) is not int or total < 0 or not isinstance(hits, list)
                or any(not isinstance(row, dict) or not isinstance(row.get("query"), str)
                       or row["query"] not in expected for row in hits)):
            return [], "malformed response"
        if total >= 10_000:
            return [], "incomplete batch response: service result window exceeded"
        # The API reports the largest total across the requested terms. Some
        # backends may report the remaining count on a continuation page.
        if expected_total is None:
            expected_total = total
            missing = {row["query"] for row in hits if row.get("notfound") is True}
            observed = {row["query"] for row in hits if row.get("notfound") is not True}
            if missing & observed:
                return [], "inconsistent hit/no-hit evidence"
        elif total not in {expected_total, max(0, expected_total - offset)}:
            return [], "inconsistent pagination total"
        for row in hits:
            if row.get("notfound") is True:
                if not offset:
                    rows.append(row)
                continue
            identity = (row["query"], str(row["_id"]) if "_id" in row else json.dumps(row, sort_keys=True))
            if identity in seen_hits:
                return [], "duplicate paginated annotation hit"
            seen_hits.add(identity)
            counts[row["query"]] += 1
            rows.append(row)
        offset += size
        if offset >= expected_total:
            if max(counts.values(), default=0) != expected_total:
                return [], "incomplete paginated response"
            return rows, ""


def _uniprot_batch(batch, species):
    endpoint = "https://rest.uniprot.org/uniprotkb/search"
    terms = []
    for protein in batch:
        # For an isoform, fetch its parent record but require exact evidence
        # from the returned alternative-products list before resolving it.
        isoform = re.fullmatch(r"([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})-[0-9]+", protein)
        token = isoform.group(1) if isoform else protein
        quoted = '"' + token.replace("\\", "\\\\").replace('"', '\\"') + '"'
        fields = ("accession", "sec_acc", "gene_exact") if token == protein else ("accession",)
        terms.extend(f"{field}:{quoted}" for field in fields)
    query = f"({' OR '.join(terms)}) AND organism_id:{int(species)}"
    url = endpoint + "?" + urlencode({"query": query, "format": "json", "size": 50})
    seen, records, expected = set(), [], None
    while url:
        parts = urlsplit(url)
        if url in seen or parts.fragment or parts._replace(query="").geturl() != endpoint:
            return [], "invalid pagination link"
        seen.add(url)
        response, error = _annotation_http(requests.get, url)
        if response is None:
            return [], _annotation_request_issue(error)
        try:
            payload = response.json()
            page = payload["results"]
            headers = getattr(response, "headers", {})
            count = headers.get("x-total-results", headers.get("X-Total-Results"))
            if count is not None:
                count = int(count)
                if count < 0 or expected not in (None, count):
                    raise ValueError("Inconsistent count")
                expected = count
            if not isinstance(page, list) or any(not isinstance(entry, dict) for entry in page):
                raise ValueError("Invalid response rows")
        except (KeyError, TypeError, ValueError):
            return [], "malformed response"
        records.extend(page)
        link = headers.get("Link", headers.get("link", ""))
        if not isinstance(link, str):
            return [], "malformed response"
        next_rel = r'\brel\s*=\s*(?:"next"|next)(?=\s*(?:;|,|$))'
        next_urls = re.findall(r'<([^>]+)>\s*;\s*' + next_rel, link, flags=re.IGNORECASE)
        if len(next_urls) > 1 or (re.search(next_rel, link, flags=re.IGNORECASE) and not next_urls):
            return [], "invalid pagination link"
        if next_urls and (not page or expected is None or len(records) >= expected):
            return [], "inconsistent pagination total"
        url = urljoin(url, next_urls[0]) if next_urls else ""
    if expected is not None and len(records) != expected:
        return [], "incomplete paginated response"
    return records, ""


def _uniprot_entry(entry):
    accession = entry["primaryAccession"]
    taxon = entry["organism"]["taxonId"]
    if not isinstance(accession, str) or not accession or type(taxon) is not int:
        raise ValueError("Invalid accession or taxonomy")
    secondary = entry.get("secondaryAccessions", [])
    if not isinstance(secondary, list) or not all(isinstance(item, str) for item in secondary):
        raise ValueError("Invalid secondary accessions")
    genes = entry.get("genes", [])
    names = {gene["geneName"]["value"] for gene in genes if "geneName" in gene}
    symbol = genes[0].get("geneName", {}).get("value", "") if genes else ""
    description = entry.get("proteinDescription", {})
    recommended = description.get("recommendedName") or next(iter(description.get("submissionNames", [])), {})
    full_name = recommended.get("fullName", {}).get("value", "")
    isoforms = {}
    for comment in entry.get("comments", []):
        if comment.get("commentType") == "ALTERNATIVE PRODUCTS":
            for isoform in comment.get("isoforms", []):
                for identifier in isoform.get("isoformIds", []):
                    isoforms[identifier] = isoform.get("name", {}).get("value", "")
    values = {"GeneSymbol": symbol, "ProteinName": full_name, "UniProtID": accession}
    go = defaultdict(list)
    entrez = []
    for ref in entry.get("uniProtKBCrossReferences", []):
        if ref.get("database") == "GeneID":
            entrez.append(ref["id"])
        elif ref.get("database") == "GO":
            identifier = ref["id"]
            if not isinstance(identifier, str) or not re.fullmatch(r"GO:[0-9]{7}", identifier):
                raise ValueError("Invalid GO identifier")
            go["GOAnnotations"].append(identifier)
            for prop in ref.get("properties", []):
                if prop.get("key") == "GoTerm":
                    field = {"P": "GOBiologicalProcess", "F": "GOMolecularFunction",
                             "C": "GOCellularComponent"}.get(prop.get("value", "").split(":", 1)[0])
                    if field:
                        go[field].append(identifier)
    values["EntrezID"] = _union_annotation_terms(entrez)
    values.update({field: _union_annotation_terms(terms) for field, terms in go.items()})
    if not all(isinstance(v, str) for v in (*values.values(), *names, *isoforms, *isoforms.values())):
        raise ValueError("Invalid annotation fields")
    return taxon, {accession, *secondary}, names, isoforms, values


def _uniprot_rest_annotations(proteins: list[str], species: int, offline: bool) -> pd.DataFrame:
    if offline or requests is None or not proteins:
        return pd.DataFrame()
    proteins = list(dict.fromkeys(proteins))
    rows, issues, no_hits = [], defaultdict(set), set()
    pending = deque(proteins[start:start + 25] for start in range(0, len(proteins), 25))
    while pending:
        batch = pending.popleft()
        entries, error = _uniprot_batch(batch, species)
        if error:
            if error.startswith("service unavailable"):
                issues[error].update(batch)
                issues[error].update(protein for rest in pending for protein in rest)
                break
            if len(batch) > 1 and error.startswith("request rejected"):
                middle = len(batch) // 2
                pending.appendleft(batch[middle:])
                pending.appendleft(batch[:middle])
                continue
            issues[error].update(batch)
            continue
        try:
            parsed = [_uniprot_entry(entry) for entry in entries]
            if len({entry["primaryAccession"] for entry in entries}) != len(parsed):
                raise ValueError("Duplicate UniProt entries across pages")
        except (KeyError, TypeError, ValueError, AttributeError):
            issues["malformed annotation row"].update(batch)
            continue
        for protein in batch:
            matches, gene_matches, wrong_taxon = {}, {}, False
            for taxon, accessions, names, isoforms, values in parsed:
                if protein not in accessions and protein not in names and protein not in isoforms:
                    continue
                if taxon != int(species):
                    wrong_taxon = True
                    continue
                match = dict(values)
                if protein in isoforms:
                    # Parent GO is not evidence of an isoform-specific function.
                    match = {"GeneSymbol": values["GeneSymbol"], "UniProtID": protein,
                             "ProteinName": isoforms[protein], "EntrezID": values["EntrezID"]}
                if protein in accessions and protein != values["UniProtID"]:
                    match["VerifiedSecondaryAccession"] = protein
                accession = match["UniProtID"]
                bucket = matches if protein in accessions or protein in isoforms else gene_matches
                if accession in bucket and bucket[accession] != match:
                    issues["conflicting annotation rows"].add(protein)
                bucket[accession] = match
            matches = matches or gene_matches
            if len(matches) > 1:
                issues["ambiguous mapping"].add(protein)
            elif len(matches) == 1 and protein not in issues.get("conflicting annotation rows", ()):
                rows.append({"Protein": protein, **next(iter(matches.values()))})
            elif wrong_taxon:
                issues["incompatible taxonomy"].add(protein)
            elif not matches:
                no_hits.add(protein)
    return _annotation_result(rows, issues, "UniProt", species=species, no_hits=no_hits)


def _deferred_annotation(reason):
    return any(word in reason.casefold() for word in (
        "unavailable", "incomplete", "deferred", "malformed", "rejected", "pagination", "inconsistent",
    ))


@lru_cache(maxsize=4)
def _read_local_annotation_resource(path, mtime_ns, size):
    from core.data_contracts import read_identity_csv

    table = read_identity_csv(path, ("Protein", "GeneSymbol", "DatabaseVersion", "ProteinName", "GOAnnotations"))
    required = {"Protein", "AnnotationSpecies", "GeneSymbol", "DatabaseVersion"}
    if not required.issubset(table) or table[list(required)].isna().any().any():
        raise ValueError("expected Protein, AnnotationSpecies, GeneSymbol and DatabaseVersion for every row")
    species = pd.to_numeric(table["AnnotationSpecies"], errors="raise")
    if not np.isfinite(species).all() or not ((species > 0) & (species % 1 == 0)).all():
        raise ValueError("invalid taxonomy identifier")
    if table["DatabaseVersion"].nunique() != 1 or ";" in table["DatabaseVersion"].iat[0]:
        raise ValueError("expected one version identifier")
    table = table[[*sorted(required), *(name for name in ("ProteinName", "GOAnnotations") if name in table)]].copy()
    table["AnnotationSpecies"] = species.astype(int)
    table["AnnotationSource"] = "local mapping " + table["DatabaseVersion"]
    return table


def _local_annotation_resource(proteins, species):
    configured = os.environ.get("BIOMARKERML_LOCAL_ANNOTATIONS")
    if not configured or not proteins:
        return pd.DataFrame(), set()
    path = Path(configured).expanduser().resolve()
    try:
        info = path.stat()
        table = _read_local_annotation_resource(path, info.st_mtime_ns, info.st_size)
    except (ValueError, OSError) as exc:
        logging.warning("Local annotation resource unavailable (%s): %s", path, exc)
        return pd.DataFrame(), set()
    matched = table.loc[table["AnnotationSpecies"].eq(int(species)) & table["Protein"].isin(proteins)]
    ambiguous = set(matched.groupby("Protein")["GeneSymbol"].nunique().loc[lambda counts: counts.gt(1)].index)
    if ambiguous:
        run = _PUBLICATION_ANNOTATION_RUN.get()
        seen = run.setdefault("local_ambiguities", set()) if run is not None else set()
        new = {(int(species), protein) for protein in ambiguous} - seen
        if new:
            if not _log_annotation_issue(species, "Local mapping", "ambiguous mapping", (protein for _, protein in new)):
                logging.warning("Local annotation: ambiguous mapping for %d identifiers (%s)", len(new), path)
            seen.update(new)
    return matched.loc[~matched["Protein"].isin(ambiguous)], ambiguous


def annotate_proteins(proteins: list[str], species: int, offline: bool, *, annotations=None) -> pd.DataFrame:
    unique = sorted({str(p) for p in proteins if str(p)})
    local = annotations
    annotations = _empty_annotations(unique)
    if local is not None:
        annotations = _merge_annotation(annotations, annotation_rows_for_species(local, species), "verified local evidence")
    resource, ambiguous = _local_annotation_resource(unique, species)
    annotations = _merge_annotation(annotations, resource, "local mapping", rejected=ambiguous)
    resource_status = ({"Local mapping": {"complete": False, "issues": {"ambiguous mapping": sorted(ambiguous)},
                                          "no_hits": [], "requested": unique}} if ambiguous else {})
    if not unique:
        return annotations
    if offline:
        annotations["AnnotationSpecies"] = int(species)
        annotations.attrs["AnnotationServiceStatus"] = resource_status
        return annotations
    if requests is None:
        annotations["AnnotationSpecies"] = int(species)
        annotations.attrs["AnnotationServiceStatus"] = {
            "HTTP annotation": {"complete": False, "issues": {"service unavailable (missing HTTP client)": unique},
                                "no_hits": [], "requested": unique}
        }
        return annotations
    service_status = dict(resource_status)
    for source_name, loader in [
        ("STRING aliases", _string_aliases),
        ("mygene", _mygene_annotations),
        ("UniProt REST", _uniprot_rest_annotations),
    ]:
        unresolved = annotations.loc[
            ~annotations["Protein"].isin(ambiguous)
            & ~annotations["AnnotationSource"].str.contains("local mapping ", regex=False)
            & (annotations["GeneSymbol"].eq("") | annotations["GOAnnotations"].eq("") | annotations["ProteinName"].eq("")),
            "Protein",
        ].tolist()
        if not unresolved:
            continue
        run = _PUBLICATION_ANNOTATION_RUN.get()
        recovering = run is not None and run["recovering"] == int(species)
        attempted = run["service_attempts"].setdefault((int(species), source_name), set()) if run is not None else set()
        prior = run["services"].get(int(species), {}).get(source_name, {}) if run is not None else {}
        deferred = {protein for reason, ids in prior.get("issues", {}).items() if _deferred_annotation(reason)
                    for protein in ids}
        unresolved = [protein for protein in unresolved if protein not in attempted or recovering and protein in deferred]
        if not unresolved:
            continue
        attempted.update(unresolved)
        if not recovering and any(reason.startswith("service unavailable") for reason in prior.get("issues", {})):
            service_status[source_name] = {"complete": False,
                                           "issues": {"service unavailable (run circuit open)": unresolved},
                                           "no_hits": [], "requested": unresolved}
            continue
        update = (loader(unresolved, species, offline, annotation_only=True) if source_name == "STRING aliases"
                  else loader(unresolved, species, offline))
        service_status[source_name] = {
            "complete": update.attrs.get("MappingComplete"),
            "issues": update.attrs.get("AnnotationIssues", {}),
            "no_hits": update.attrs.get("VerifiedNoHits", []),
            "requested": unresolved,
        }
        if update.attrs.get("MappingComplete") is False and not service_status[source_name]["issues"]:
            service_status[source_name]["issues"] = {"incomplete service response": unresolved}
        if source_name == "STRING aliases" and "GeneSymbol" in update:
            # A STRING preferred display name is not independently a Gene Symbol.
            update = update.drop(columns="GeneSymbol")
        rejected = set()
        annotations = _merge_annotation(annotations, update, source_name, rejected=rejected)
        if rejected:
            status = service_status[source_name]
            existing = status["issues"].get("conflicting annotation identity", [])
            status["issues"] = {**status["issues"], "conflicting annotation identity": sorted(set(existing) | rejected)}
            status["complete"] = False
    annotations["AnnotationSource"] = annotations["AnnotationSource"].str.replace("input;", "", regex=False)
    annotations["AnnotationSpecies"] = int(species)
    annotations.attrs["AnnotationServiceStatus"] = service_status
    return annotations


_PUBLICATION_GENE_SYMBOL_CACHE: dict[tuple[int, str], tuple[str, bool]] = {}
_PUBLICATION_ANNOTATION_RUN = ContextVar("publication_annotation_run", default=None)
_ANNOTATION_DIAGNOSTICS = ContextVar("annotation_diagnostics", default=None)


@contextmanager
def publication_annotation_run(directory=None, prefix=None, *, inherit_target=False):
    """Share scientific reuse in nested stages but localize each stage's diagnostics."""
    run_token = target_token = None
    if _PUBLICATION_ANNOTATION_RUN.get() is None:
        run_token = _PUBLICATION_ANNOTATION_RUN.set({
            "attempted": set(), "service_attempts": {}, "records": {}, "services": {}, "labels": {},
            "finalized": set(), "recovering": None, "logged_issues": set(), "unavailable": set(), "display_outcomes": {},
        })
    if directory is not None and not (inherit_target and _ANNOTATION_DIAGNOSTICS.get() is not None):
        target_token = _ANNOTATION_DIAGNOSTICS.set((Path(directory).resolve(), prefix))
    try:
        yield
    finally:
        if target_token is not None:
            _ANNOTATION_DIAGNOSTICS.reset(target_token)
        if run_token is not None:
            run = _PUBLICATION_ANNOTATION_RUN.get()
            _PUBLICATION_ANNOTATION_RUN.reset(run_token)
            _summarize_annotation_diagnostics(run)


def _log_annotation_issue(species, service, reason, identifiers):
    from core.runtime_warnings import append_task_diagnostic

    target = _ANNOTATION_DIAGNOSTICS.get()
    run = _PUBLICATION_ANNOTATION_RUN.get()
    if target is None or run is None:
        return False
    source = service.casefold().removesuffix(" rest")
    taxon = int(species)
    ids = {str(protein) for protein in identifiers}
    report = {(target, taxon, source, reason, protein) for protein in ids}
    fresh = report - run["logged_issues"]
    if fresh:
        proteins = sorted(row[-1] for row in fresh)
        if not append_task_diagnostic(*target, "annotation", f"species={taxon} source={service} issue={reason}: "
                                      + ", ".join(proteins)):
            return False
        run["logged_issues"].update(fresh)
    if reason.startswith("service unavailable"):
        status = "service unavailable or deferred" if "or deferred" in reason else "service unavailable"
        run["unavailable"].update((taxon, source, status, protein) for protein in ids)
    return True


def _summarize_annotation_diagnostics(run):
    unresolved = defaultdict(set)
    for (taxon, protein), outcome in run["display_outcomes"].items():
        if outcome != "verified display":
            unresolved[(taxon, outcome)].add(protein)
    unavailable = defaultdict(set)
    for taxon, source, status, protein in run["unavailable"]:
        unavailable[(taxon, source, status)].add(protein)
    if not (unresolved or unavailable):
        return
    limitations = [f"species {taxon}: {len(ids)} {reason} (examples: {', '.join(sorted(ids)[:5])})"
                   for (taxon, reason), ids in sorted(unresolved.items())]
    limitations.extend(f"species {taxon}: {source} reported {status} for {len(ids)}"
                       for (taxon, source, status), ids in sorted(unavailable.items()))
    logging.warning("Annotation limitations: %s. Details in task annotation diagnostics.", "; ".join(limitations))


def annotation_rows_for_species(table: pd.DataFrame, species: int) -> pd.DataFrame:
    columns = [name for name in ("AnnotationSpecies", "GeneSymbolSpecies") if name in table]
    if not columns:
        return table.iloc[0:0]
    taxa = table[columns].apply(pd.to_numeric, errors="raise")
    return table.loc[taxa.eq(species).any(axis=1) & (taxa.isna() | taxa.eq(species)).all(axis=1)]


def _annotation_display_mapping(table):
    mapping = {}
    if not table.empty:
        for row in table.to_dict("records"):
            protein = str(row["Protein"])
            label = next((_clean_annotation_text(row.get(key)) for key in ("GeneSymbol", "ProteinName", "UniProtID")
                          if _clean_annotation_text(row.get(key)) and
                          (key != "UniProtID" or (row[key] != protein and ";" not in row[key]))), "")
            if label:
                mapping[protein] = label
    return mapping


def _merge_service_status(state, incoming):
    for service, report in incoming.items():
        output = state.setdefault(service, {"complete": True, "issues": {}, "no_hits": []})
        requested = set(report.get("requested", ()))
        output["no_hits"] = sorted((set(output["no_hits"]) - requested) | set(report["no_hits"]))
        output["issues"] = {reason: sorted(remaining) for reason, ids in output["issues"].items()
                            if (remaining := set(ids) - requested)}
        for reason, identifiers in report["issues"].items():
            output["issues"][reason] = sorted(set(output["issues"].get(reason, [])) | set(identifiers))
        output["complete"] = not output["issues"] if report["complete"] is not None else None


def publication_gene_symbol_map(
    proteins,
    *,
    species: int = 9606,
    offline: bool = False,
    annotations: pd.DataFrame | None = None,
    evidence: dict | None = None,
    display_scope=None,
    finalize_display: bool = False,
    online_proteins=None,
) -> dict[str, str]:
    """Return publication display names through the canonical PPI annotation path."""
    ordered = list(dict.fromkeys(str(protein) for protein in proteins if pd.notna(protein) and str(protein).strip()))
    mapping: dict[str, str] = {}
    has_go = False
    run = _PUBLICATION_ANNOTATION_RUN.get()
    local = pd.DataFrame()
    if annotations is not None and not annotations.empty and "Protein" in annotations.columns:
        annotation_table = annotation_rows_for_species(annotations, species).copy()
        if "GOAnnotations" in annotation_table:
            has_go = annotation_table.loc[annotation_table["Protein"].isin(ordered), "GOAnnotations"].map(_clean_annotation_text).ne("").any()
        if "GeneSymbol" not in annotation_table.columns:
            annotation_table["GeneSymbol"] = ""
        annotation_table["GeneSymbol"] = annotation_table["GeneSymbol"].map(_clean_annotation_text)
        for protein, rows in annotation_table.groupby("Protein", sort=False):
            if str(protein) not in ordered:
                continue
            for field in ("GeneSymbol", "UniProtID", "EntrezID", "STRINGID"):
                if field not in rows:
                    continue
                identities = [_annotation_identity_tokens(row, field) for row in rows.to_dict("records")
                              if _clean_annotation_text(row.get(field))]
                if identities and not set.intersection(*identities):
                    label = "Gene Symbol" if field == "GeneSymbol" else field
                    raise ValueError(f"Conflicting localized {label} evidence for {protein}.")
        for _, row in annotation_table.iterrows():
            protein = str(row["Protein"])
            symbol = _clean_annotation_text(row.get("GeneSymbol", ""))
            if symbol and protein in ordered:
                mapping[protein] = symbol
        local = annotation_table.loc[annotation_table["Protein"].isin(ordered)]

    cached_records = []
    for protein in ordered:
        key = (int(species), protein)
        if run is not None:
            if key in run["records"]:
                cached_records.append(run["records"][key])
            continue
        cached = _PUBLICATION_GENE_SYMBOL_CACHE.get(key)
        if cached is None:
            continue
        if (not isinstance(cached, tuple) or len(cached) != 2 or not isinstance(cached[0], str)
                or not _clean_annotation_text(cached[0]) or type(cached[1]) is not bool):
            _PUBLICATION_GENE_SYMBOL_CACHE.pop(key)
        elif protein not in mapping:
            cached_records.append({"Protein": protein, "GeneSymbol": cached[0], "AnnotationSource": "service cache"})
            has_go |= cached[1]
    verified = _merge_annotation(_empty_annotations(ordered), local, "verified local evidence")
    resource, ambiguous = _local_annotation_resource(ordered, species)
    verified = _merge_annotation(verified, resource, "local mapping", rejected=ambiguous)
    verified = _merge_annotation(verified, pd.DataFrame(cached_records), "verified retrieval")
    reused = set(_annotation_display_mapping(verified))
    for field in ("GOAnnotations", "ProteinName"):
        reused.update(verified.loc[verified[field].ne(""), "Protein"])
    attempted = run["attempted"] if run is not None else set()
    taxon = int(species)
    final_recovery = run is not None and finalize_display and not offline and taxon not in run["finalized"]
    deferred = {protein for status in run["services"].get(taxon, {}).values()
                for reason, ids in status["issues"].items() if _deferred_annotation(reason)
                for protein in ids} if final_recovery else set()
    cached_ids = {row["Protein"] for row in cached_records}
    online_set = set(ordered) if online_proteins is None else set(online_proteins)
    unresolved = [row.Protein for row in verified.itertuples()
                  if (not row.GeneSymbol or (not finalize_display and (not row.ProteinName or not row.GOAnnotations)))
                  and "local mapping " not in row.AnnotationSource and row.Protein not in ambiguous
                  and row.Protein in online_set
                  and ((taxon, row.Protein) not in attempted or row.Protein in deferred)
                  and (run is None or taxon not in run["finalized"])
                  and (run is not None or row.Protein not in cached_ids)]
    service_status = ({"Local mapping": {"complete": False, "issues": {"ambiguous mapping": sorted(ambiguous)},
                                          "no_hits": [], "requested": ordered}} if ambiguous else {})
    retrieved = set()
    if unresolved and not offline:
        attempted.update((int(species), protein) for protein in unresolved)
        seed = verified.loc[verified["Protein"].isin(unresolved) & verified["Protein"].isin(reused)]
        parameters = {"annotations": seed.assign(AnnotationSpecies=int(species))} if not seed.empty else {}
        if final_recovery:
            run["recovering"] = taxon
        try:
            response = annotate_proteins(unresolved, taxon, False, **parameters)
        finally:
            if final_recovery:
                run["recovering"] = None
    if final_recovery:
        run["finalized"].add(taxon)
    if unresolved and not offline:
        service_status.update(response.attrs.get("AnnotationServiceStatus", {}))
        resolved = annotation_rows_for_species(response, species)
        if not resolved.empty and resolved["Protein"].duplicated().any():
            raise ValueError("Duplicate protein identities in resolved publication annotation.")
        resolved = resolved.loc[resolved["Protein"].isin(unresolved)] if not resolved.empty else resolved
        verified = _merge_annotation(verified, resolved, "verified retrieval")
        for _, row in resolved.iterrows():
            protein = str(row["Protein"])
            label = _clean_annotation_text(row.get("GeneSymbol", ""))
            go = bool(_clean_annotation_text(row.get("GOAnnotations", "")))
            if _clean_annotation_text(row.get("AnnotationSource", "")) not in {"", "input"} or (
                    protein not in reused and (label or go or _clean_annotation_text(row.get("ProteinName")))):
                retrieved.add(protein)
            if run is not None:
                run["records"][(int(species), protein)] = row.to_dict()
            elif label and protein not in reused:
                _PUBLICATION_GENE_SYMBOL_CACHE[(int(species), protein)] = (label, go)
    if run is not None:
        for service, report in service_status.items():
            for reason, ids in report["issues"].items():
                _log_annotation_issue(taxon, service, reason, ids)
            if report.get("no_hits"):
                _log_annotation_issue(taxon, service, "verified no-hit", report["no_hits"])
        _merge_service_status(run["services"].setdefault(int(species), {}), service_status)
        service_status = run["services"][int(species)]
    verified["AnnotationSpecies"] = int(species)
    gene_symbols = verified.set_index("Protein")["GeneSymbol"]
    display = _annotation_display_mapping(verified)
    if run is not None and _ANNOTATION_DIAGNOSTICS.get() is not None:
        ambiguous_ids = {protein for report in service_status.values() for reason, ids in report["issues"].items()
                         if "ambiguous" in reason or "conflicting" in reason for protein in ids}
        statuses = run["display_outcomes"]
        outcomes = defaultdict(set)
        for protein in online_set.intersection(ordered):
            key = (taxon, protein)
            outcome = ("verified display" if protein in display else
                       "without verified localized display evidence (offline)" if offline else
                       "with unresolved ambiguous/conflicting display evidence" if protein in ambiguous_ids else
                       "without verified display mapping")
            if finalize_display or statuses.get(key) != "verified display":
                statuses[key] = outcome
                outcomes[outcome].add(protein)
        for outcome, ids in outcomes.items():
            _log_annotation_issue(taxon, "display outcome", outcome, ids)
    if evidence is not None:
        evidence["mapped_identifiers"] = [protein for protein in ordered if gene_symbols[protein]]
        evidence["display_mapped_identifiers"] = [protein for protein in ordered if protein in display]
        evidence["functional_annotation"] = bool(evidence.get("functional_annotation", False) or has_go or
                                                 verified["GOAnnotations"].ne("").any())
        verified["AnnotationStatus"] = np.select(
            [verified["GeneSymbol"].ne(""), verified["ProteinName"].ne(""), verified["Protein"].isin(display),
             verified["GOAnnotations"].ne("")],
            ["verified_gene_symbol", "verified_protein_name", "verified_accession", "verified_functional_evidence_only"],
            default="unresolved",
        )
        reasons = defaultdict(set)
        outcomes = defaultdict(set)
        for service, status in service_status.items():
            for reason, proteins_with_issue in status["issues"].items():
                reason_text = reason.casefold()
                if "ambiguous" in reason_text or "conflicting" in reason_text:
                    outcomes["AmbiguousOrConflicting"].update(proteins_with_issue)
                if "taxonomy" in reason_text:
                    outcomes["WrongSpecies"].update(proteins_with_issue)
                if any(word in reason_text for word in ("unavailable", "incomplete", "deferred", "malformed", "rejected")):
                    outcomes["IncompleteOrDeferred"].update(proteins_with_issue)
                for protein in proteins_with_issue:
                    reasons[protein].add(f"{service}: {reason}")
            outcomes["VerifiedNoHitInAtLeastOneSource"].update(status["no_hits"])
            for protein in status["no_hits"]:
                reasons[protein].add(f"{service}: verified no-hit")
        verified["UnresolvedDisplayReason"] = [
            "" if protein in display else "; ".join(sorted(reasons[protein])) or
            ("no verified localized mapping (offline)" if offline else
             "not requested for publication display" if protein not in online_set else "no verified display mapping returned")
            for protein in ordered
        ]
        evidence["annotation_table"] = verified
        evidence["service_status"] = service_status
        evidence["coverage"] = {
            "RequestedProteins": len(ordered), "VerifiedGeneSymbols": int(gene_symbols.ne("").sum()),
            "VerifiedProteinNames": int(verified["ProteinName"].ne("").sum()), "VerifiedDisplayNames": len(display),
            "VerifiedGO": int(verified["GOAnnotations"].ne("").sum()), "LocalOrCachedReuse": len(reused),
            "NewRetrievals": len(retrieved), "UnresolvedDisplays": len(ordered) - len(display),
            **{category: len(outcomes[category].intersection(ordered)) for category in
               ("AmbiguousOrConflicting", "WrongSpecies", "IncompleteOrDeferred", "VerifiedNoHitInAtLeastOneSource")},
        }
    labels = _disambiguated_labels(ordered, display)
    if run is not None and display_scope is not None:
        key = (display_scope, int(species))
        if finalize_display:
            run["labels"][key] = {identifier: labels[identifier] for identifier in display}
        else:
            labels.update({identifier: label for identifier, label in run["labels"].get(key, {}).items()
                           if identifier in labels})
    return labels


def write_shap_annotation_evidence(prefix, model, evidence):
    table = evidence.get("annotation_table")
    if table is not None and not table.empty:
        table.to_csv(f"{prefix}_{model}_shap_annotations.csv", index=False)


def load_annotation_scores(prefix: str, *, species: int | None = None) -> pd.DataFrame:
    from core.data_contracts import read_protein_evidence

    frames = []
    for path in [f"{prefix}_consensus_biomarkers.csv", f"{prefix}_biomarker_frequency.csv", f"{prefix}_recommended_biomarkers.csv"]:
        if os.path.exists(path):
            df = read_protein_evidence(path)
            if "Protein" not in df.columns and "Feature" in df.columns:
                df = df.rename(columns={"Feature": "Protein"})
            if "Protein" in df.columns:
                if df["Protein"].isna().any() or df["Protein"].duplicated().any():
                    raise ValueError(f"Missing or duplicate PPI annotation protein identity: {path}")
                frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["Protein", "ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore", "GeneSymbol", "UniProtID", "EntrezID", "GOAnnotations", "STRINGID", "STRINGPreferredName", "AnnotationSource"])
    scoped_scores = any("AnalysisMode" in frame for frame in frames)
    proteins = sorted(set().union(*[set(df["Protein"].astype(str)) for df in frames]))
    out = pd.DataFrame({"Protein": pd.Series(proteins, dtype=object)})
    annotation_state = _empty_annotations(proteins)
    for df in frames:
        annotation = (df.iloc[0:0] if species is None else annotation_rows_for_species(df, species)).reindex(df.index)
        tmp = pd.DataFrame({
            "Protein": df["Protein"].astype(str),
            "ConsensusScore": _score_column(df, ["ConsensusScore", "Consensus_Score"], default=np.nan),
            "StabilityScore": _score_column(df, ["StabilityScore", "BiomarkerStabilityScore", "Biomarker_Stability_Score"], default=np.nan),
            "SupportFrequency": _score_column(df, ["SupportFrequency", "SelectionFrequency", "Selection_Frequency"], default=np.nan),
            "ConfidenceScore": _score_column(df, ["ConfidenceScore"], default=np.nan),
            "GeneSymbol": _first_present(annotation, ["GeneSymbol", "Gene Symbol", "Symbol"]),
            "UniProtID": _first_present(annotation, ["UniProtID", "UniProt", "UniProtKB"]),
            "EntrezID": _first_present(annotation, ["EntrezID", "Entrez", "GeneID"]),
            "GOAnnotations": _first_present(annotation, ["GOAnnotations", "GO Annotation", "GO"]),
            "STRINGID": _first_present(annotation, ["STRINGID", "STRING_ID"]),
            "STRINGPreferredName": _first_present(annotation, ["STRINGPreferredName", "STRING_PreferredName"]),
            "AnnotationSource": _first_present(annotation, ["AnnotationSource"], "workflow").where(annotation["Protein"].notna(), ""),
        })
        score_columns = ["Protein", "ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore"]
        annotation_state = _merge_annotation(annotation_state, tmp.drop(columns=score_columns[1:]), "workflow")
        if scoped_scores and "AnalysisMode" not in df:
            continue  # Keep local annotations, but never use unselected models as score evidence.
        out = out.merge(tmp[score_columns], on="Protein", how="left", suffixes=("", "_new"), validate="one_to_one")
        group_proteins = (df.loc[df["ComparisonGroup"].notna(), "Protein"].astype(str)
                          if "ComparisonGroup" in df else ())
        if "AnalysisMode" in df:
            group_proteins = df["Protein"].astype(str)
        for col in ["ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore"]:
            new = f"{col}_new"
            if new in out.columns:
                merged = out[col].fillna(out[new])
                # A scoped Recommendation is authoritative, even when one of its metrics is undefined.
                out[col] = merged.where(~out["Protein"].isin(group_proteins), out[new])
                out = out.drop(columns=[new])
    for col in ["ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore"]:
        out[col] = pd.to_numeric(out[col], errors="raise")
    return out.merge(annotation_state, on="Protein", how="left", validate="one_to_one")


def _request_string(
    endpoint: str,
    proteins: list[str],
    required_score: int,
    species: int,
    limit: int | None,
    offline: bool,
    background_proteins: list[str] | None = None,
) -> pd.DataFrame:
    if not np.isfinite(required_score) or not 0 <= required_score <= 1000:
        raise ValueError("STRING confidence threshold must be between 0 and 1000.")

    def result_with_status(status: str, details: dict, rows: list[dict] | None = None) -> pd.DataFrame:
        frame = pd.DataFrame(rows, columns=EDGE_COLUMNS) if rows else pd.DataFrame(columns=EDGE_COLUMNS)
        frame.attrs["RetrievalStatus"] = status
        frame.attrs["RetrievalDetails"] = details
        return frame

    details = {
        "Endpoint": endpoint,
        "IdentifierCount": len(proteins),
        "RequestStrategy": "single_post",
        "BatchCount": 0,
        "SuccessfulRequests": 0,
        "FailedRequests": 0,
        "HTTPStatus": None,
        "FailureCategory": "",
        "RetryCount": 0,
        "Complete": False,
        "FailureReason": "",
        "FallbackUsed": False,
    }
    if offline:
        details["FailureCategory"] = "offline"
        return result_with_status("offline", details)
    if not proteins:
        details["Complete"] = True
        return result_with_status("empty", details)
    if requests is None:
        details.update(FailureCategory="service_unavailable", FailureReason="HTTP client unavailable")
        return result_with_status("failed", details)
    aliases = _string_aliases(proteins, species, offline)
    if not aliases.attrs.get("MappingComplete", True):
        details["FailureCategory"] = "alias_mapping_incomplete"
        details["FailureReason"] = f"{aliases.attrs.get('FailedBatches', 0)} query alias batch(es) failed"
        return result_with_status("incomplete", details)
    mapping = aliases
    if background_proteins:
        background = _string_aliases(background_proteins, species, offline)
        if not background.attrs.get("MappingComplete", True):
            details["FailureCategory"] = "background_alias_mapping_incomplete"
            details["FailureReason"] = f"{background.attrs.get('FailedBatches', 0)} background alias batch(es) failed"
            return result_with_status("incomplete", details)
        if not background.empty:
            mapping = pd.concat([aliases, background], ignore_index=True)
    seed_set = set(proteins)
    known_proteins = seed_set | set(background_proteins or ())
    preferred_map = {}
    id_map = {}
    conflicts = set()
    ambiguous_ids = set()
    if not mapping.empty and "STRINGID" in mapping.columns:
        valid_mapping = mapping.loc[mapping["STRINGID"].fillna("").astype(str).ne("")]
        conflicts = set(valid_mapping.groupby("Protein")["STRINGID"].nunique().loc[lambda counts: counts > 1].index)
        unique_mapping = valid_mapping.groupby("STRINGID")["Protein"].nunique()
        unique_ids = set(unique_mapping.index[unique_mapping.eq(1)])
        ambiguous_ids = set(unique_mapping.index[unique_mapping.gt(1)])
        preferred_map = (
            valid_mapping.loc[valid_mapping["STRINGID"].isin(unique_ids) & ~valid_mapping["Protein"].isin(conflicts)]
            .drop_duplicates("STRINGID").set_index("STRINGID")["Protein"].to_dict()
        )
        id_map = {protein: identifier for identifier, protein in preferred_map.items()}
    verified_proteins = seed_set & set(id_map)
    identifiers_to_query = list(dict.fromkeys(id_map.get(str(p), str(p)) for p in proteins))
    details["AmbiguousMappedIdentifierCount"] = len(ambiguous_ids)
    details["ConflictingMappedProteins"] = sorted(conflicts & seed_set)
    details["MappedIdentifierCount"] = len(verified_proteins)
    payload = {
        "identifiers": "\r".join(map(str, identifiers_to_query)),
        "species": species,
        "required_score": required_score,
    }
    if limit is not None:
        payload["limit"] = int(limit)
    url = f"{STRING_API}/{endpoint}"
    details["BatchCount"] = 1
    details["RequestURLBytes"] = len(url.encode("utf-8"))
    details["RequestBodyBytes"] = len(requests.Request("POST", url, data=payload).prepare().body)
    response = None
    for attempt in range(3):
        try:
            response = requests.post(url, data=payload, timeout=30)
            details["HTTPStatus"] = response.status_code
            response.raise_for_status()
            details["SuccessfulRequests"] = 1
            break
        except requests.exceptions.RequestException as exc:
            details["FailedRequests"] += 1
            if isinstance(exc, requests.exceptions.Timeout):
                category, transient = "timeout", True
            elif isinstance(exc, requests.exceptions.ConnectionError):
                category, transient = "connection_failure", True
            elif isinstance(exc, requests.exceptions.HTTPError):
                category = "http_failure"
                transient = response is not None and response.status_code in {429, 502, 503, 504}
            else:
                category, transient = "transport_failure", False
            details["FailureCategory"] = category
            details["FailureReason"] = f"{type(exc).__name__} (HTTP {details['HTTPStatus']})" if details["HTTPStatus"] else type(exc).__name__
            if not transient or attempt == 2:
                logging.warning("STRING %s retrieval failed: %s", endpoint, details)
                return result_with_status("failed", details)
            delay = float(attempt + 1)
            if response is not None and response.headers.get("Retry-After"):
                try:
                    retry_after = float(response.headers["Retry-After"])
                    if 0 <= retry_after <= 10:
                        delay = retry_after
                except ValueError:
                    pass
            details["RetryCount"] += 1
            time.sleep(delay)
    details["FailureCategory"] = ""
    details["FailureReason"] = ""
    lines = response.text.rstrip("\r\n").splitlines() if isinstance(response.text, str) else []
    header = lines[0].split("\t") if lines else []
    records_values = [line.split("\t") for line in lines[1:]]
    if (not {"stringId_A", "stringId_B", "preferredName_A", "preferredName_B"}.issubset(header)
            or not ({"score", "combined_score"} & set(header)) or len(set(header)) != len(header)
            or any(len(row) != len(header) for row in records_values)):
        details["FailureCategory"] = "invalid_response"
        details["FailureReason"] = "Missing required STRING TSV fields"
        logging.warning("STRING %s retrieval returned invalid TSV", endpoint)
        return result_with_status("failed", details)
    records = [dict(zip(header, row, strict=True)) for row in records_values]
    preferred_ids: dict[str, set[str]] = {}
    for rec in records:
        for side in ("A", "B"):
            name = rec.get(f"preferredName_{side}", "")
            string_id = rec.get(f"stringId_{side}", "")
            if name and string_id:
                preferred_ids.setdefault(name, set()).add(string_id)

    def endpoint_name(string_id: str, preferred: str) -> str:
        if string_id in preferred_map:
            return preferred_map[string_id]
        if (string_id not in ambiguous_ids and preferred not in id_map and preferred not in conflicts
                and preferred in seed_set and string_id == taxon_prefix + preferred
                and preferred_ids.get(preferred) == {string_id}):
            verified_proteins.add(preferred)
            return preferred
        if string_id in seed_set and string_id not in ambiguous_ids and string_id not in conflicts and string_id not in id_map:
            verified_proteins.add(string_id)
            return string_id
        return f"STRING:{string_id}" if string_id in known_proteins else string_id

    rows = []
    taxon_prefix = f"{int(species)}."
    for rec in records:
        source_id = rec.get("stringId_A", "").strip()
        target_id = rec.get("stringId_B", "").strip()
        try:
            score = float(rec.get("score") or rec.get("combined_score"))
        except (TypeError, ValueError):
            score = float("nan")
        if (not source_id.startswith(taxon_prefix) or not target_id.startswith(taxon_prefix)
                or len(source_id) == len(taxon_prefix) or len(target_id) == len(taxon_prefix)
                or not np.isfinite(score) or not 0 <= score <= 1000):
            details["FailureCategory"] = "invalid_response"
            details["FailureReason"] = "Invalid STRING endpoint or score"
            return result_with_status("failed", details)
        if source_id == target_id or _normalized_string_confidence(score) < required_score / 1000.0:
            continue
        source_name = endpoint_name(source_id, rec.get("preferredName_A", ""))
        target_name = endpoint_name(target_id, rec.get("preferredName_B", ""))
        rows.append({
            "Source": source_name,
            "Target": target_name,
            "EdgeType": "STRING",
            "STRINGScore": score,
            "CoexpressionScore": 0.0,
            "Confidence": score,
            "IsExpandedEdge": not (source_name in seed_set and target_name in seed_set),
            "SourceSTRINGID": source_id,
            "TargetSTRINGID": target_id,
        })
    result = pd.DataFrame(rows).drop_duplicates() if rows else pd.DataFrame(columns=EDGE_COLUMNS)
    details["MappedIdentifierCount"] = len(verified_proteins)
    details["UnresolvedInputIdentifiers"] = sorted(seed_set - verified_proteins)
    details["MappingComplete"] = not details["UnresolvedInputIdentifiers"]
    result.attrs["RetrievalStatus"] = ("success" if rows else "empty") if details["MappingComplete"] else "partial_mapping"
    details["Complete"] = details["MappingComplete"]
    details["ServiceResponseComplete"] = True
    result.attrs["RetrievalDetails"] = details
    return result


def string_network(
    proteins: list[str],
    required_score: int,
    species: int,
    offline: bool = False,
    background_proteins: list[str] | None = None,
) -> pd.DataFrame:
    return _request_string(
        "network",
        proteins,
        required_score,
        species,
        None,
        offline,
        background_proteins,
    )


def string_expanded_network(
    proteins: list[str],
    required_score: int,
    species: int,
    limit: int,
    offline: bool = False,
    background_proteins: list[str] | None = None,
) -> pd.DataFrame:
    expanded = _request_string(
        "interaction_partners",
        proteins,
        required_score,
        species,
        limit,
        offline,
        background_proteins,
    )
    if expanded.empty and expanded.attrs.get("RetrievalStatus") == "empty":
        fallback = string_network(proteins, required_score, species, offline, background_proteins)
        details = dict(fallback.attrs.get("RetrievalDetails", {}))
        details.update({"FallbackUsed": True, "PrimaryEndpoint": "interaction_partners", "PrimaryStatus": "empty"})
        fallback.attrs["RetrievalDetails"] = details
        fallback.attrs["PartnerRetrievalDetails"] = expanded.attrs.get("RetrievalDetails", {})
        return fallback
    return expanded


def _expression_matrix(
    protein_exp_file: str,
    excluded_columns: list[str] | tuple[str, ...] | set[str] | None = None,
    label: str = "Label",
    identifiers: tuple[str, ...] = ("SampleID",),
) -> pd.DataFrame:
    if not os.path.exists(protein_exp_file):
        return pd.DataFrame()
    with open(protein_exp_file, newline="", encoding="utf-8-sig") as handle:
        header = next(csv.reader(handle), [])
    duplicate_headers = sorted({column for column in header if header.count(column) > 1})
    if duplicate_headers:
        raise ValueError(
            "Ambiguous duplicate protein-expression columns: " + ", ".join(duplicate_headers)
        )
    identifier_columns = ("SampleID", *identifiers)
    from core.data_contracts import read_identity_csv

    df = read_identity_csv(protein_exp_file, identifier_columns)
    required = {label, *(excluded_columns or []), *(set(identifiers) - {"SampleID"})}
    if not required.issubset(df.columns):
        raise ValueError(f"Unknown expression data-role columns: {sorted(required - set(df.columns))}")
    for identifier in dict.fromkeys(identifier_columns):
        if identifier in df:
            ids = df[identifier]
            if ids.isna().any() or ids.duplicated().any() or ids.str.strip().eq("").any():
                raise ValueError(f"Expression identifiers must be non-missing and unique: {identifier}")
    excluded = {"SampleID", label, *identifiers, *(str(column) for column in (excluded_columns or []))}
    feature_cols = [column for column in df.columns if str(column) not in excluded]
    values = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    if (df[feature_cols].notna() & values.isna()).any().any():
        raise ValueError("Original expression contains undeclared non-protein metadata or nonnumeric protein values")
    return values


def _unambiguous_identifier_lookup(values) -> tuple[dict[str, str], set[str]]:
    groups: dict[str, list[str]] = {}
    for value in values:
        text = str(value)
        groups.setdefault(text.casefold(), []).append(text)
    ambiguous = {item for group in groups.values() if len(set(group)) > 1 for item in group}
    lookup = {
        key: group[0]
        for key, group in groups.items()
        if len(set(group)) == 1
    }
    return lookup, ambiguous


def _ppi_correlation_threshold(value) -> float:
    threshold = float(value)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("PPI correlation threshold must be finite and between 0 and 1.")
    return threshold


def find_correlated_candidates(
    expression: pd.DataFrame,
    seeds: list[str],
    method: str,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return measured non-seeds with strict, pairwise-finite seed correlation evidence."""
    evidence_columns = [
        "Protein",
        "ConnectedSeedProtein",
        "CorrelationCoefficient",
        "CorrelationMethod",
    ]
    rejection_columns = ["Protein", "Reason"]
    threshold = _ppi_correlation_threshold(threshold)
    if expression.empty:
        return pd.DataFrame(columns=evidence_columns), pd.DataFrame(columns=rejection_columns)
    method = str(method).lower()
    if method not in {"pearson", "spearman", "kendall"}:
        raise ValueError(f"Unsupported correlation method: {method}")

    measured_lookup, ambiguous = _unambiguous_identifier_lookup(expression.columns)
    seed_lookup, ambiguous_seeds = _unambiguous_identifier_lookup(seeds)
    seed_columns = []
    rejections = [{"Protein": protein, "Reason": "ambiguous_identifier"} for protein in sorted(ambiguous)]
    rejections.extend(
        {"Protein": protein, "Reason": "ambiguous_seed_identifier"}
        for protein in sorted(ambiguous_seeds)
    )
    for seed in seeds:
        canonical_seed = seed_lookup.get(str(seed).casefold())
        column = measured_lookup.get(str(seed).casefold())
        if canonical_seed is not None and column is not None and column not in ambiguous:
            values = pd.to_numeric(expression[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
            seed_columns.append((canonical_seed, values))
        elif canonical_seed is not None:
            rejections.append({"Protein": canonical_seed, "Reason": "unmapped_seed"})

    seed_keys = {str(seed).casefold() for seed in seeds}
    rows = []
    for candidate in map(str, expression.columns):
        if candidate in ambiguous or candidate.casefold() in seed_keys:
            continue
        candidate_values = pd.to_numeric(expression[candidate], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if candidate_values.dropna().nunique() < 2:
            rejections.append({"Protein": candidate, "Reason": "constant_or_invalid"})
            continue
        usable, qualifying = False, False
        for seed, seed_values in seed_columns:
            pair = pd.concat([seed_values, candidate_values], axis=1).dropna()
            if len(pair) < 2 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
                continue
            correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method)
            if pd.isna(correlation) or not np.isfinite(correlation):
                continue
            usable = True
            if abs(float(correlation)) > threshold:
                rows.append(
                    {
                        "Protein": candidate,
                        "ConnectedSeedProtein": seed,
                        "CorrelationCoefficient": float(correlation),
                        "CorrelationMethod": method,
                    }
                )
                qualifying = True
        if not qualifying:
            rejections.append({"Protein": candidate, "Reason": "below_correlation_threshold" if usable else "no_usable_seed_correlation"})

    evidence = pd.DataFrame(rows, columns=evidence_columns)
    if not evidence.empty:
        evidence = evidence.sort_values(
            ["Protein", "CorrelationCoefficient"],
            key=lambda series: series.abs() if series.name == "CorrelationCoefficient" else series,
            ascending=[True, False],
        ).reset_index(drop=True)
    return evidence, pd.DataFrame(rejections, columns=rejection_columns).drop_duplicates()


def _normalized_string_confidence(value) -> float:
    try:
        confidence = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Invalid STRING confidence evidence.") from exc
    if not np.isfinite(confidence) or not 0 <= confidence <= 1000:
        raise ValueError("Invalid STRING confidence evidence.")
    return confidence / 1000.0 if confidence > 1.0 else confidence


def deduplicate_undirected_edges(edges: pd.DataFrame) -> pd.DataFrame:
    if edges.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    table = edges.copy()
    for column in EDGE_COLUMNS:
        if column not in table.columns:
            table[column] = np.nan
    table["_left"] = table[["Source", "Target"]].astype(str).min(axis=1)
    table["_right"] = table[["Source", "Target"]].astype(str).max(axis=1)
    table["_expanded_order"] = table["IsExpandedEdge"].fillna(False).astype(bool).astype(int)
    table["_confidence_order"] = 0.0
    string_edges = table["EdgeType"].eq("STRING")
    table.loc[string_edges, "_confidence_order"] = (
        table.loc[string_edges, "STRINGScore"].map(_normalized_string_confidence)
    )
    table = table.sort_values(
        ["_left", "_right", "EdgeType", "_expanded_order", "_confidence_order"],
        ascending=[True, True, True, True, False],
        kind="stable",
    )
    table = table.drop_duplicates(["_left", "_right", "EdgeType"], keep="first")
    return table[EDGE_COLUMNS].reset_index(drop=True)


def filter_seed_anchored_expansion(
    final_edges: pd.DataFrame,
    standard_edges: pd.DataFrame,
    seeds: list[str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Remove final-thresholded components that have no Suggested Biomarker seed."""
    diagnostics = {
        "UnanchoredComponentCountRemoved": 0,
        "UnanchoredIntroducedNodeCountRemoved": 0,
        "UnanchoredExpansionEdgeCountRemoved": 0,
    }
    if final_edges.empty:
        return final_edges.copy(), diagnostics

    graph = nx.Graph()
    graph.add_edges_from(
        final_edges[["Source", "Target"]].dropna().astype(str).itertuples(index=False, name=None)
    )
    seed_set = set(map(str, seeds))
    standard_nodes = set(seed_set)
    if not standard_edges.empty:
        standard_nodes |= set(standard_edges["Source"].dropna().astype(str))
        standard_nodes |= set(standard_edges["Target"].dropna().astype(str))

    unanchored_components = [
        set(component)
        for component in nx.connected_components(graph)
        if not (set(component) & seed_set)
    ]
    if not unanchored_components:
        return final_edges.copy(), diagnostics

    unanchored_nodes = set().union(*unanchored_components)
    remove_mask = (
        final_edges["Source"].astype(str).isin(unanchored_nodes)
        & final_edges["Target"].astype(str).isin(unanchored_nodes)
    )
    removed = final_edges.loc[remove_mask]
    diagnostics.update(
        {
            "UnanchoredComponentCountRemoved": len(unanchored_components),
            "UnanchoredIntroducedNodeCountRemoved": len(unanchored_nodes - standard_nodes),
            "UnanchoredExpansionEdgeCountRemoved": int(
                removed.get("IsExpandedEdge", pd.Series(False, index=removed.index))
                .fillna(False)
                .astype(bool)
                .sum()
            ),
        }
    )
    return final_edges.loc[~remove_mask].copy().reset_index(drop=True), diagnostics


def select_direct_expansion(
    measured_interactions: pd.DataFrame,
    seed_interactions: pd.DataFrame,
    candidate_evidence: pd.DataFrame,
    seeds: list[str],
    string_threshold: int = 800,
    measured_proteins: set[str] | None = None,
    correlation_threshold: float = 0.8,
) -> pd.DataFrame:
    """Select direct STRING edges whose own seed has qualifying correlation evidence."""
    correlation_threshold = _ppi_correlation_threshold(correlation_threshold)
    if measured_interactions.empty or candidate_evidence.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    seed_set = set(map(str, seeds))
    measured_set = set(map(str, measured_proteins)) if measured_proteins is not None else None
    evidence = candidate_evidence.copy()
    evidence["Protein"] = evidence["Protein"].astype(str)
    evidence["ConnectedSeedProtein"] = evidence["ConnectedSeedProtein"].astype(str)
    if evidence.duplicated(["ConnectedSeedProtein", "Protein"]).any():
        raise ValueError("Duplicate seed-candidate correlation evidence in direct PPI expansion.")
    correlations = pd.to_numeric(evidence["CorrelationCoefficient"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(correlations).all() or (np.abs(correlations) > 1).any():
        raise ValueError("Invalid direct PPI expansion correlation evidence.")
    evidence_by_pair = {
        (str(row.ConnectedSeedProtein), str(row.Protein)): row
        for row in evidence.itertuples(index=False)
        if str(row.ConnectedSeedProtein) in seed_set and str(row.Protein) not in seed_set
    }
    required_confidence = float(string_threshold) / 1000.0
    if not np.isfinite(required_confidence) or not 0 <= required_confidence <= 1:
        raise ValueError("STRING confidence threshold must be between 0 and 1000.")
    selected_rows = []
    for _, row in measured_interactions.iterrows():
        if row.get("EdgeType", "STRING") != "STRING":
            continue
        source = str(row.get("Source", ""))
        target = str(row.get("Target", ""))
        pair = (source, target) if source in seed_set else (target, source) if target in seed_set else None
        if pair not in evidence_by_pair or (measured_set is not None and not {source, target}.issubset(measured_set)):
            continue
        confidence = row.get("STRINGScore", row.get("Confidence"))
        if _normalized_string_confidence(confidence) < required_confidence:
            continue
        seed, candidate = pair
        candidate_row = evidence_by_pair[pair]
        correlation = pd.to_numeric(candidate_row.CorrelationCoefficient, errors="coerce")
        if abs(correlation) <= correlation_threshold:
            continue
        correlation, confidence = float(correlation), float(confidence)
        record = {column: row.get(column, np.nan) for column in EDGE_COLUMNS}
        record.update(
            {
                "Source": source,
                "Target": target,
                "EdgeType": "STRING",
                "STRINGScore": confidence,
                "CoexpressionScore": abs(correlation),
                "Confidence": confidence,
                "IsExpandedEdge": True,
                "ConnectedSeedProtein": seed,
                "STRINGConfidence": confidence,
                "CorrelationCoefficient": correlation,
                "CorrelationMethod": str(candidate_row.CorrelationMethod),
                "ExpandedProtein": candidate,
            }
        )
        selected_rows.append(record)
    return deduplicate_undirected_edges(pd.DataFrame(selected_rows, columns=EDGE_COLUMNS))


# Retain the old import name for callers; its behavior is now direct-only.
select_first_neighbor_expansion = select_direct_expansion


def coexpression_edges(protein_exp_file: str, proteins: list[str], method: str, threshold: float) -> pd.DataFrame:
    expression = _expression_matrix(protein_exp_file)
    if expression.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    selected = [p for p in proteins if p in expression.columns]
    if len(selected) < 2:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    corr = expression[selected].corr(method=method.lower())
    rows = []
    for i, a in enumerate(selected):
        for b in selected[i + 1:]:
            value = corr.loc[a, b]
            if pd.notna(value) and abs(value) >= threshold:
                rows.append({"Source": a, "Target": b, "EdgeType": "coexpression", "STRINGScore": 0.0, "CoexpressionScore": float(abs(value)), "Confidence": float(abs(value)), "IsExpandedEdge": False})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=EDGE_COLUMNS)


def filter_expanded_interactions(
    string_edges: pd.DataFrame,
    seeds: list[str],
    protein_exp_file: str,
    method: str,
    correlation_threshold: float,
    string_threshold: int = 800,
) -> pd.DataFrame:
    correlation_threshold = _ppi_correlation_threshold(correlation_threshold)
    required_confidence = _normalized_string_confidence(string_threshold)
    if string_edges.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    expression = _expression_matrix(protein_exp_file)
    if expression.empty:
        return pd.DataFrame(columns=EDGE_COLUMNS)

    measured_lookup, _ = _unambiguous_identifier_lookup(expression.columns)
    seed_lookup, _ = _unambiguous_identifier_lookup(seeds)
    rows = []
    for _, row in string_edges.iterrows():
        source = str(row.get("Source", ""))
        target = str(row.get("Target", ""))
        source_seed = seed_lookup.get(source.casefold())
        target_seed = seed_lookup.get(target.casefold())
        if bool(source_seed) == bool(target_seed):
            continue
        seed = source_seed or target_seed
        partner_raw = target if source_seed else source
        partner = measured_lookup.get(partner_raw.casefold())
        seed_column = measured_lookup.get(str(seed).casefold())
        if partner is None or seed_column is None or partner.casefold() in seed_lookup:
            continue

        if row.get("EdgeType", "STRING") != "STRING":
            raise ValueError("Expanded STRING evidence contains a non-STRING edge.")
        confidence = row.get("STRINGScore", row.get("Confidence"))
        normalized_confidence = _normalized_string_confidence(confidence)
        if normalized_confidence < required_confidence:
            continue
        pair = expression[[seed_column, partner]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < 2 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
            continue
        correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1], method=method.lower())
        if not np.isfinite(correlation) or abs(float(correlation)) <= correlation_threshold:
            continue

        string_confidence = float(confidence)
        record = {column: row.get(column, np.nan) for column in EDGE_COLUMNS}
        if target_seed:
            record["SourceSTRINGID"], record["TargetSTRINGID"] = record["TargetSTRINGID"], record["SourceSTRINGID"]
        record.update(
            {
                "Source": str(seed),
                "Target": partner,
                "EdgeType": "STRING",
                "STRINGScore": string_confidence,
                "CoexpressionScore": abs(float(correlation)),
                "Confidence": string_confidence,
                "IsExpandedEdge": True,
                "ConnectedSeedProtein": str(seed),
                "ExpandedProtein": partner,
                "STRINGConfidence": string_confidence,
                "CorrelationCoefficient": float(correlation),
                "CorrelationMethod": method.lower(),
            }
        )
        rows.append(record)
    if not rows:
        return pd.DataFrame(columns=EDGE_COLUMNS)
    return deduplicate_undirected_edges(pd.DataFrame(rows, columns=EDGE_COLUMNS))


def _mapped_string_candidates(
    candidates: list[str],
    species: int,
    offline: bool,
) -> tuple[list[str], pd.DataFrame]:
    failure_columns = ["Protein", "Reason"]
    if not candidates:
        return [], pd.DataFrame(columns=failure_columns)
    aliases = _string_aliases(candidates, species, offline)
    if not aliases.attrs.get("MappingComplete", True):
        failures = pd.DataFrame({"Protein": candidates, "Reason": "string_mapping_incomplete"})
        failures.attrs["MappingComplete"] = False
        return [], failures
    if aliases.empty or not {"Protein", "STRINGID"}.issubset(aliases.columns):
        reason = "offline" if offline else "string_mapping_failed"
        return [], pd.DataFrame({"Protein": candidates, "Reason": reason})
    aliases = aliases.copy()
    aliases["Protein"] = aliases["Protein"].astype(str)
    aliases["STRINGID"] = aliases["STRINGID"].fillna("").astype(str)
    duplicate_ids = set(
        aliases.loc[
            aliases["STRINGID"].ne("") & aliases["STRINGID"].duplicated(keep=False),
            "STRINGID",
        ]
    )
    mapped = []
    failures = []
    alias_lookup = aliases.drop_duplicates("Protein").set_index("Protein")["STRINGID"].to_dict()
    for candidate in candidates:
        string_id = alias_lookup.get(str(candidate), "")
        if not string_id:
            failures.append({"Protein": candidate, "Reason": "string_mapping_failed"})
        elif string_id in duplicate_ids:
            failures.append({"Protein": candidate, "Reason": "ambiguous_string_identifier"})
        else:
            mapped.append(str(candidate))
    return mapped, pd.DataFrame(failures, columns=failure_columns)


def _string_retrieval_status(frame: pd.DataFrame, *, offline: bool = False) -> str:
    status = str(frame.attrs.get("RetrievalStatus", "")).strip().lower()
    if status:
        return status
    if offline:
        return "offline"
    return "success" if not frame.empty else "empty"


def _write_expansion_diagnostics(
    prefix: str,
    *,
    measured_count: int,
    mapped_seed_count: int,
    correlated_candidate_count: int,
    mapped_candidate_count: int,
    supported_candidate_count: int,
    expanded_protein_count: int,
    added_edge_count: int,
    final_expanded_edge_count: int,
    unanchored_component_count: int,
    unanchored_node_count: int,
    unanchored_edge_count: int,
    retrieval_status: str,
    standard_retrieval_status: str = "",
    standard_retrieval_details: dict | None = None,
    seed_retrieval_details: dict | None = None,
    measured_retrieval_details: dict | None = None,
    seed_mapping_complete: bool = True,
    candidate_mapping_complete: bool = True,
    mapping_failures: pd.DataFrame,
    selection_metadata: dict | None = None,
) -> None:
    retrieval_fields = (
        "Endpoint", "IdentifierCount", "MappedIdentifierCount", "RequestStrategy",
        "BatchCount", "SuccessfulRequests", "FailedRequests", "HTTPStatus",
        "FailureCategory", "RetryCount", "Complete", "FailureReason",
        "RequestURLBytes", "RequestBodyBytes",
        "FallbackUsed", "PrimaryEndpoint", "PrimaryStatus", "AmbiguousMappedIdentifierCount",
    )
    retrieval_record = {
        f"{stage}{field}": details.get(field)
        for stage, details in (
            ("StandardRetrieval", standard_retrieval_details or {}),
            ("SeedRetrieval", seed_retrieval_details or {}),
            ("MeasuredRetrieval", measured_retrieval_details or {}),
        )
        for field in retrieval_fields
    }
    pd.DataFrame(
        [
            {
                "MeasuredProteinCount": int(measured_count),
                **(selection_metadata or {}),
                "MappedSeedCount": int(mapped_seed_count),
                "HighlyCorrelatedNonSeedCandidateCount": int(correlated_candidate_count),
                "STRINGMappedCandidateCount": int(mapped_candidate_count),
                "STRINGSupportedCandidateCount": int(supported_candidate_count),
                "FinalExpandedProteinCount": int(expanded_protein_count),
                "FinalAddedEdgeCount": int(added_edge_count),
                "FinalExpandedEdgeCount": int(final_expanded_edge_count),
                "UnanchoredComponentCountRemoved": int(unanchored_component_count),
                "UnanchoredIntroducedNodeCountRemoved": int(unanchored_node_count),
                "UnanchoredExpansionEdgeCountRemoved": int(unanchored_edge_count),
                "ExpansionRetrievalStatus": str(retrieval_status),
                "ExpansionTopology": "direct_seed_candidate_only",
                "SeedRetrievalApplicability": "not_applicable_direct_only",
                "StandardRetrievalStatus": str(standard_retrieval_status),
                "SeedMappingComplete": bool(seed_mapping_complete),
                "CandidateMappingComplete": bool(candidate_mapping_complete),
                **retrieval_record,
            }
        ]
    ).to_csv(f"{prefix}_ppi_expansion_diagnostics.csv", index=False)
    failures = mapping_failures.copy()
    if failures.empty:
        failures = pd.DataFrame(columns=["Protein", "Reason"])
    failures.to_csv(f"{prefix}_ppi_expansion_mapping_failures.csv", index=False)


def build_graph(
    edges: pd.DataFrame,
    seeds: list[str],
    importance: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    expanded_metadata: bool = False,
    expanded_proteins: set[str] | None = None,
    expanded_evidence: pd.DataFrame | None = None,
) -> nx.Graph:
    graph = nx.Graph()
    graph.graph["ExpandedNetwork"] = bool(expanded_metadata)
    if not importance.empty:
        value_column = "ImportanceValue" if "ImportanceValue" in importance.columns else "SHAP"
        importance_map = importance.set_index("Protein")[value_column].to_dict()
        importance_type_map = (
            importance.set_index("Protein")["ImportanceType"].to_dict()
            if "ImportanceType" in importance.columns
            else {protein: "UnverifiedLegacyImportance" for protein in importance["Protein"].astype(str)}
        )
    else:
        importance_map = {}
        importance_type_map = {}
    shap_map = importance.set_index("Protein")["SHAP"].to_dict() if not importance.empty and "SHAP" in importance.columns else {}
    score_map = scores.set_index("Protein").to_dict(orient="index") if not scores.empty else {}
    seed_set = set(seeds)
    proteins = set(seed_set)
    if not edges.empty:
        proteins |= set(edges["Source"].dropna().astype(str)) | set(edges["Target"].dropna().astype(str))
    expanded_attributes: dict[str, dict] = {}
    if expanded_evidence is not None and not expanded_evidence.empty:
        for protein, group in expanded_evidence.groupby("Protein", sort=False):
            strongest = group.sort_values(
                "CorrelationCoefficient",
                key=lambda series: series.abs(),
                ascending=False,
            ).iloc[0]
            expanded_attributes[str(protein)] = {
                "ConnectedSeedProtein": str(strongest.get("ConnectedSeedProtein", "")),
                "STRINGConfidence": float(strongest.get("STRINGConfidence", np.nan)),
                "CorrelationCoefficient": float(strongest.get("CorrelationCoefficient", np.nan)),
                "CorrelationMethod": str(strongest.get("CorrelationMethod", "")),
            }
    elif expanded_metadata and not edges.empty:
        expanded_mask = edges["IsExpandedEdge"].astype(bool) if "IsExpandedEdge" in edges.columns else pd.Series(False, index=edges.index)
        for _, row in edges.loc[expanded_mask].iterrows():
            source = str(row.get("Source", ""))
            target = str(row.get("Target", ""))
            explicit_partner = str(row.get("ExpandedProtein", ""))
            partner = explicit_partner if explicit_partner and explicit_partner != "nan" else target if source in seed_set else source if target in seed_set else ""
            if partner:
                expanded_attributes[partner] = {
                    "ConnectedSeedProtein": str(row.get("ConnectedSeedProtein", source if source in seed_set else target)),
                    "STRINGConfidence": float(row.get("STRINGConfidence", row.get("STRINGScore", np.nan))),
                    "CorrelationCoefficient": float(row.get("CorrelationCoefficient", np.nan)),
                    "CorrelationMethod": str(row.get("CorrelationMethod", "")),
                }
    for protein in sorted(proteins):
        attrs = score_map.get(protein, {})
        is_expanded = protein in expanded_proteins if expanded_proteins is not None else protein not in seed_set
        omit_biomarker_scores = expanded_metadata and protein not in seed_set
        expansion = expanded_attributes.get(protein, {})
        graph.add_node(
            protein,
            IsSeedBiomarker=protein in seed_set,
            IsExpandedInteractor=is_expanded,
            ConnectedSeedProtein=str(expansion.get("ConnectedSeedProtein", "")),
            STRINGConfidence=float(expansion.get("STRINGConfidence", np.nan)),
            CorrelationCoefficient=float(expansion.get("CorrelationCoefficient", np.nan)),
            CorrelationMethod=str(expansion.get("CorrelationMethod", "")),
            ImportanceValue=np.nan if omit_biomarker_scores else float(importance_map.get(protein, 0.0)),
            ImportanceType="" if omit_biomarker_scores else str(importance_type_map.get(protein, "ModelSpecificImportance")),
            SHAP=np.nan if omit_biomarker_scores else float(shap_map.get(protein, np.nan)),
            ConsensusScore=np.nan if omit_biomarker_scores else float(attrs.get("ConsensusScore", np.nan)),
            StabilityScore=np.nan if omit_biomarker_scores else float(attrs.get("StabilityScore", np.nan)),
            SupportFrequency=np.nan if omit_biomarker_scores else float(attrs.get("SupportFrequency", np.nan)),
            ConfidenceScore=np.nan if omit_biomarker_scores else float(attrs.get("ConfidenceScore", np.nan)),
            GeneSymbol=_clean_annotation_text(attrs.get("GeneSymbol", "")),
            ProteinName=_clean_annotation_text(attrs.get("ProteinName", "")),
            GOBiologicalProcess=_clean_annotation_text(attrs.get("GOBiologicalProcess", "")),
            GOMolecularFunction=_clean_annotation_text(attrs.get("GOMolecularFunction", "")),
            GOCellularComponent=_clean_annotation_text(attrs.get("GOCellularComponent", "")),
            UniProtID=_clean_annotation_text(attrs.get("UniProtID", "")),
            VerifiedSecondaryAccession=_clean_annotation_text(attrs.get("VerifiedSecondaryAccession", "")),
            EntrezID=_clean_annotation_text(attrs.get("EntrezID", "")),
            GOAnnotations=_clean_annotation_text(attrs.get("GOAnnotations", "")),
            STRINGID=_clean_annotation_text(attrs.get("STRINGID", "")),
            STRINGPreferredName=_clean_annotation_text(attrs.get("STRINGPreferredName", "")),
            AnnotationSource=_clean_annotation_text(attrs.get("AnnotationSource", "")),
        )
    for _, row in edges.iterrows():
        source = str(row.get("Source", ""))
        target = str(row.get("Target", ""))
        if not source or not target or source == target:
            continue
        attrs = {col: row[col] for col in EDGE_COLUMNS if col in row and col not in {"Source", "Target"}}
        # Undirected edge iteration follows the sorted node insertion order above.
        if source > target:
            attrs["SourceSTRINGID"], attrs["TargetSTRINGID"] = attrs.get("TargetSTRINGID", ""), attrs.get("SourceSTRINGID", "")
        graph.add_edge(source, target, **attrs)
    return graph


def _community_map(graph: nx.Graph) -> dict[str, int]:
    if graph.number_of_edges() == 0:
        return {}  # Modularity is undefined without edges.
    try:
        communities = nx.community.greedy_modularity_communities(graph)
    except (nx.NetworkXException, NotImplementedError) as exc:
        warnings.warn(f"Modularity communities unavailable ({type(exc).__name__}): {exc}", RuntimeWarning)
        return {}
    mapping: dict[str, int] = {}
    for idx, community in enumerate(sorted(communities, key=len, reverse=True), start=1):
        for node in community:
            mapping[str(node)] = idx
    return mapping


def _community_hubs(graph: nx.Graph, community: dict[str, int]) -> set[str]:
    def observed_score(node, key):
        value = graph.nodes[node].get(key, np.nan)
        return value if np.isfinite(value) else -np.inf

    hubs: set[str] = set()
    for community_id in sorted(set(community.values())):
        members = [node for node in graph.nodes if community.get(str(node)) == community_id and graph.degree(node) > 0]
        if not members:
            continue
        hub = sorted(
            members,
            key=lambda node: (
                graph.degree(node),
                observed_score(node, "ConsensusScore"),
                observed_score(node, "StabilityScore"),
                observed_score(node, "ImportanceValue"),
                str(node),
            ),
            reverse=True,
        )[0]
        hubs.add(str(hub))
    return hubs


def node_table(graph: nx.Graph) -> pd.DataFrame:
    if graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=NODE_COLUMNS)
    degree = dict(graph.degree())
    betweenness = nx.betweenness_centrality(graph, normalized=True) if graph.number_of_edges() else {n: 0.0 for n in graph.nodes}
    closeness = nx.closeness_centrality(graph) if graph.number_of_edges() else {n: 0.0 for n in graph.nodes}
    community = _community_map(graph)
    community_hubs = _community_hubs(graph, community)
    rows = []
    for node, attrs in graph.nodes(data=True):
        hub_stability = (
            0.45 * float(attrs.get("StabilityScore", np.nan))
            + 0.35 * float(attrs.get("ConsensusScore", np.nan))
            + 0.20 * (1.0 if attrs.get("IsSeedBiomarker", False) else 0.0)
        )
        rows.append({
            "Protein": node,
            "GeneSymbol": _clean_annotation_text(attrs.get("GeneSymbol", "")),
            "ProteinName": _clean_annotation_text(attrs.get("ProteinName", "")),
            "DisplayLabel": _display_node_label(graph, node),
            "UniProtID": _clean_annotation_text(attrs.get("UniProtID", "")),
            "VerifiedSecondaryAccession": _clean_annotation_text(attrs.get("VerifiedSecondaryAccession", "")),
            "EntrezID": _clean_annotation_text(attrs.get("EntrezID", "")),
            "GOAnnotations": _clean_annotation_text(attrs.get("GOAnnotations", "")),
            "GOBiologicalProcess": _clean_annotation_text(attrs.get("GOBiologicalProcess", "")),
            "GOMolecularFunction": _clean_annotation_text(attrs.get("GOMolecularFunction", "")),
            "GOCellularComponent": _clean_annotation_text(attrs.get("GOCellularComponent", "")),
            "STRINGID": _clean_annotation_text(attrs.get("STRINGID", "")),
            "STRINGPreferredName": _clean_annotation_text(attrs.get("STRINGPreferredName", "")),
            "AnnotationSource": _clean_annotation_text(attrs.get("AnnotationSource", "")),
            "AnnotationSpecies": graph.graph.get("AnnotationSpecies", np.nan),
            "Community": community.get(str(node), pd.NA),
            "IsCommunityHub": str(node) in community_hubs if community else pd.NA,
            "IsSeedBiomarker": bool(attrs.get("IsSeedBiomarker", False)),
            "IsExpandedInteractor": bool(attrs.get("IsExpandedInteractor", False)),
            "ConnectedSeedProtein": str(attrs.get("ConnectedSeedProtein", "")),
            "STRINGConfidence": float(attrs.get("STRINGConfidence", np.nan)),
            "CorrelationCoefficient": float(attrs.get("CorrelationCoefficient", np.nan)),
            "CorrelationMethod": str(attrs.get("CorrelationMethod", "")),
            "ImportanceValue": float(attrs.get("ImportanceValue", np.nan)),
            "ImportanceType": str(attrs.get("ImportanceType", "")),
            "SHAP": float(attrs.get("SHAP", np.nan)),
            "ConsensusScore": float(attrs.get("ConsensusScore", np.nan)),
            "StabilityScore": float(attrs.get("StabilityScore", np.nan)),
            "SupportFrequency": float(attrs.get("SupportFrequency", np.nan)),
            "ConfidenceScore": float(attrs.get("ConfidenceScore", np.nan)),
            "HubStability": float(hub_stability),
            "Degree": int(degree.get(node, 0)),
            "Betweenness": float(betweenness.get(node, 0.0)),
            "Closeness": float(closeness.get(node, 0.0)),
        })
    df = pd.DataFrame(rows)
    order = df.loc[df["Degree"].gt(0)].sort_values(
        ["Degree", "Betweenness", "HubStability", "ConsensusScore", "Protein"],
        ascending=[False, False, False, False, True],
    ).index
    df["HubRank"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[order, "HubRank"] = np.arange(1, len(order) + 1)
    return df.sort_values("HubRank")[NODE_COLUMNS]


def edge_table(graph: nx.Graph) -> pd.DataFrame:
    rows = []
    for source, target, attrs in graph.edges(data=True):
        rows.append({
            "Source": source,
            "Target": target,
            "EdgeType": attrs.get("EdgeType", "STRING"),
            "STRINGScore": float(attrs.get("STRINGScore", 0.0)),
            "CoexpressionScore": float(attrs.get("CoexpressionScore", 0.0)),
            "Confidence": float(attrs.get("Confidence", 0.0)),
            "IsExpandedEdge": bool(attrs.get("IsExpandedEdge", False)),
            "SourceSTRINGID": attrs.get("SourceSTRINGID", ""),
            "TargetSTRINGID": attrs.get("TargetSTRINGID", ""),
            "ExpandedProtein": attrs.get("ExpandedProtein", ""),
            "ConnectedSeedProtein": attrs.get("ConnectedSeedProtein", ""),
            "STRINGConfidence": float(attrs.get("STRINGConfidence", np.nan)),
            "CorrelationCoefficient": float(attrs.get("CorrelationCoefficient", np.nan)),
            "CorrelationMethod": attrs.get("CorrelationMethod", ""),
        })
    return pd.DataFrame(rows, columns=EDGE_COLUMNS)


def _normalize_layout(pos: dict) -> dict[str, np.ndarray]:
    if not pos:
        return {}
    nodes = list(pos)
    coordinates = np.asarray([pos[node] for node in nodes], dtype=float)
    coordinates -= coordinates.mean(axis=0, keepdims=True)
    span = float(np.max(np.ptp(coordinates, axis=0)))
    if span > 0:
        coordinates /= span
    return {node: coordinates[index] for index, node in enumerate(nodes)}


def _open_connected_component_layout(
    graph: nx.Graph,
    pos: dict,
    minimum_aspect: float = 0.88,
) -> dict[str, np.ndarray]:
    """Open compressed connected components without changing graph topology."""
    opened = {
        node: np.asarray(coordinate, dtype=float).copy()
        for node, coordinate in _normalize_layout(pos).items()
    }
    for members in nx.connected_components(graph):
        if len(members) < 3:
            continue
        ordered = sorted(members, key=str)
        coordinates = np.asarray([opened[node] for node in ordered], dtype=float)
        center = coordinates.mean(axis=0)
        local = coordinates - center
        spans = np.ptp(local, axis=0)
        major = float(np.max(spans))
        minor_axis = int(np.argmin(spans))
        if major <= 1e-12 or spans[minor_axis] <= 1e-12:
            continue
        aspect = float(spans[minor_axis] / major)
        if aspect < minimum_aspect:
            local[:, minor_axis] *= float(minimum_aspect / aspect)
        for node, coordinate in zip(ordered, local + center):
            opened[node] = coordinate
    return _normalize_layout(opened)


def _expand_dense_core_regions(
    graph: nx.Graph,
    pos: dict,
    iterations: int = 160,
) -> dict[str, np.ndarray]:
    """Open only crowded neighborhoods in the largest connected component."""
    expanded = {
        node: np.asarray(coordinate, dtype=float).copy()
        for node, coordinate in pos.items()
    }
    components = list(nx.connected_components(graph))
    if not components:
        return expanded
    core = max(components, key=len)
    if len(core) < 3:
        return expanded
    ordered = sorted(core, key=str)
    coordinates = np.asarray([expanded[node] for node in ordered], dtype=float)
    anchors = coordinates.copy()
    center = coordinates.mean(axis=0)
    span = max(float(np.max(np.ptp(coordinates, axis=0))), 1e-9)
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :],
        axis=2,
    )
    distances[distances <= 1e-12] = np.inf
    nearest = np.min(distances, axis=1)
    target_distance = max(
        0.155 * span,
        float(np.quantile(nearest, 0.60)) * 1.70,
    )
    maximum_displacement = 0.36 * span

    for _ in range(iterations):
        movement = 0.0
        for left in range(len(ordered)):
            for right in range(left + 1, len(ordered)):
                delta = coordinates[right] - coordinates[left]
                distance = float(np.linalg.norm(delta))
                if distance >= target_distance:
                    continue
                if distance <= 1e-12:
                    angle = 2.0 * np.pi * (right + 1) / len(ordered)
                    direction = np.array([np.cos(angle), np.sin(angle)])
                else:
                    direction = delta / distance
                offset = 0.58 * (target_distance - distance) * direction
                coordinates[left] -= offset
                coordinates[right] += offset
                movement += float(np.linalg.norm(offset))
        coordinates += 0.014 * (anchors - coordinates)
        coordinates += center - coordinates.mean(axis=0)
        displacement = coordinates - anchors
        displacement_length = np.linalg.norm(displacement, axis=1)
        over_limit = displacement_length > maximum_displacement
        if over_limit.any():
            displacement[over_limit] *= (
                maximum_displacement / displacement_length[over_limit]
            )[:, None]
            coordinates[over_limit] = anchors[over_limit] + displacement[over_limit]
        if movement < 1e-5 * span:
            break

    for node, coordinate in zip(ordered, coordinates):
        expanded[node] = coordinate
    return expanded


def _arrange_disconnected_components(graph: nx.Graph, pos: dict) -> dict[str, np.ndarray]:
    """Pack satellite components outside the main component's bounding box."""
    components = sorted(
        (set(component) for component in nx.connected_components(graph)),
        key=lambda members: (-len(members), tuple(sorted(str(node) for node in members))),
    )
    if len(components) <= 1:
        return _normalize_layout(pos)

    connected = [members for members in components if len(members) > 1]
    isolates = [next(iter(members)) for members in components if len(members) == 1]
    arranged: dict[str, np.ndarray] = {}
    if connected:
        main_size = len(connected[0])
        satellites = len(connected) - 1
        shelf_width = .94 if satellites and len(connected[1]) >= .6 * main_size else .65
        shelf_columns = max(1, int(np.ceil(np.sqrt(satellites * shelf_width / 1.6))))
        shelf_rows = max(1, int(np.ceil(satellites / shelf_columns)))
        cell_width, cell_height = shelf_width / shelf_columns, 1.6 / shelf_rows
        for component_index, members in enumerate(connected):
            ordered = sorted(members, key=str)
            local = np.asarray([pos[node] for node in ordered], dtype=float)
            local -= local.mean(axis=0, keepdims=True)
            if len(ordered) == 2:
                local = np.asarray([[-0.5, 0.0], [0.5, 0.0]], dtype=float)
            else:
                span = float(np.max(np.ptp(local, axis=0)))
                if span > 1e-12:
                    local /= span
            if not np.isfinite(local).all() or float(np.max(np.ptp(local, axis=0))) <= 1e-12:
                angles = np.linspace(0.0, 2.0 * np.pi, len(ordered), endpoint=False)
                local = np.column_stack([np.cos(angles), np.sin(angles)])
            if component_index == 0:
                center = np.array([0., 0.])
                scale = 1.6
            else:
                row, column = divmod(component_index - 1, shelf_columns)
                center = np.array([main_right + .16 + (column + .5) * cell_width,
                                   .80 - (row + .5) * cell_height])
                scale = min(.74 * cell_width, .74 * cell_height, .82 * np.sqrt(len(ordered) / main_size))
            local -= (local.max(axis=0) + local.min(axis=0)) / 2
            if component_index == 0:
                main_right = float(local[:, 0].max() * scale)
            for node, coordinate in zip(ordered, local):
                arranged[node] = center + coordinate * scale

    ordered_isolates = sorted(isolates, key=str)
    if len(connected) == 1 and len(connected[0]) == 2 and len(ordered_isolates) >= 6:
        # Use square cells for the isolated nodes and a clear band below the
        # sole interaction; fixed shallow rows compress this sparse layout.
        columns = int(np.ceil(np.sqrt(2 * len(ordered_isolates))))
        rows = int(np.ceil(len(ordered_isolates) / columns))
        pitch = 1.44 / (columns - 1)
        for index, node in enumerate(ordered_isolates):
            row, column = divmod(index, columns)
            occupied = min(columns, len(ordered_isolates) - row * columns)
            arranged[node] = np.array([(column - (occupied - 1) / 2) * pitch,
                                       -(rows - .5 + row) * pitch])
        return _normalize_layout(arranged)

    if connected:
        columns = min(8, max(4, int(np.ceil(np.sqrt(len(ordered_isolates) * 2.4)))))
        rows = int(np.ceil(len(ordered_isolates) / columns))
        x_positions = np.linspace(-0.72, 0.72, columns)
        bottom = min(value[1] for value in arranged.values())
        y_positions = bottom - np.linspace(.17, max(.17, min(.44, .13 * rows)), rows)
    else:
        columns = max(1, int(np.ceil(np.sqrt(len(ordered_isolates)))))
        rows = int(np.ceil(len(ordered_isolates) / columns))
        x_positions = np.linspace(-0.80, 0.80, columns)
        y_positions = np.linspace(0.70, -0.70, max(1, rows))
    for index, node in enumerate(ordered_isolates):
        row, column = divmod(index, columns)
        arranged[node] = np.array([x_positions[column], y_positions[row]])

    return _normalize_layout(arranged)


def _minimum_node_distance(node_count: int) -> float:
    return float(np.clip(0.36 / np.sqrt(max(1, int(node_count))), 0.035, 0.11))


def _repel_node_positions(
    pos: dict,
    minimum_distance: float | None = None,
    iterations: int = 1000,
) -> dict[str, np.ndarray]:
    normalized = _normalize_layout(pos)
    nodes = sorted(normalized, key=str)
    coordinates = np.asarray([normalized[node] for node in nodes], dtype=float)
    minimum_distance = (
        _minimum_node_distance(len(nodes))
        if minimum_distance is None
        else float(minimum_distance)
    )
    for _ in range(iterations):
        moved = False
        for left in range(len(nodes)):
            for right in range(left + 1, len(nodes)):
                delta = coordinates[right] - coordinates[left]
                distance = float(np.linalg.norm(delta))
                if distance >= minimum_distance:
                    continue
                if distance <= 1e-12:
                    angle = 2.0 * np.pi * (right + 1) / max(2, len(nodes))
                    direction = np.array([np.cos(angle), np.sin(angle)])
                else:
                    direction = delta / distance
                offset = 0.52 * (minimum_distance - distance) * direction
                coordinates[left] -= offset
                coordinates[right] += offset
                moved = True
        coordinates -= coordinates.mean(axis=0, keepdims=True)
        span = float(np.max(np.ptp(coordinates, axis=0)))
        if span > 0:
            coordinates /= span
        if not moved:
            break
    return {node: coordinates[index] for index, node in enumerate(nodes)}


def _nearest_node_distances(pos: dict, nodes: list[str]) -> dict[str, float]:
    """Return deterministic nearest-neighbour spacing for local label bounds."""
    coordinates = np.asarray([pos[node] for node in nodes], dtype=float)
    if len(nodes) <= 1:
        return {node: 1.0 for node in nodes}
    distances = np.linalg.norm(
        coordinates[:, None, :] - coordinates[None, :, :],
        axis=2,
    )
    distances[distances <= 1e-12] = np.inf
    return {
        node: float(np.min(distances[index]))
        for index, node in enumerate(nodes)
    }


def _label_distance_bounds(
    pos: dict,
    nodes: list[str],
    degrees: dict[str, int] | None = None,
) -> dict[str, tuple[float, float]]:
    """Keep label offsets proportional to each node's local free space."""
    degrees = degrees or {}
    coordinates = np.asarray([pos[node] for node in nodes], dtype=float)
    span = max(float(np.max(np.ptp(coordinates, axis=0))), 1.0)
    nearest = _nearest_node_distances(pos, nodes)
    bounds: dict[str, tuple[float, float]] = {}
    for node in nodes:
        if degrees.get(node, 1) == 0:
            bounds[node] = (0.028 * span, 0.052 * span)
            continue
        local = nearest[node]
        minimum = max(0.032 * span, min(0.052 * span, 0.32 * local))
        maximum = min(0.082 * span, max(0.058 * span, 0.56 * local))
        bounds[node] = (minimum, max(minimum + 0.010 * span, maximum))
    return bounds


def _leader_line_required(
    node_position: np.ndarray,
    label_position: np.ndarray,
    span: float,
) -> bool:
    """Use a leader whenever a label is visibly separated from its node."""
    return float(np.linalg.norm(label_position - node_position)) > 0.024 * span


def _space_expanded_nodes(ax, graph: nx.Graph, pos: dict) -> dict[str, np.ndarray]:
    """Separate displayed markers in physical units without changing topology."""
    nodes = sorted(pos, key=str)
    points = ax.transData.transform(np.asarray([pos[node] for node in nodes], dtype=float))
    component = {
        node: index
        for index, members in enumerate(nx.connected_components(graph))
        for node in members
    }
    pixels_per_point = ax.figure.dpi / 72.0
    margin = 36.0 * pixels_per_point
    lower = np.array([ax.bbox.x0 + margin, ax.bbox.y0 + margin])
    upper = np.array([ax.bbox.x1 - margin, ax.bbox.y1 - margin])
    # Use a physical target capped by available room; do not shrink the
    # repelled positions again when the points already fit the drawing area.
    available = upper - lower
    inner_gap = min(68 * pixels_per_point, .82 * np.sqrt(np.prod(available) / len(nodes)))
    component_gap = 1.18 * inner_gap
    for _ in range(140):
        changed = False
        for left in range(len(nodes)):
            for right in range(left + 1, len(nodes)):
                target = inner_gap if component[nodes[left]] == component[nodes[right]] else component_gap
                delta = points[right] - points[left]
                distance = float(np.linalg.norm(delta))
                if distance >= target:
                    continue
                if distance <= 1e-9:
                    angle = 2.0 * np.pi * (right + 1) / len(nodes)
                    direction = np.array([np.cos(angle), np.sin(angle)])
                else:
                    direction = delta / distance
                shift = 0.52 * (target - distance) * direction
                points[left] -= shift
                points[right] += shift
                changed = True
        points = np.clip(points, lower, upper)
        if not changed:
            break
    point_low, point_high = points.min(axis=0), points.max(axis=0)
    span = np.maximum(point_high - point_low, 1.0)
    scale = min(1.22, available[0] / span[0], available[1] / span[1])
    points = (lower + upper) / 2.0 + (points - (point_low + point_high) / 2.0) * scale
    inverse = ax.transData.inverted()
    return {node: inverse.transform(points[index]) for index, node in enumerate(nodes)}


def _rendered_node_boxes(fig, node_artists: list) -> list[Bbox]:
    boxes = []
    for artist in node_artists:
        offsets = artist.get_offset_transform().transform(artist.get_offsets())
        transforms = artist.get_transforms()
        linewidths = artist.get_linewidths()
        path = artist.get_paths()[0]
        for index, offset in enumerate(offsets):
            local = path.get_extents().transformed(Affine2D(transforms[index % len(transforms)]))
            border = float(linewidths[min(index, len(linewidths) - 1)]) * fig.dpi / 144.0
            boxes.append(Bbox.from_extents(
                offset[0] + local.x0 - border,
                offset[1] + local.y0 - border,
                offset[0] + local.x1 + border,
                offset[1] + local.y1 + border,
            ))
    return boxes


def _rendered_label_box(text, renderer) -> Bbox:
    text.get_window_extent(renderer=renderer)
    text.update_bbox_position_size(renderer)
    patch = text.get_bbox_patch()
    return patch.get_window_extent(renderer=renderer) if patch else text.get_window_extent(renderer=renderer)


def _expanded_label_collisions(fig, ax, texts: list, node_boxes: list[Bbox], gap_points: float = 3.0) -> tuple[int, int, int]:
    renderer = fig.canvas.get_renderer()
    boxes = [_rendered_label_box(text, renderer) for text in texts]
    gap = gap_points * fig.dpi / 72.0
    label_label = sum(
        boxes[left].padded(gap / 2).overlaps(boxes[right].padded(gap / 2))
        for left in range(len(boxes)) for right in range(left + 1, len(boxes))
    )
    label_node = sum(
        box.padded(gap / 2).overlaps(marker.padded(gap / 2))
        for box in boxes for marker in node_boxes
    )
    clipped = sum(
        not ax.bbox.contains(box.x0, box.y0) or not ax.bbox.contains(box.x1, box.y1)
        for box in boxes
    )
    return label_label, label_node, clipped


def _rendered_edge_segments(edge_artists: list) -> list[np.ndarray]:
    return [
        artist.get_transform().transform(segment)
        for artist in edge_artists
        for segment in artist.get_segments()
    ]


def _rendered_edge_strokes(artist, dpi):
    widths = np.asarray(artist.get_linewidths(), dtype=float)
    if widths.ndim != 1 or not widths.size or not np.isfinite(widths).all() or (widths < 0).any():
        raise ValueError("Invalid rendered PPI edge linewidths.")
    transform = artist.get_transform()
    for index, segment in enumerate(artist.get_segments()):
        yield transform.transform(segment), widths[index % widths.size] * dpi / 144


def _rendered_decoration_edge_conflicts(edge_artists, decorations, dpi):
    from matplotlib.path import Path as MplPath

    strokes = [(MplPath(segment), radius) for artist in edge_artists
               for segment, radius in _rendered_edge_strokes(artist, dpi)]
    return sum(path.intersects_bbox(box.padded(radius), filled=False)
               for path, radius in strokes for box in decorations)


def _rendered_edge_conflicts(fig, texts: list, marker_boxes: list[Bbox], marker_nodes: list[str], edge_artists: list, edge_endpoints: list[tuple[str, str]]) -> tuple[int, int]:
    from matplotlib.path import Path as MplPath

    renderer = fig.canvas.get_renderer()
    label_boxes = [_rendered_label_box(text, renderer) for text in texts]
    strokes = [(MplPath(segment), radius) for artist in edge_artists
               for segment, radius in _rendered_edge_strokes(artist, fig.dpi)]
    gap = 2.0 * fig.dpi / 72.0
    label_edge = sum(
        path.intersects_bbox(box.padded(gap + radius), filled=False)
        for path, radius in strokes for box in label_boxes
    )
    node_edge = sum(
        node not in edge_endpoints[index] and path.intersects_bbox(box.padded(gap + radius), filled=False)
        for index, (path, radius) in enumerate(strokes)
        for node, box in zip(marker_nodes, marker_boxes)
    )
    return label_edge, node_edge


def _place_expanded_labels(fig, ax, texts: list, nodes: list[str], pos: dict, node_artists: list, edge_artists: list | None = None) -> dict[str, np.ndarray]:
    """Use rendered boxes and retain the best complete arrangement after bounded retries."""
    if len(texts) != len(nodes) or len(set(nodes)) != len(nodes) or set(nodes) != set(pos):
        raise ValueError("PPI placement requires one label per positioned node.")
    directions = np.asarray([
        [np.cos(angle), np.sin(angle)]
        for angle in np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 24, endpoint=False)
    ])
    from matplotlib.path import Path as MplPath

    edge_artists = edge_artists or []
    fig.canvas.draw()
    best = {node: np.asarray(pos[node], dtype=float) for node in nodes}
    best_score = sum(_expanded_label_collisions(fig, ax, texts, _rendered_node_boxes(fig, node_artists)))
    for attempt in range(3):
        fig._ppi_geometry_attempts = attempt + 1
        if attempt:
            width, height = fig.get_size_inches()
            fig.set_size_inches(width * 1.12, height * 1.12)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        marker_boxes = _rendered_node_boxes(fig, node_artists)
        if len(marker_boxes) != len(nodes):
            raise ValueError("PPI placement requires one marker per positioned node.")
        # Increasing the canvas can separate fixed-size markers as well as labels.
        if (any(not ax.bbox.contains(box.x0, box.y0) or not ax.bbox.contains(box.x1, box.y1)
                for box in marker_boxes)
                or any(box.overlaps(other) for i, box in enumerate(marker_boxes)
                       for other in marker_boxes[i + 1:])):
            continue
        edge_paths = [(MplPath(segment), radius) for artist in edge_artists
                      for segment, radius in _rendered_edge_strokes(artist, fig.dpi)]
        marker_centers = ax.transData.transform(np.asarray([pos[node] for node in nodes]))
        gap = 3.0 * fig.dpi / 72.0
        usable = ax.bbox.padded(-gap)
        placed: list[Bbox] = []
        positions = {}
        for index, (node, text) in enumerate(zip(nodes, texts)):
            anchor = marker_centers[index]
            accepted = False
            edge_fallback = None
            for radius_pt in np.arange(12.0, 169.0, 6.0):
                for direction in directions:
                    candidate = anchor + direction * radius_pt * fig.dpi / 72.0
                    data_position = ax.transData.inverted().transform(candidate)
                    text.set_position(data_position)
                    box = _rendered_label_box(text, renderer)
                    padded = box.padded(gap / 2)
                    if not usable.contains(box.x0, box.y0) or not usable.contains(box.x1, box.y1):
                        continue
                    if any(padded.overlaps(other.padded(gap / 2)) for other in placed):
                        continue
                    if any(padded.overlaps(marker.padded(gap / 2)) for marker in marker_boxes):
                        continue
                    if any(path.intersects_bbox(padded.padded(radius), filled=False) for path, radius in edge_paths):
                        if edge_fallback is None:
                            edge_fallback = (np.asarray(data_position, dtype=float), box)
                        continue
                    placed.append(box)
                    positions[node] = np.asarray(data_position, dtype=float)
                    fig.canvas.draw()
                    renderer = fig.canvas.get_renderer()
                    accepted = True
                    break
                if accepted:
                    break
            if not accepted and edge_fallback is not None:
                data_position, box = edge_fallback
                text.set_position(data_position)
                placed.append(box)
                positions[node] = data_position
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                accepted = True
            if not accepted:
                fallback = np.clip(anchor + (0, 18 * fig.dpi / 72), [usable.x0, usable.y0], [usable.x1, usable.y1])
                positions[node] = ax.transData.inverted().transform(fallback)
                text.set_position(positions[node])
                placed.append(_rendered_label_box(text, renderer))
        fig.canvas.draw()
        marker_boxes = _rendered_node_boxes(fig, node_artists)
        score = sum(_expanded_label_collisions(fig, ax, texts, marker_boxes))
        if score < best_score:
            best, best_score = positions, score
        if not score:
            return positions
    for node, text in zip(nodes, texts):
        text.set_position(best[node])
    fig.canvas.draw()
    return best


def _rendered_crossings(edge_artists: list, *, include_pairs=False):
    """Count proper straight-edge crossings and substantial collinear overlaps."""
    paths = _rendered_edge_segments(edge_artists)
    segments = [np.asarray([a, b]) for path in paths for a, b in zip(path[:-1], path[1:])]
    owners = [index for index, path in enumerate(paths) for _ in range(len(path) - 1)]
    crossing_pairs = set()
    crossings = overlaps = 0
    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])
    for index, segment in enumerate(segments):
        a, b = segment[0], segment[-1]
        u = b - a
        for other_index, other in enumerate(segments[index + 1:], start=index + 1):
            if owners[index] == owners[other_index]:
                continue
            c, d = other[0], other[-1]
            v = d - c
            denominator = cross(u, v)
            if abs(denominator) > 1e-9:
                t, s = cross(c - a, v) / denominator, cross(c - a, u) / denominator
                intersects = 1e-8 < t < 1 - 1e-8 and 1e-8 < s < 1 - 1e-8
                crossings += int(intersects)
                if intersects:
                    crossing_pairs.add((owners[index], owners[other_index]))
            elif abs(cross(c - a, u)) < 1e-7 and np.linalg.norm(u) > 0:
                axis = u / np.linalg.norm(u)
                lo, hi = sorted([float(np.dot(c - a, axis)), float(np.dot(d - a, axis))])
                overlaps += int(min(np.linalg.norm(u), hi) - max(0, lo) > 2.0)
    return (crossings, overlaps, len(crossing_pairs)) if include_pairs else (crossings, overlaps)


def _obstacle_grid_route(start, end, obstacles, bounds, step, phase):
    """Bounded A* in display space, followed by obstacle-checked shortcuts."""
    import heapq
    from matplotlib.path import Path as MplPath
    if not np.isfinite(step) or step <= 0:
        raise ValueError("PPI routing grid spacing must be positive and finite.")
    if not (bounds.contains(*start) and bounds.contains(*end)):
        return None
    origin = np.array([bounds.x0 + step * (0.1 + phase), bounds.y0 + step * (0.8 - phase)])
    shape = np.floor((np.array([bounds.x1, bounds.y1]) - origin) / step).astype(int) + 1
    if (shape <= 0).any():
        return None
    blocked = np.zeros(tuple(shape), dtype=bool)
    for box in obstacles:
        padded = box.padded(step * 0.75)
        lo = np.maximum(0, np.floor((np.array([padded.x0, padded.y0]) - origin) / step).astype(int))
        hi = np.minimum(shape - 1, np.ceil((np.array([padded.x1, padded.y1]) - origin) / step).astype(int))
        if np.all(lo <= hi):
            blocked[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1] = True
    def visible(a, b):
        path = MplPath(np.asarray([a, b]))
        return not any(path.intersects_bbox(box, filled=False) for box in obstacles)
    def endpoint(point):
        center = np.rint((point - origin) / step).astype(int)
        candidates = sorted((float(np.linalg.norm(origin + step * np.array([x, y]) - point)), x, y)
                            for x in range(max(0, center[0] - 5), min(shape[0], center[0] + 6))
                            for y in range(max(0, center[1] - 5), min(shape[1], center[1] + 6)) if not blocked[x, y])
        return next(((x, y) for _, x, y in candidates if visible(point, origin + step * np.array([x, y]))), None)
    first, last = endpoint(start), endpoint(end)
    if first is None or last is None:
        return None
    queue = [(0.0, first)]
    costs, parents = {first: 0.0}, {}
    closed = set()
    directions = ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1))
    while queue and len(closed) < 80000:
        _, current = heapq.heappop(queue)
        if current in closed:
            continue
        if current == last:
            route = [last]
            while route[-1] != first:
                route.append(parents[route[-1]])
            points = [start, *(origin + step * np.array(point) for point in reversed(route)), end]
            simplified = [points[0]]
            index = 0
            while index < len(points) - 1:
                following = next((j for j in range(len(points) - 1, index, -1) if visible(points[index], points[j])), None)
                if following is None:
                    return None
                simplified.append(points[following])
                index = following
            return np.asarray(simplified)
        closed.add(current)
        for dx, dy in directions:
            neighbor = (current[0] + dx, current[1] + dy)
            x, y = neighbor
            if x < 0 or y < 0 or x >= shape[0] or y >= shape[1] or blocked[x, y] or neighbor in closed:
                continue
            if dx and dy and (blocked[current[0], y] or blocked[x, current[1]]):
                if not visible(origin + step * np.array(current), origin + step * np.array(neighbor)):
                    continue
            previous = parents.get(current, current)
            bend = 0.12 if (current[0] - previous[0], current[1] - previous[1]) != (dx, dy) else 0.0
            cost = costs[current] + np.hypot(dx, dy) + bend
            if cost < costs.get(neighbor, float("inf")):
                parents[neighbor], costs[neighbor] = current, cost
                heapq.heappush(queue, (cost + np.hypot(x - last[0], y - last[1]), neighbor))
    return None


def _remove_route_loops(points):
    """Erase geometric shortcut loops using only already validated path segments."""
    points = np.asarray(points)
    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])
    for _ in range(len(points)):
        found = False
        for left in range(len(points) - 1):
            for right in range(left + 2, len(points) - 1):
                a, b, c, d = points[left], points[left + 1], points[right], points[right + 1]
                denominator = cross(b - a, d - c)
                if abs(denominator) < 1e-10:
                    continue
                t, s = cross(c - a, d - c) / denominator, cross(c - a, b - a) / denominator
                if 1e-8 < t < 1 - 1e-8 and 1e-8 < s < 1 - 1e-8:
                    points = np.vstack([points[:left + 1], a + t * (b - a), points[right + 1:]])
                    found = True
                    break
            if found:
                break
        if not found:
            break
    return points


def _route_rendered_edges(fig, ax, texts, marker_boxes, marker_nodes, edge_artists, endpoints, *, decorations=()):
    """Bounded solid quadratic routes around labels and nonincident markers."""
    from matplotlib.path import Path as MplPath
    if (len(marker_boxes) != len(marker_nodes) or len(set(marker_nodes)) != len(marker_nodes)
            or sum(len(artist.get_segments()) for artist in edge_artists) != len(endpoints)
            or any(left == right or left not in marker_nodes or right not in marker_nodes for left, right in endpoints)):
        raise ValueError("PPI routing requires identity-aligned marker and edge geometry.")
    renderer = fig.canvas.get_renderer()
    gap = 2 * fig.dpi / 72
    labels = [_rendered_label_box(text, renderer).padded(gap) for text in texts]
    labels.extend(box for box in decorations if box.overlaps(ax.bbox))
    markers = dict(zip(marker_nodes, marker_boxes))
    index = 0
    for artist in edge_artists:
        routes = []
        for points, radius in _rendered_edge_strokes(artist, fig.dpi):
            start, end = points[0], points[-1]
            left, right = endpoints[index]
            if not markers[left].contains(*start) or not markers[right].contains(*end):
                raise ValueError("PPI rendered edge endpoints disagree with their marker identities.")
            bounds = ax.bbox.padded(-radius)
            obstacles = [box.padded(radius) for box in labels] + [
                box.padded(gap + radius) for node, box in zip(marker_nodes, marker_boxes) if node not in endpoints[index]
            ]
            def conflicts(route):
                path = MplPath(route)
                return sum(path.intersects_bbox(box, filled=False) for box in obstacles)
            best, count = points, conflicts(points)
            delta = end - start
            length = np.linalg.norm(delta)
            def readable(route):
                return np.linalg.norm(np.diff(route, axis=0), axis=1).sum() <= 1.5 * length + 12 * fig.dpi / 72

            if count and length > 0:
                normal = np.array([-delta[1], delta[0]]) / length
                t = np.linspace(0, 1, 17)[:, None]
                for offset in (24, -24, 48, -48, 80, -80, 120, -120, 170, -170):
                    control = (start + end) / 2 + normal * offset * fig.dpi / 72
                    route = (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end
                    if not all(bounds.contains(*point) for point in route):
                        continue
                    score = conflicts(route)
                    if score < count and readable(route):
                        best, count = route, score
                        if count == 0:
                            break
            if count:
                for step_points in (5.0, 2.5, 1.25):
                    route = _obstacle_grid_route(start, end, obstacles, bounds, step_points * fig.dpi / 72, (index * 0.381966) % 0.65)
                    if route is not None and readable(route) and conflicts(route) < count:
                        best, count = route, conflicts(route)
                        if count == 0:
                            break
            best = _remove_route_loops(best)
            routes.append(artist.get_transform().inverted().transform(best))
            index += 1
        artist.set_segments(routes)
    fig.canvas.draw()


def _network_layout(graph: nx.Graph, community: dict[str, int] | None = None) -> dict[str, np.ndarray]:
    if graph.number_of_nodes() == 0:
        return {}
    community = community or {}

    def finalize(pos):
        arranged = _open_connected_component_layout(graph, pos)
        arranged = _expand_dense_core_regions(graph, arranged)
        arranged = _arrange_disconnected_components(graph, arranged)
        arranged = _repel_node_positions(arranged)
        coordinates = np.asarray([arranged[node] for node in graph.nodes], dtype=float)
        if coordinates.shape != (graph.number_of_nodes(), 2) or not np.isfinite(coordinates).all():
            raise ValueError("PPI layout returned invalid node coordinates.")
        rounded = np.round(coordinates, decimals=12)
        if len(np.unique(rounded, axis=0)) != graph.number_of_nodes():
            raise ValueError("PPI layout returned duplicate node coordinates.")
        return arranged

    # Stable node ordering and a fixed seed keep the layout independent of Graphviz availability.
    ordered = nx.Graph()
    ordered.add_nodes_from(sorted(graph.nodes, key=str))
    ordered.add_edges_from(sorted(graph.edges(data=True), key=lambda edge: sorted(map(str, edge[:2]))))
    try:
        initial = _expanded_spring_reference(ordered, graph)
        positions = nx.spring_layout(ordered, seed=DEFAULT_RANDOM_STATE, pos=initial,
                                     k=1.8 / np.sqrt(len(ordered)), iterations=240, weight=None)
        if initial:
            shared_nodes = [node for node in ordered if not graph.nodes[node].get("IsExpandedInteractor")]
            reference = np.asarray([initial[node] for node in shared_nodes])
            current = np.asarray([positions[node] for node in shared_nodes])
            left, _, right = np.linalg.svd((current - current.mean(axis=0)).T @ (reference - reference.mean(axis=0)))
            rotation = left @ np.diag([1., np.sign(np.linalg.det(left @ right))]) @ right
            positions = {node: point @ rotation for node, point in positions.items()}
        return finalize(positions)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    for layout in (
        getattr(getattr(nx, "nx_agraph", None), "graphviz_layout", None),
        getattr(getattr(nx, "nx_pydot", None), "graphviz_layout", None),
    ):
        if layout is None:
            continue
        try:
            return finalize(layout(graph, prog="sfdp", args=f"-Gstart={DEFAULT_RANDOM_STATE} -Goverlap=prism -Gsep=+18"))
        except Exception:
            pass
    try:
        from fa2 import ForceAtlas2

        forceatlas2 = ForceAtlas2(
            outboundAttractionDistribution=False,
            linLogMode=False,
            adjustSizes=True,
            edgeWeightInfluence=1.0,
            jitterTolerance=1.0,
            barnesHutOptimize=True,
            barnesHutTheta=1.2,
            scalingRatio=2.0,
            strongGravityMode=False,
            gravity=1.0,
            verbose=False,
        )
        return finalize(forceatlas2.forceatlas2_networkx_layout(graph, pos=nx.spring_layout(graph, seed=DEFAULT_RANDOM_STATE), iterations=1000))
    except Exception:
        pass
    try:
        layout = getattr(nx, "forceatlas2_layout")
        return finalize(layout(graph, seed=DEFAULT_RANDOM_STATE, max_iter=1000))
    except Exception:
        pass
    try:
        return finalize(nx.kamada_kawai_layout(graph))
    except Exception:
        return finalize(nx.spring_layout(graph, seed=DEFAULT_RANDOM_STATE, k=1.1, iterations=500))


def _expanded_spring_reference(ordered, graph):
    if not graph.graph.get("ExpandedNetwork"):
        return None
    shared = ordered.subgraph(node for node in ordered if not graph.nodes[node].get("IsExpandedInteractor"))
    shared = shared.subgraph(node for node in shared if shared.degree(node))
    if len(shared) < 3 or len(shared) == len(ordered):
        return None
    reference = nx.spring_layout(shared, seed=DEFAULT_RANDOM_STATE, k=1.8 / np.sqrt(len(shared)),
                                 iterations=240, weight=None)
    initial = dict(reference)
    missing = [node for node in ordered if node not in reference]
    for index, node in enumerate(missing):
        neighbors = [reference[other] for other in ordered[node] if other in reference]
        center = np.mean(neighbors, axis=0) if neighbors else np.zeros(2)
        angle = index * np.pi * (3.0 - np.sqrt(5.0))
        initial[node] = center + .30 * np.array([np.cos(angle), np.sin(angle)])
    return initial


def _label_nodes(graph: nx.Graph) -> list[str]:
    return sorted(graph.nodes, key=str)


def _display_node_label(graph: nx.Graph, node: str) -> str:
    return graph.nodes[node].get("DisplayLabel") or _display_annotation_label(graph.nodes[node].get("GeneSymbol", ""), node)


def _repelled_label_positions(
    pos: dict,
    nodes: list[str],
    labels: dict[str, str] | None = None,
    degrees: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    coordinates = np.asarray([pos[node] for node in nodes], dtype=float)
    degrees = degrees or {}
    connected_coordinates = np.asarray(
        [pos[node] for node in nodes if degrees.get(node, 1) > 0],
        dtype=float,
    )
    center = (
        connected_coordinates.mean(axis=0)
        if connected_coordinates.size
        else coordinates.mean(axis=0)
    )
    span = max(float(np.max(np.ptp(coordinates, axis=0))), 1.0)
    bounds = _label_distance_bounds(pos, nodes, degrees)
    nearest = _nearest_node_distances(pos, nodes)
    label_positions: dict[str, np.ndarray] = {}
    anchors: dict[str, np.ndarray] = {}
    for index, node in enumerate(nodes):
        node_position = np.asarray(pos[node], dtype=float)
        if degrees.get(node, 1) == 0:
            direction = np.array([-1.0 if node_position[0] <= center[0] else 1.0, 0.0])
        else:
            direction = node_position - center
            length = float(np.linalg.norm(direction))
            if length < 1e-9:
                angle = 2.0 * np.pi * index / max(1, len(nodes))
                direction = np.array([np.cos(angle), np.sin(angle)])
            else:
                direction /= length
        minimum, maximum = bounds[node]
        offset = min(maximum, max(minimum, 0.46 * nearest[node]))
        anchors[node] = node_position + direction * offset
        label_positions[node] = anchors[node].copy()

    labels = labels or {node: str(node) for node in nodes}
    widths = {node: (0.030 + 0.013 * len(labels[node])) * span for node in nodes}
    height = 0.046 * span
    lower = coordinates.min(axis=0) - 0.12 * span
    upper = coordinates.max(axis=0) + 0.12 * span
    for _ in range(700):
        movement = 0.0
        for left_index, left in enumerate(nodes):
            for right in nodes[left_index + 1 :]:
                delta = label_positions[right] - label_positions[left]
                overlap_x = (widths[left] + widths[right]) / 2.0 - abs(delta[0])
                overlap_y = height - abs(delta[1])
                if overlap_x <= 0 or overlap_y <= 0:
                    continue
                if overlap_x < overlap_y:
                    sign = 1.0 if delta[0] >= 0 else -1.0
                    shift = np.array([sign * (overlap_x / 2.0 + 0.003 * span), 0.0])
                else:
                    sign = 1.0 if delta[1] >= 0 else -1.0
                    shift = np.array([0.0, sign * (overlap_y / 2.0 + 0.003 * span)])
                label_positions[left] -= shift
                label_positions[right] += shift
                movement += float(np.linalg.norm(shift))
        for node in nodes:
            for coordinate in coordinates:
                delta = label_positions[node] - coordinate
                distance = float(np.linalg.norm(delta))
                minimum = max(0.036 * span, min(0.055 * span, 0.38 * nearest[node]))
                if distance < minimum:
                    if distance < 1e-9:
                        delta = np.array([0.0, 1.0])
                        distance = 1.0
                    shift = delta / distance * (minimum - distance)
                    label_positions[node] += shift
                    movement += float(np.linalg.norm(shift))
            label_positions[node] += 0.24 * (anchors[node] - label_positions[node])
            label_positions[node] = np.clip(label_positions[node], lower, upper)
        label_positions = _constrain_label_positions(
            pos,
            nodes,
            label_positions,
            degrees,
        )
        if movement < 1e-5 * span:
            break
    return label_positions


def _constrain_label_positions(
    pos: dict,
    nodes: list[str],
    label_positions: dict[str, np.ndarray],
    degrees: dict[str, int] | None = None,
) -> dict[str, np.ndarray]:
    """Keep publication labels local to their nodes after collision adjustment."""
    degrees = degrees or {}
    node_coordinates = np.asarray([pos[node] for node in nodes], dtype=float)
    center = node_coordinates.mean(axis=0)
    bounds = _label_distance_bounds(pos, nodes, degrees)
    constrained: dict[str, np.ndarray] = {}
    for index, node in enumerate(nodes):
        node_position = np.asarray(pos[node], dtype=float)
        label_position = np.asarray(label_positions[node], dtype=float)
        delta = label_position - node_position
        distance = float(np.linalg.norm(delta))
        minimum, maximum = bounds[node]
        if distance <= 1e-12:
            if degrees.get(node, 1) == 0:
                direction = np.array([-1.0 if node_position[0] <= center[0] else 1.0, 0.0])
            else:
                direction = node_position - center
                length = float(np.linalg.norm(direction))
                if length <= 1e-12:
                    angle = 2.0 * np.pi * index / max(1, len(nodes))
                    direction = np.array([np.cos(angle), np.sin(angle)])
                else:
                    direction /= length
        else:
            direction = delta / distance
        bounded_distance = float(np.clip(distance, minimum, maximum))
        constrained[node] = node_position + direction * bounded_distance
    return constrained


def _publication_colormap(name: str):
    try:
        return matplotlib.colormaps.get_cmap(name)
    except AttributeError:
        legacy_get_cmap = getattr(cm, "get_cmap")
        return legacy_get_cmap(name)


def _community_colors(graph: nx.Graph) -> dict[int, tuple[float, float, float, float]]:
    communities = sorted({int(graph.nodes[n].get("Community", 0) or 0) for n in graph.nodes})
    n_colors = max(1, len(communities))
    positions = np.array([0.5]) if n_colors == 1 else np.linspace(0.0, 1.0, n_colors, endpoint=False)
    cmap = _publication_colormap("tab20")
    return {community: cmap(float(position)) for community, position in zip(communities, positions)}


def _edge_render_style(attrs: dict) -> dict[str, str | float]:
    """Return the single rendering and legend style for one PPI edge."""
    edge_type = str(attrs.get("EdgeType", "STRING")).lower()
    if edge_type == "coexpression":
        confidence = float(attrs.get("Confidence", 0.0))
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Invalid coexpression edge confidence.")
        color, linestyle, label = "#B45309", "-", "Co-expression interaction"
    else:
        confidence = _normalized_string_confidence(attrs.get("Confidence", 0.0))
        color, linestyle, label = "#6B7280", "-", "STRING interaction"
    return {
        "color": color,
        "linestyle": linestyle,
        "label": label,
        "width": 0.28 + 1.55 * confidence,
        "alpha": 0.19 + 0.43 * confidence,
    }


def _rendered_edges(graph: nx.Graph) -> list[tuple[str, str, dict]]:
    """Return the exact candidate edges passed to the network edge renderer."""
    return [(source, target, attrs) for source, target, attrs in graph.edges(data=True)]


def _visualization_graph(
    graph: nx.Graph,
    rendered_edges: list[tuple[str, str, dict]] | None = None,
) -> nx.Graph:
    """Return a rendering-only copy with exactly the endpoints of rendered edges."""
    edges = _rendered_edges(graph) if rendered_edges is None else rendered_edges
    return graph.edge_subgraph([(source, target) for source, target, _ in edges]).copy()


class PPIFigureUnavailable(RuntimeError):
    """Rendering failed without invalidating the independently verified network."""


def _save_network_figure(fig, out, geometry, graph):
    try:
        fig.savefig(out, bbox_inches="tight", pad_inches=0.08)
        _persist_geometry(out, geometry, graph, fig)
    except OSError as exc:
        raise PPIFigureUnavailable(f"Could not render PPI figure {Path(out).name}: {exc}") from exc
    finally:
        plt.close(fig)


def draw_network(graph: nx.Graph, title: str, out: str, *, recorded_communities=None) -> bool:
    scientific_graph = graph
    full_node_count = graph.number_of_nodes()
    rendered_edges = _rendered_edges(graph)
    display_graph = _visualization_graph(graph, rendered_edges)
    node_count = display_graph.number_of_nodes()
    figure_width = min(21.0, max(13.5, 12.5 + 0.075 * node_count))
    figure_height = min(15.5, max(10.0, 9.5 + 0.060 * node_count))
    fig = plt.figure(figsize=(figure_width, figure_height))
    ax = fig.add_axes([0.035, 0.155, 0.93, 0.735])
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    label_font = resolve_publication_font()
    if node_count == 0:
        ax.axis("off")
        fig.suptitle(title, y=0.982, fontsize=17, fontweight="bold")
        empty_message = {
            "offline": "STRING retrieval was not performed (offline mode).",
            "no_eligible_seeds": "No measured proteins met the verified seed criteria.",
            "seed_mapping_unavailable": "No seed identity was resolved for expansion; interaction absence cannot be inferred.",
            "partial_mapping": "Not all selected proteins had a verified STRING identity; interaction absence cannot be inferred.",
            "incomplete_standard_retained": "Expansion retrieval was incomplete; verified Standard PPI was retained.",
        }.get(graph.graph.get("RetrievalStatus"), "No qualifying STRING interactions among selected proteins.")
        ax.text(
            0.5,
            0.55,
            empty_message,
            ha="center",
            va="center",
            fontsize=13,
            color="#374151",
            transform=ax.transAxes,
        )
        fig.text(
            0.5,
            0.12,
            "Biomarkers without qualifying interactions remain part of the biomarker recommendation set.",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#4B5563",
        )
        _save_network_figure(fig, out, {"rendered_nodes": 0, "rendered_edges": 0, "validation_status": "not_applicable_empty",
                                     **dict.fromkeys(PPI_GEOMETRY_COUNTS)}, graph)
        return True
    graph = display_graph
    node_list = list(graph.nodes)
    edge_count = len(rendered_edges)
    if recorded_communities is None:
        community = _community_map(graph)
    else:
        community = {node: recorded_communities[node] for node in graph.nodes} if recorded_communities else {}
    pos = _network_layout(graph, community)
    expanded_network = bool(graph.graph.get("ExpandedNetwork", False))
    initial = np.asarray(list(pos.values()), dtype=float)
    low, high = initial.min(axis=0), initial.max(axis=0)
    padding = np.maximum((high - low) * 0.095, 0.15)
    ax.set_xlim(low[0] - padding[0], high[0] + padding[0])
    ax.set_ylim(low[1] - padding[1], high[1] + padding[1])
    fig.canvas.draw()
    pos = _space_expanded_nodes(ax, graph, pos)
    layout_limits = (ax.get_xlim(), ax.get_ylim())
    largest_component = max(
        (set(component) for component in nx.connected_components(graph)),
        key=len,
        default=set(),
    )
    hubs = _community_hubs(graph, community)
    for node in node_list:
        graph.nodes[node]["Community"] = community.get(str(node))
        graph.nodes[node]["IsCommunityHub"] = str(node) in hubs if community else None
    expanded_mask = np.array([bool(graph.nodes[n].get("IsExpandedInteractor", False)) for n in node_list])
    importance_vals = np.nan_to_num(np.array([graph.nodes[n].get("ImportanceValue", 0.0) for n in node_list], dtype=float), nan=0.0)
    # Recommendation confidence is not a STRING interaction score. Preserve
    # its recorded units for the colorbar; normalize only for display opacity.
    confidence_vals = np.asarray([graph.nodes[n].get("ConfidenceScore", np.nan) for n in node_list], dtype=float)
    if np.isinf(confidence_vals).any():
        raise ValueError("Invalid infinite recommendation confidence in PPI nodes.")
    confidence_vals = np.nan_to_num(confidence_vals, nan=0.0)
    if expanded_network:
        color_values = importance_vals
        color_label = "Model attribution / importance"
    else:
        color_values = importance_vals if np.nanmax(np.abs(importance_vals)) > 0 else confidence_vals
        color_label = "Model attribution / importance" if np.nanmax(np.abs(importance_vals)) > 0 else "Confidence score"
    size_basis = importance_vals
    stability = np.nan_to_num(np.array([graph.nodes[n].get("StabilityScore", 0.0) for n in node_list], dtype=float), nan=0.0)
    density_scale = min(1.0, (45.0 / max(45, len(node_list))) ** 0.45)
    sizes = density_scale * (145 + 445 * robust_minmax(pd.Series(size_basis)).to_numpy())
    borders = 0.9 + 3.6 * robust_minmax(pd.Series(stability)).to_numpy()
    alphas = 0.60 + 0.36 * robust_minmax(pd.Series(confidence_vals)).to_numpy()
    if expanded_network:
        sizes[expanded_mask] = density_scale * 185.0
        borders[expanded_mask] = 1.0
        alphas[expanded_mask] = 0.78
    vmin = float(np.nanmin(color_values))
    vmax = float(np.nanmax(color_values))
    if vmax <= vmin:
        vmax = vmin + 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = _publication_colormap("viridis")

    rendered_edge_styles: dict[str, dict[str, str | float]] = {}
    edge_artists = []
    edge_endpoints = []
    for source, target, attrs in rendered_edges:
        edge_style = _edge_render_style(attrs)
        rendered_edge_styles.setdefault(str(edge_style["label"]), edge_style)
        edge_artists.append(nx.draw_networkx_edges(
            graph,
            pos,
            edgelist=[(source, target)],
            ax=ax,
            width=float(edge_style["width"]),
            edge_color=str(edge_style["color"]),
            alpha=float(edge_style["alpha"]),
            style=str(edge_style["linestyle"]),
            arrows=False,
        ))
        edge_endpoints.append((source, target))

    shape_groups = {
        "Seed biomarker": ("o", [n for n in node_list if graph.nodes[n].get("IsSeedBiomarker")]),
        "Expanded interactor": ("D", [n for n in node_list if graph.nodes[n].get("IsExpandedInteractor")]),
        "Network protein": (
            "^",
            [n for n in node_list if not graph.nodes[n].get("IsSeedBiomarker") and not graph.nodes[n].get("IsExpandedInteractor")],
        ),
    }
    node_index = {node: idx for idx, node in enumerate(node_list)}
    node_artist = None
    node_artists = []
    marker_nodes = []
    rendered_node_groups: list[tuple[str, str, tuple[float, ...]]] = []
    for group_name, (shape, nodes_for_shape) in shape_groups.items():
        if not nodes_for_shape:
            continue
        idx = [node_index[n] for n in nodes_for_shape]
        if expanded_network and group_name == "Expanded interactor":
            rgba = np.tile(np.array([0.56, 0.59, 0.63, 0.78]), (len(idx), 1))
        else:
            rgba = cmap(norm(color_values[idx]))
            rgba[:, 3] = alphas[idx]
        artist = nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodes_for_shape,
            ax=ax,
            node_shape=shape,
            node_color=rgba,
            node_size=sizes[idx],
            linewidths=borders[idx],
            edgecolors="#111827",
        )
        rendered_node_groups.append((group_name, shape, tuple(rgba[0])))
        node_artists.append(artist)
        marker_nodes.extend(nodes_for_shape)
        node_artist = artist if node_artist is None else node_artist

    label_nodes = _label_nodes(graph)
    display_labels = {node: _display_node_label(graph, node) for node in label_nodes}
    node_degrees = {node: int(graph.degree(node)) for node in label_nodes}
    coordinate_array = np.asarray([pos[node] for node in label_nodes], dtype=float)
    label_positions = {node: np.asarray(pos[node], dtype=float) for node in label_nodes}
    label_size = 10.0 if len(label_nodes) <= 24 else 8.5 if len(label_nodes) <= 60 else 7.5
    texts = []
    for node in label_nodes:
        label_x, label_y = label_positions[node]
        texts.append(ax.text(
            label_x,
            label_y,
            display_labels[node],
            fontsize=label_size,
            family=label_font,
            ha="center",
            va="center",
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.16",
                "fc": "#FFFFFF",
                "ec": "#9CA3AF",
                "lw": 0.45,
                "alpha": 0.98,
            },
        ))
    ax.set_xlim(*layout_limits[0])
    ax.set_ylim(*layout_limits[1])
    label_positions = _place_expanded_labels(fig, ax, texts, label_nodes, pos, node_artists, edge_artists)
    label_span = max(float(np.max(np.ptp(coordinate_array, axis=0))), 1.0)
    for node in label_nodes:
        node_xy = np.asarray(pos[node], dtype=float)
        label_xy = label_positions[node]
        if not _leader_line_required(node_xy, label_xy, label_span):
            continue
        ax.plot(
            [node_xy[0], label_xy[0]],
            [node_xy[1], label_xy[1]],
            color="#9CA3AF",
            linewidth=0.42,
            alpha=0.82,
            solid_capstyle="round",
            zorder=1.8,
        )
    if node_artist is not None:
        mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
        mappable.set_array(color_values)
        colorbar_axis = fig.add_axes([0.77, 0.925, 0.18, 0.014])
        cbar = fig.colorbar(mappable, cax=colorbar_axis, orientation="horizontal")
        cbar.ax.tick_params(labelsize=7, length=2, pad=1)
        cbar.set_label(color_label, fontsize=8, labelpad=2)

    node_legend_labels = {
        "Seed biomarker": "Selected Protein (circle; importance-colored)",
        "Expanded interactor": "Coexpressed Interactor (diamond; neutral gray)",
        "Network protein": "Network protein (triangle; importance-colored)",
    }
    legend_items = [
        Line2D(
            [0],
            [0],
            marker=shape,
            color="none",
            label=node_legend_labels[group_name],
            markerfacecolor=facecolor,
            markeredgecolor="#111827",
            markersize=8,
        )
        for group_name, shape, facecolor in rendered_node_groups
    ]
    legend_items.extend(
        Line2D(
            [0],
            [0],
            color=str(edge_style["color"]),
            lw=float(edge_style["width"]),
            alpha=float(edge_style["alpha"]),
            linestyle=str(edge_style["linestyle"]),
            label=str(edge_style["label"]),
        )
        for edge_style in rendered_edge_styles.values()
    )
    fig.legend(
        handles=legend_items,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.064),
        frameon=False,
        fontsize=8.2,
        ncol=max(1, min(4, len(legend_items))),
        handlelength=2.8,
        columnspacing=1.5,
    )
    ax.axis("off")
    fig.suptitle(title, y=0.982, fontsize=17, fontweight="bold")
    fig.text(
        0.04,
        0.942,
        (
            f"{node_count} proteins with qualifying interactions  |  {edge_count} observed interactions  |  "
            f"largest connected component: {len(largest_component)}"
        ),
        ha="left",
        va="center",
        fontsize=8.5,
        color="#4B5563",
    )
    node_encoding_note = (
        "Recommended biomarker fill encodes model attribution or importance; expanded interactors use neutral gray. "
        "Border width encodes stability; thin leader lines associate displaced labels with nodes."
        if expanded_network
        else
        "Node fill encodes model attribution or importance; border width encodes stability. "
        "Thin leader lines associate displaced labels with nodes."
    )
    fig.text(
        0.5,
        0.036,
        node_encoding_note,
        ha="center",
        va="center",
        fontsize=7.8,
        color="#4B5563",
    )
    fig.text(
        0.5,
        0.014,
        "Biomarkers without qualifying interactions are omitted from this network visualization but remain recommended. "
        "Nodes without Gene Symbols retain their original protein accession.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#6B7280",
    )
    fig.canvas.draw()
    marker_boxes = _rendered_node_boxes(fig, node_artists)
    collisions = _expanded_label_collisions(fig, ax, texts, marker_boxes)
    node_node = sum(left.overlaps(right) for index, left in enumerate(marker_boxes) for right in marker_boxes[index + 1:])
    clipped_markers = sum(not ax.bbox.contains(box.x0, box.y0) or not ax.bbox.contains(box.x1, box.y1)
                          for box in marker_boxes)
    renderer = fig.canvas.get_renderer()
    decoration_boxes = [text.get_window_extent(renderer) for text in fig.texts if text.get_visible() and text.get_text()]
    decoration_boxes += [legend.get_window_extent(renderer) for legend in [*fig.legends, ax.get_legend()] if legend is not None]
    decoration_boxes += [box for other in fig.axes if other is not ax and (box := other.get_tightbbox(renderer)) is not None]
    _route_rendered_edges(fig, ax, texts, marker_boxes, marker_nodes, edge_artists, edge_endpoints,
                          decorations=decoration_boxes)
    label_edge, node_edge = _rendered_edge_conflicts(fig, texts, marker_boxes, marker_nodes, edge_artists, edge_endpoints)
    crossings, overlapping_segments, crossing_pairs = _rendered_crossings(edge_artists, include_pairs=True)
    decoration_conflicts = sum(a.overlaps(b) for i, a in enumerate(decoration_boxes) for b in decoration_boxes[i + 1:])
    decoration_conflicts += sum(a.overlaps(b) for a in decoration_boxes for b in [*marker_boxes, *[_rendered_label_box(text, renderer) for text in texts]])
    decoration_conflicts += _rendered_decoration_edge_conflicts(edge_artists, decoration_boxes, fig.dpi)
    fig._ppi_geometry = dict(node_node=node_node, label_label=collisions[0], label_node=collisions[1],
                             clipping=collisions[2] + clipped_markers, label_edge=label_edge, node_edge=node_edge,
                             edge_crossings=crossings, unique_crossing_edge_pairs=crossing_pairs, overlapping_segments=overlapping_segments,
                             decoration_conflicts=decoration_conflicts)
    logging.info("Final PPI renderer geometry: %s", fig._ppi_geometry)
    logging.info("PPI rendered edge conflicts: label-edge=%d, nonincident node-edge=%d", label_edge, node_edge)
    _save_network_figure(fig, out, fig._ppi_geometry, scientific_graph)
    return True


PPI_GEOMETRY_VISIBLE_COUNTS = ("label_edge", "node_edge", "overlapping_segments", "decoration_conflicts")
PPI_GEOMETRY_CONFLICT_COUNTS = (*PPI_GEOMETRY_VISIBLE_COUNTS, "node_node", "label_label", "label_node", "clipping")
PPI_GEOMETRY_COUNTS = (*PPI_GEOMETRY_CONFLICT_COUNTS, "edge_crossings", "unique_crossing_edge_pairs")


def validate_ppi_geometry_summary(record, *, source, complete=False, rendered_edges=None):
    """Validate the renderer's status and counts, or the legacy published subset."""
    def invalid():
        raise ValueError(f"Invalid PPI geometry status or counts: {source}")

    if not isinstance(record, dict):
        invalid()
    if "rendering_status" in record and record["rendering_status"] != "rendered":
        invalid()
    status = record.get("validation_status")
    if status not in ("passed", "unresolved_geometry", "not_applicable_empty"):
        invalid()
    empty = status == "not_applicable_empty"
    required = PPI_GEOMETRY_COUNTS if complete else PPI_GEOMETRY_VISIBLE_COUNTS
    for name in PPI_GEOMETRY_COUNTS:
        if name not in record:
            if name in required:
                invalid()
            continue
        value = record[name]
        if (value is not None if empty else type(value) is not int or value < 0):
            invalid()
    for name in ("rendered_nodes", "rendered_edges"):
        if name not in record and not complete:
            continue
        value = record.get(name)
        if type(value) is not int or (value != 0 if empty else value < (2 if name == "rendered_nodes" else 1)):
            invalid()
    if rendered_edges is not None and (empty != (rendered_edges == 0)
                                      or record.get("rendered_edges", rendered_edges) != rendered_edges):
        invalid()
    if not empty:
        collisions = any(record.get(name) for name in PPI_GEOMETRY_CONFLICT_COUNTS)
        if collisions != (status == "unresolved_geometry"):
            invalid()
        if record.get("unique_crossing_edge_pairs", 0) > record.get("edge_crossings", float("inf")):
            invalid()
    return status


def _persist_geometry(out, geometry, graph, fig):
    rendered_edges = _rendered_edges(graph)
    rendered_graph = _visualization_graph(graph, rendered_edges)
    payload = {key: value.item() if isinstance(value, np.generic) else value for key, value in geometry.items()}
    payload.setdefault("rendered_nodes", len(rendered_graph))
    payload.setdefault("rendered_edges", len(rendered_edges))
    payload.setdefault("validation_status", "unresolved_geometry" if any(
        payload.get(key) for key in PPI_GEOMETRY_CONFLICT_COUNTS) else "passed")
    validate_ppi_geometry_summary(payload, source=out, complete=True, rendered_edges=len(rendered_edges))
    payload.update(figure=Path(out).name, rendering_status="rendered", figure_inches=fig.get_size_inches().tolist(),
                   geometry_attempt_count=getattr(fig, "_ppi_geometry_attempts", None),
                   node_identifiers=sorted(map(str, graph.nodes)),
                   edge_identifiers=sorted(sorted(map(str, edge)) for edge in graph.edges),
                   rendered_node_identifiers=sorted(map(str, rendered_graph.nodes)),
                   rendered_edge_identifiers=sorted(sorted((str(a), str(b))) for a, b, _ in rendered_edges),
                   figure_sha256=_ppi_file_hash(Path(out)) if Path(out).is_file() else None)
    Path(out).with_suffix(".geometry.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def hub_plot_rows(nodes: pd.DataFrame) -> pd.DataFrame:
    required = {"HubRank", "Degree"}
    if nodes.empty or not required.issubset(nodes.columns):
        return nodes.iloc[:0]
    view = nodes.copy()
    view["HubRank"] = pd.to_numeric(view["HubRank"], errors="coerce")
    view["Degree"] = pd.to_numeric(view["Degree"], errors="coerce")
    return view.loc[view["Degree"] > 0].dropna(subset=["HubRank", "Degree"]).sort_values("HubRank").head(15)


def plot_hub_proteins(nodes: pd.DataFrame, title: str, out: str) -> bool:
    """Visualize the existing production hub ranking without recomputing centrality."""
    view = hub_plot_rows(nodes)
    if view.empty:
        return False
    labels = (
        view["DisplayLabel"].fillna("").astype(str)
        if "DisplayLabel" in view.columns
        else view["GeneSymbol"].fillna("").astype(str)
        if "GeneSymbol" in view.columns
        else view["Protein"].astype(str)
    )
    if "Protein" in view.columns:
        labels = [
            _display_annotation_label(label, protein)
            for label, protein in zip(labels, view["Protein"].astype(str))
        ]
    display = view.assign(_DisplayLabel=labels).iloc[::-1]
    configure_publication_plots()
    fig, ax = plt.subplots(figsize=(8.3, max(4.8, 0.33 * len(display) + 1.8)))
    y = np.arange(len(display))
    degree = display["Degree"].to_numpy(dtype=float)
    ax.hlines(y, 0.0, degree, color="#9CA3AF", linewidth=1.8, zorder=1)
    ax.scatter(
        degree,
        y,
        s=70,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.7,
        zorder=2,
    )
    ax.set_yticks(y, display["_DisplayLabel"].astype(str))
    ax.set_xlabel("Network degree (number of observed interactions)")
    ax.set_ylabel("Protein")
    ax.set_title(f"{title}\nNetwork Degree")
    max_degree = float(np.nanmax(degree)) if degree.size else 0.0
    offset = max(max_degree * 0.025, 0.12)
    for position, value in zip(y, degree):
        ax.text(value + offset, position, f"{value:.0f}", va="center", fontsize=8)
    ax.set_xlim(0, max_degree + max(offset * 5.0, 1.0))
    style_publication_axis(ax)
    fig.tight_layout()
    try:
        fig.savefig(out)
    finally:
        plt.close(fig)
    return True


def _write_network(prefix: str, tag: str, graph: nx.Graph, title: str, mirror_png: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = node_table(graph)
    edges = edge_table(graph)
    nodes.to_csv(f"{prefix}_{tag}_nodes.csv", index=False)
    edges.to_csv(f"{prefix}_{tag}_edges.csv", index=False)
    hubs_path = f"{prefix}_hub_proteins.csv"
    nodes.loc[nodes["HubRank"].notna()].head(50).to_csv(hubs_path, index=False)
    figure_name = f"{prefix}_{tag}.png" if tag.endswith("network") else f"{prefix}_{tag}_network.png"
    if tag == "ppi_network":
        figure_name = f"{prefix}_ppi_network.png"
    if tag == "ppi_expanded_network":
        figure_name = f"{prefix}_ppi_expanded_network.png"
    try:
        draw_network(graph, title, figure_name, recorded_communities=_recorded_communities(nodes))
    except PPIFigureUnavailable as exc:
        logging.warning("%s; keeping validated PPI tables.", exc)
        for suffix in (".png", ".pdf", ".tiff", ".figure-formats.json", ".geometry.json"):
            Path(figure_name).with_suffix(suffix).unlink(missing_ok=True)
        pd.DataFrame([{"Network": tag, "Status": "rendering_unavailable", "Reason": str(exc)}]).to_csv(
            f"{prefix}_{tag}_figure_status.csv", index=False)
    hub_figure = Path(figure_name).with_name(Path(figure_name).stem + "_hub_proteins.png")
    try:
        plot_hub_proteins(nodes, f"{title}: Hub Proteins", str(hub_figure))
    except OSError as exc:
        logging.warning("Unable to publish %s; keeping validated PPI tables: %s", hub_figure, exc)
        for suffix in (".png", ".pdf", ".tiff", ".figure-formats.json"):
            hub_figure.with_suffix(suffix).unlink(missing_ok=True)
    if mirror_png:
        write_artifact_alias(figure_name, mirror_png)
        geometry_path = Path(figure_name).with_suffix(".geometry.json")
        if geometry_path.is_file():
            geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
            geometry["figure"] = Path(mirror_png).name
            Path(mirror_png).with_suffix(".geometry.json").write_text(
                json.dumps(geometry, indent=2) + "\n", encoding="utf-8",
            )
    return nodes, edges


def _network_statistics(name: str, graph: nx.Graph) -> list[dict[str, str | int | float]]:
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    components = nx.number_connected_components(graph) if nodes else 0
    largest_component = max((len(c) for c in nx.connected_components(graph)), default=0) if nodes else 0
    average_degree = float(np.mean([degree for _, degree in graph.degree()])) if nodes else 0.0
    density = float(nx.density(graph)) if nodes > 1 else 0.0
    clustering = float(nx.average_clustering(graph)) if nodes > 1 else 0.0
    return [
        {"Section": name, "Metric": "Number of Nodes", "Value": nodes},
        {"Section": name, "Metric": "Number of Edges", "Value": edges},
        {"Section": name, "Metric": "Connected Components", "Value": components},
        {"Section": name, "Metric": "Average Degree", "Value": average_degree},
        {"Section": name, "Metric": "Graph Density", "Value": density},
        {"Section": name, "Metric": "Clustering Coefficient", "Value": clustering},
        {"Section": name, "Metric": "Largest Connected Component", "Value": largest_component},
    ]


def _recorded_communities(nodes):
    if "Community" not in nodes or nodes["Community"].isna().all():
        return {}
    values = pd.to_numeric(nodes["Community"], errors="raise")
    if (not nodes["Protein"].is_unique or values.isna().any()
            or not np.isfinite(values).all() or (values % 1 != 0).any()):
        raise ValueError("Incomplete or invalid PPI community assignments.")
    return dict(zip(nodes["Protein"], values.astype(int)))


def _community_summary(name: str, graph: nx.Graph, nodes: pd.DataFrame) -> list[dict[str, str | int | float]]:
    mapping = _recorded_communities(nodes)
    if not mapping:
        return [{"Section": name, "Metric": "Modularity Communities",
                 "Value": "unavailable" if graph.number_of_edges() else "not_applicable_no_edges"}]
    rows = []
    community_series = pd.Series(mapping)
    for community_id, proteins in community_series.groupby(community_series):
        members = sorted(proteins.index.astype(str).tolist())
        rows.append({
            "Section": f"{name} Communities",
            "Metric": f"Community {community_id}",
            "Value": ";".join(members[:25]),
        })
    return rows


def write_community_summary(prefix: str, nodes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for network, table in nodes.items():
        if table.empty or "Community" not in table.columns:
            continue
        for community_id, group in table.groupby("Community", sort=True):
            hubs = group.loc[group["IsCommunityHub"].eq(True)]
            if len(hubs) != int(group["Degree"].gt(0).any()) or hubs["Degree"].le(0).any():
                raise ValueError(f"Inconsistent PPI community hub evidence: {network}/{community_id}")
            rows.append({
                "Network": network,
                "CommunityID": int(community_id),
                "NumberOfNodes": int(len(group)),
                "TopHubProtein": hubs.iloc[0]["Protein"] if not hubs.empty else "",
                "MeanConfidenceScore": float(pd.to_numeric(group["ConfidenceScore"], errors="raise").mean()),
                "MeanImportance": float(pd.to_numeric(group["ImportanceValue"], errors="raise").mean()),
                "MeanStability": float(pd.to_numeric(group["StabilityScore"], errors="raise").mean()),
            })
    out = pd.DataFrame(rows, columns=["Network", "CommunityID", "NumberOfNodes", "TopHubProtein", "MeanConfidenceScore", "MeanImportance", "MeanStability"])
    out.to_csv(f"{prefix}_community_summary.csv", index=False)
    out.to_csv("community_summary.csv", index=False)
    return out


def _supporting_model_count(prefix: str) -> dict[str, int] | None:
    from core.data_contracts import read_protein_evidence

    recommended = Path(f"{prefix}_recommended_biomarkers.csv")
    if recommended.is_file():
        table = read_protein_evidence(recommended)
        if "AnalysisMode" in table:
            if table.empty or not table["AnalysisMode"].eq("multi_model").all():
                return None
            counts = pd.to_numeric(table["ConsensusNumberSupportingModels"], errors="raise").dropna()
            return dict(zip(table.loc[counts.index, "Protein"].astype(str), counts.astype(int)))
    path = f"{prefix}_consensus_biomarkers.csv"
    if not os.path.exists(path):
        return None
    df = read_protein_evidence(path)
    if df.empty or not {"Protein", "SupportingModels"}.issubset(df.columns):
        return None
    return {
        str(row["Protein"]): len({m.strip() for m in str(row["SupportingModels"]).split(";") if m.strip()})
        for _, row in df.loc[df["SupportingModels"].notna()].iterrows()
    }


def _outer_fold_counts(prefix: str) -> dict[str, int] | None:
    from core.data_contracts import read_protein_evidence

    recommended = Path(f"{prefix}_recommended_biomarkers.csv")
    if recommended.is_file():
        table = read_protein_evidence(recommended)
        if "AnalysisMode" in table:
            if "BiomarkerFoldSupportCount" not in table:
                return None
            counts = pd.to_numeric(table["BiomarkerFoldSupportCount"], errors="raise").dropna()
            return dict(zip(table.loc[counts.index, "Protein"].astype(str), counts.astype(int)))
    consensus = f"{prefix}_consensus_biomarkers.csv"
    if os.path.exists(consensus):
        scoped = read_protein_evidence(consensus)
        if "ComparisonGroup" in scoped and scoped["ComparisonGroup"].notna().any():
            if "BiomarkerFoldSupportCount" not in scoped:
                return None
            counts = pd.to_numeric(scoped["BiomarkerFoldSupportCount"], errors="raise").dropna()
            return dict(zip(scoped.loc[counts.index, "Protein"].astype(str), counts.astype(int)))
    path = f"{prefix}_biomarker_frequency.csv"
    if not os.path.exists(path):
        return None
    df = read_protein_evidence(path)
    if "Protein" not in df.columns:
        return None
    count_col = "Frequency" if "Frequency" in df.columns else "AppearsAcrossOuterFolds" if "AppearsAcrossOuterFolds" in df.columns else None
    if count_col is None:
        return None
    counts = pd.to_numeric(df[count_col], errors="raise")
    return dict(zip(df.loc[counts.notna(), "Protein"].astype(str), counts.dropna().astype(int)))


def write_hub_stability(prefix: str, nodes: dict[str, pd.DataFrame]) -> pd.DataFrame:
    supporting_models = _supporting_model_count(prefix)
    outer_folds = _outer_fold_counts(prefix)
    rows = []
    proteins = sorted(set().union(*[set(table["Protein"].astype(str)) for table in nodes.values() if not table.empty]))
    for protein in proteins:
        records = []
        for network, table in nodes.items():
            if table.empty:
                continue
            subset = table[table["Protein"].astype(str) == protein]
            if subset.empty:
                continue
            row = subset.iloc[0]
            records.append({
                "Degree": float(row.get("Degree", 0.0)),
                "Betweenness": float(row.get("Betweenness", 0.0)),
                "Closeness": float(row.get("Closeness", 0.0)),
                "ConsensusScore": float(row.get("ConsensusScore", np.nan)),
                "StabilityScore": float(row.get("StabilityScore", np.nan)),
            })
        if not records:
            continue
        rec = pd.DataFrame(records)
        rows.append({
            "Protein": protein,
            "AppearsAcrossConsensusModels": supporting_models.get(protein, np.nan) if supporting_models else np.nan,
            "AppearsAcrossOuterFolds": outer_folds.get(protein, np.nan) if outer_folds else np.nan,
            "DegreeMean": float(rec["Degree"].mean()),
            "DegreeSD": float(rec["Degree"].std(ddof=0)),
            "BetweennessMean": float(rec["Betweenness"].mean()),
            "BetweennessSD": float(rec["Betweenness"].std(ddof=0)),
            "ClosenessMean": float(rec["Closeness"].mean()),
            "ClosenessSD": float(rec["Closeness"].std(ddof=0)),
            "ConsensusScore": float(rec["ConsensusScore"].max()),
            "StabilityScore": float(rec["StabilityScore"].max()),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        def observed_scale(column):
            return robust_minmax(out[column].dropna()).reindex(out.index)

        out["HubStabilityScore"] = (
            0.30 * robust_minmax(out["DegreeMean"])
            + 0.20 * robust_minmax(out["BetweennessMean"])
            + 0.20 * observed_scale("AppearsAcrossConsensusModels")
            + 0.20 * observed_scale("AppearsAcrossOuterFolds")
            + 0.10 * observed_scale("StabilityScore")
        )
        out = out.sort_values("HubStabilityScore", ascending=False)
    else:
        out = pd.DataFrame(columns=[
            "Protein", "AppearsAcrossConsensusModels", "AppearsAcrossOuterFolds", "DegreeMean", "DegreeSD",
            "BetweennessMean", "BetweennessSD", "ClosenessMean", "ClosenessSD", "ConsensusScore",
            "StabilityScore", "HubStabilityScore"
        ])
    out.to_csv(f"{prefix}_hub_stability.csv", index=False)
    out.to_csv("hub_stability.csv", index=False)
    return out


def _top_table_rows(prefix: str, filename: str, label: str, score_columns: list[str]) -> list[dict[str, str | int | float]]:
    path = f"{prefix}_{filename}"
    if not os.path.exists(path):
        return []
    from core.data_contracts import read_protein_evidence

    df = read_protein_evidence(path)
    if filename == "consensus_biomarkers.csv" and "AnalysisMode" in df:
        df = df.loc[df["AnalysisMode"].eq("multi_model") & df["ConsensusScore"].notna()]
    protein_col = "Protein" if "Protein" in df.columns else "Feature" if "Feature" in df.columns else None
    if protein_col is None:
        return []
    score_col = next((c for c in score_columns if c in df.columns), None)
    if score_col:
        df = df.sort_values(score_col, ascending=False)
    rows = []
    for _, row in df.head(20).iterrows():
        value = row.get(score_col, "") if score_col else ""
        rows.append({"Section": label, "Metric": str(row.get(protein_col, "")), "Value": value})
    return rows


def _ppi_edge_report_means(edges: pd.DataFrame) -> tuple[float, float]:
    if edges.empty:
        return float("nan"), float("nan")
    string_scores = edges.loc[edges["EdgeType"].eq("STRING"), "STRINGScore"].map(_normalized_string_confidence)
    correlations = pd.to_numeric(edges["CorrelationCoefficient"], errors="raise").dropna()
    if not np.isfinite(string_scores.to_numpy(dtype=float)).all() or (correlations.abs() > 1).any():
        raise ValueError("Invalid STRING or co-expression measurements in PPI report edges.")
    # The graph's legacy zero CoexpressionScore is not a measurement on STRING-only edges.
    return float(string_scores.mean()), float(correlations.abs().mean())


def write_ppi_report(
    prefix: str,
    graphs: dict[str, nx.Graph],
    nodes: dict[str, pd.DataFrame],
    edges: dict[str, pd.DataFrame],
    community_summary: pd.DataFrame,
    hub_stability: pd.DataFrame,
    species: int,
    annotation_source: str,
    *,
    annotation_species: int | None = None,
) -> None:
    rows: list[dict[str, str | int | float]] = []
    for name, graph in graphs.items():
        rows.extend(_network_statistics(name, graph))
        rows.extend(_community_summary(name, graph, nodes[name]))
        string_score, coexpression = _ppi_edge_report_means(edges.get(name, pd.DataFrame()))
        rows.extend([
            {"Section": name, "Metric": "Average STRING Confidence", "Value": string_score},
            {"Section": name, "Metric": "Average Co-expression", "Value": coexpression},
        ])
    rows.extend([
        {"Section": "Run Metadata", "Metric": "Species", "Value": species},
        {"Section": "Run Metadata", "Metric": "Annotation Species", "Value": annotation_species if annotation_species is not None else species},
        {"Section": "Run Metadata", "Metric": "Annotation Source", "Value": annotation_source},
    ])
    rows.extend(_top_table_rows(prefix, "recommended_biomarkers.csv", "Top Recommended Biomarkers", ["RecommendedBiomarkerScore", "ConfidenceScore"]))
    rows.extend(_top_table_rows(prefix, "consensus_biomarkers.csv", "Top Consensus Biomarkers", ["ConsensusScore"]))
    for name, table in nodes.items():
        if graphs[name].number_of_edges() == 0:
            continue
        for _, row in table.loc[table["HubRank"].notna()].head(20).iterrows():
            rows.append({
                "Section": f"{name} Top Hub Proteins",
                "Metric": str(row.get("Protein", "")),
                "Value": f"Rank={row.get('HubRank', '')}; Degree={row.get('Degree', '')}; HubStability={row.get('HubStability', '')}",
            })
    if not community_summary.empty:
        for _, row in community_summary.sort_values(["Network", "NumberOfNodes"], ascending=[True, False]).head(30).iterrows():
            rows.append({
                "Section": "Top Communities",
                "Metric": f"{row['Network']} community {row['CommunityID']}",
                "Value": f"Nodes={row['NumberOfNodes']}; TopHub={row['TopHubProtein']}; MeanImportance={row['MeanImportance']:.4g}",
            })
    report = pd.DataFrame(rows, columns=["Section", "Metric", "Value"])
    report.to_csv(f"{prefix}_ppi_report.csv", index=False)
    report.to_csv("ppi_report.csv", index=False)
    try:
        with pd.ExcelWriter(f"{prefix}_ppi_report.xlsx") as writer:
            report.to_excel(writer, sheet_name="PPI Report", index=False)
            community_summary.to_excel(writer, sheet_name="Communities", index=False)
            hub_stability.to_excel(writer, sheet_name="Hub Stability", index=False)
            for name, table in nodes.items():
                table.to_excel(writer, sheet_name=name[:31], index=False)
        with pd.ExcelWriter("ppi_report.xlsx") as writer:
            report.to_excel(writer, sheet_name="PPI Report", index=False)
            community_summary.to_excel(writer, sheet_name="Communities", index=False)
            hub_stability.to_excel(writer, sheet_name="Hub Stability", index=False)
    except Exception:
        try:
            from engines.reliability.biomarker_reliability import write_simple_xlsx

            write_simple_xlsx(f"{prefix}_ppi_report.xlsx", {
                "PPI Report": report,
                "Communities": community_summary,
                "Hub Stability": hub_stability,
            })
            write_simple_xlsx("ppi_report.xlsx", {
                "PPI Report": report,
                "Communities": community_summary,
                "Hub Stability": hub_stability,
            })
        except Exception:
            pass
    with open(f"{prefix}_ppi_report.md", "w", encoding="utf-8") as handle:
        handle.write("# PPI Network Report\n\n")
        for section, group in report.groupby("Section", sort=False):
            handle.write(f"## {section}\n\n")
            for _, row in group.iterrows():
                handle.write(f"- {row['Metric']}: {row['Value']}\n")
            handle.write("\n")
    with open("ppi_report.md", "w", encoding="utf-8") as handle:
        handle.write("# PPI Network Report\n\n")
        for section, group in report.groupby("Section", sort=False):
            handle.write(f"## {section}\n\n")
            for _, row in group.iterrows():
                handle.write(f"- {row['Metric']}: {row['Value']}\n")
            handle.write("\n")


def _run_network_uncommitted(args: argparse.Namespace) -> dict:
    prefix = args.prefix.strip("_")
    prefix_out = prefix if prefix else "biomarkerml"
    expression = _expression_matrix(
        args.proteinExpFile, excluded_columns=getattr(args, "covariates", None),
        label=getattr(args, "label", "Label"), identifiers=tuple(getattr(args, "identifiers", ("SampleID",))),
    )
    recommended_path = getattr(args, "recommended_path", None)
    if recommended_path:
        from core.data_contracts import read_protein_evidence
        from core.selected_proteins import eligible_selected_proteins
        selected, _ = eligible_selected_proteins(read_protein_evidence(recommended_path), expression.columns, args.SHAPthresh)
        values, kind = _recommended_network_values(selected)
        importance = pd.DataFrame({"Protein": selected["Protein"], "ImportanceValue": selected[values],
                                   "ImportanceType": kind, "Occurrence": 1})
        if values == "MeanAbsSHAP":
            importance["SHAP"] = selected[values]
    else:
        importance = load_importance(prefix, args.patternChosen, args.SHAPthresh, measured=expression.columns)
    seeds = importance["Protein"].astype(str).tolist()
    standard_edges = string_network(seeds, args.combined_score_thresholdHere, args.species, args.offline)
    standard_status = _string_retrieval_status(standard_edges, offline=args.offline)
    standard_details = standard_edges.attrs.get("RetrievalDetails")
    if not standard_edges.empty:
        seed_set = set(seeds)
        standard_edges = deduplicate_undirected_edges(standard_edges[
            standard_edges["Source"].astype(str).isin(seed_set)
            & standard_edges["Target"].astype(str).isin(seed_set)
        ])
    measured_proteins = list(map(str, expression.columns))
    candidate_evidence, candidate_rejections = find_correlated_candidates(
        expression,
        seeds,
        args.CorMethod,
        args.CorThreshold,
    )
    correlated_candidates = list(dict.fromkeys(candidate_evidence.get("Protein", pd.Series(dtype=str)).astype(str)))
    mapped_seeds, seed_mapping_failures = _mapped_string_candidates(
        seeds,
        args.species,
        args.offline,
    )
    mapped_candidates, candidate_mapping_failures = _mapped_string_candidates(
        correlated_candidates,
        args.species,
        args.offline,
    )
    candidate_evidence = candidate_evidence[
        candidate_evidence["Protein"].astype(str).isin(mapped_candidates)
        & candidate_evidence["ConnectedSeedProtein"].astype(str).isin(mapped_seeds)
    ].copy()

    # Direct recovery does not query or depend on seed first neighbors.
    seed_interactions = pd.DataFrame(columns=EDGE_COLUMNS)
    query_universe = sorted(set(mapped_seeds) | set(mapped_candidates))
    measured_interactions = string_network(
        query_universe,
        args.score_thresholdHere,
        args.species,
        args.offline,
        measured_proteins,
    ) if candidate_evidence.shape[0] else pd.DataFrame(columns=EDGE_COLUMNS)
    if candidate_evidence.shape[0] == 0:
        measured_interactions.attrs["RetrievalStatus"] = "offline" if args.offline else "empty"
    measured_status = _string_retrieval_status(measured_interactions, offline=args.offline)
    validated_expansion = select_direct_expansion(
        (pd.DataFrame(columns=EDGE_COLUMNS) if measured_status in {"failed", "incomplete"}
         else measured_interactions),
        seed_interactions,
        candidate_evidence,
        seeds,
        args.combined_score_thresholdHere,
        measured_proteins=set(measured_proteins),
        correlation_threshold=args.CorThreshold,
    )
    expanded_frames = [frame for frame in (standard_edges, validated_expansion) if not frame.empty]
    expanded_edges = (
        deduplicate_undirected_edges(pd.concat(expanded_frames, ignore_index=True))
        if expanded_frames
        else pd.DataFrame(columns=EDGE_COLUMNS)
    )
    string_supported_proteins = set(
        validated_expansion.get("ExpandedProtein", pd.Series(dtype=str)).dropna().astype(str)
    ) - {"", "nan"}
    expanded_edges, anchor_diagnostics = filter_seed_anchored_expansion(
        expanded_edges,
        standard_edges,
        seeds,
    )
    expanded_proteins = set(
        expanded_edges.get("ExpandedProtein", pd.Series(dtype=str)).dropna().astype(str)
    ) - {"", "nan"}
    accepted_pairs = set(zip(
        validated_expansion.get("ConnectedSeedProtein", pd.Series(dtype=str)).astype(str),
        validated_expansion.get("ExpandedProtein", pd.Series(dtype=str)).astype(str),
    ))
    candidate_evidence = candidate_evidence[
        [
            (str(seed), str(protein)) in accepted_pairs
            for seed, protein in zip(candidate_evidence["ConnectedSeedProtein"], candidate_evidence["Protein"])
        ]
    ].copy()
    if expanded_proteins:
        confidence = (
            expanded_edges.loc[
                expanded_edges["ExpandedProtein"].astype(str).isin(expanded_proteins)
            ]
            .groupby(["ConnectedSeedProtein", "ExpandedProtein"], as_index=False)["STRINGConfidence"]
            .max()
            .rename(columns={"ExpandedProtein": "Protein"})
        )
        candidate_evidence = candidate_evidence.merge(
            confidence, on=["ConnectedSeedProtein", "Protein"], how="left", validate="many_to_one",
        )

    seed_status = "not_applicable"
    measured_details = measured_interactions.attrs.get("RetrievalDetails") or {}
    partial_expansion = (measured_status in {"failed", "incomplete"} and standard_status in {"success", "partial_mapping"}
                         and not standard_edges.empty and _string_service_unavailable(measured_details))
    if (
        "failed" in {standard_status, measured_status}
        or "incomplete" in {standard_status, measured_status}
        or not seed_mapping_failures.attrs.get("MappingComplete", True)
        or not candidate_mapping_failures.attrs.get("MappingComplete", True)
    ):
        expansion_status = "incomplete_standard_retained" if partial_expansion else "failed"
    elif not seeds:
        expansion_status = "no_eligible_seeds"
    elif "offline" in {standard_status, measured_status}:
        expansion_status = "offline"
    elif not mapped_seeds:
        expansion_status = "seed_mapping_unavailable"
    elif "partial_mapping" in {standard_status, measured_status} or not set(seeds).issubset(mapped_seeds):
        expansion_status = "partial_mapping"
    elif expanded_proteins:
        expansion_status = "success"
    else:
        expansion_status = "empty"
    mapping_failures = pd.concat(
        [
            seed_mapping_failures,
            candidate_mapping_failures,
            candidate_rejections.loc[
                candidate_rejections["Reason"].astype(str).str.contains("ambiguous|unmapped", regex=True)
            ],
        ],
        ignore_index=True,
    ).drop_duplicates()
    _write_expansion_diagnostics(
        prefix_out,
        measured_count=len(measured_proteins),
        mapped_seed_count=len(mapped_seeds),
        correlated_candidate_count=len(set(correlated_candidates)),
        mapped_candidate_count=len(set(mapped_candidates)),
        supported_candidate_count=len(string_supported_proteins),
        expanded_protein_count=len(expanded_proteins),
        added_edge_count=max(0, len(expanded_edges) - len(standard_edges)),
        final_expanded_edge_count=len(expanded_edges),
        unanchored_component_count=anchor_diagnostics["UnanchoredComponentCountRemoved"],
        unanchored_node_count=anchor_diagnostics["UnanchoredIntroducedNodeCountRemoved"],
        unanchored_edge_count=anchor_diagnostics["UnanchoredExpansionEdgeCountRemoved"],
        retrieval_status=expansion_status,
        standard_retrieval_status=standard_status,
        standard_retrieval_details=standard_details,
        seed_retrieval_details=seed_interactions.attrs.get("RetrievalDetails"),
        measured_retrieval_details=measured_details,
        seed_mapping_complete=seed_mapping_failures.attrs.get("MappingComplete", True),
        candidate_mapping_complete=candidate_mapping_failures.attrs.get("MappingComplete", True),
        mapping_failures=mapping_failures,
        selection_metadata={
            "SeedSelectionRule": "eligible positive true-SHAP canonical recommendation ranking" if recommended_path else "legacy importance ranking",
            "RequestedSeedCount": args.SHAPthresh, "ActualSeedCount": len(seeds),
            "OrderedSeedIdentifiers": json.dumps(seeds), "Target": getattr(args, "label", "Label"),
            "CorrelationMethod": args.CorMethod, "CorrelationThreshold": args.CorThreshold,
        },
    )
    if expansion_status == "failed":
        kind = STRINGServiceUnavailable if _string_service_unavailable(standard_details or {}) else RuntimeError
        raise kind(
            f"Incomplete STRING expansion retrieval for {prefix_out}; "
            f"see {prefix_out}_ppi_expansion_diagnostics.csv "
            f"(standard={standard_status}, seed={seed_status}, measured={measured_status})"
        )
    observed = set(seeds)
    for edge_df in [standard_edges, expanded_edges]:
        if not edge_df.empty:
            observed |= set(edge_df["Source"].dropna().astype(str)) | set(edge_df["Target"].dropna().astype(str))
    annotation_species = getattr(args, "background_species", None) or args.species
    scores = load_annotation_scores(prefix_out, species=annotation_species)
    localized = _empty_annotations(sorted(observed))
    localized = _merge_annotation(localized, scores, "workflow")
    if annotation_root := getattr(args, "annotation_root", None):
        from engines.report.publication_export import _localized_annotation_evidence

        evidence = _localized_annotation_evidence(Path(annotation_root), prefix_out, annotation_species)
        localized = _merge_annotation(localized, evidence, "localized annotation")
    verified = {}
    publication_gene_symbol_map(sorted(observed), species=annotation_species, offline=args.offline,
                                annotations=localized.assign(AnnotationSpecies=annotation_species), evidence=verified)
    merged = verified["annotation_table"]
    score_columns = ["Protein", "ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore"]
    scores = merged.merge(scores.reindex(columns=score_columns), on="Protein", how="left", validate="one_to_one")
    for col in ["ConsensusScore", "StabilityScore", "SupportFrequency", "ConfidenceScore"]:
        current = scores[col] if col in scores.columns else pd.Series(np.nan, index=scores.index)
        scores[col] = pd.to_numeric(current, errors="raise")
    annotation_source = ";".join(sorted(set(";".join(scores["AnnotationSource"].astype(str)).split(";")) - {""}))

    standard_graph = build_graph(standard_edges, seeds, importance, scores)
    standard_graph.graph["RetrievalStatus"] = "no_eligible_seeds" if not seeds else standard_status
    expanded_graph = build_graph(
        expanded_edges,
        seeds,
        importance,
        scores,
        expanded_metadata=True,
        expanded_proteins=expanded_proteins,
        expanded_evidence=candidate_evidence,
    )
    expanded_graph.graph["RetrievalStatus"] = expansion_status
    for graph in (standard_graph, expanded_graph):
        graph.graph["AnnotationSpecies"] = annotation_species
        labels = _annotation_display_mapping(scores)
        nx.set_node_attributes(graph, _disambiguated_labels(graph.nodes, labels), "DisplayLabel")

    standard_nodes, standard_edge_table = _write_network(
        prefix_out,
        "ppi_network",
        standard_graph,
        "PPI Network of Selected Proteins",
        mirror_png="Network_1.png",
    )
    expanded_nodes, expanded_edge_table = _write_network(prefix_out, "ppi_expanded_network", expanded_graph, "Expanded PPI Network of Selected Proteins", mirror_png="Network_2.png")
    node_tables = {"Recommended Biomarkers PPI": standard_nodes, "Expanded PPI": expanded_nodes}
    edge_tables = {"Recommended Biomarkers PPI": standard_edge_table, "Expanded PPI": expanded_edge_table}
    community_summary = write_community_summary(prefix_out, node_tables)
    hub_stability = write_hub_stability(prefix_out, node_tables)
    write_ppi_report(
        prefix_out,
        {"Recommended Biomarkers PPI": standard_graph, "Expanded PPI": expanded_graph},
        node_tables,
        edge_tables,
        community_summary,
        hub_stability,
        args.species,
        annotation_source or "offline",
        annotation_species=annotation_species,
    )

    from engines.reliability.biomarker_reliability import write_publication_summary
    write_publication_summary(prefix_out, task=getattr(args, "task", "ppi"))
    return {"standard": standard_graph, "expanded": expanded_graph, "seeds": set(seeds),
            "selected_recommendations": selected if recommended_path else None}


class STRINGServiceUnavailable(RuntimeError):
    """A verified external STRING connectivity failure, not invalid scientific data."""


def _string_service_unavailable(details):
    return (details.get("FailureCategory") in {"timeout", "connection_failure", "service_unavailable"}
            or (details.get("FailureCategory") == "http_failure" and details.get("HTTPStatus") in {429, 502, 503, 504}))


def _recommended_network_values(selected):
    if "PositiveTrueSHAPModelCount" in selected:
        return "NormalizedImportance", "WithinModelNormalizedImportance"
    return "MeanAbsSHAP", "SHAP"


def _recommended_shap_evidence_fields(selected):
    from core.selected_proteins import TRUE_SHAP_SOURCE_COUNTS

    if "PositiveTrueSHAPModelCount" not in selected:
        return ()
    return ("PositiveTrueSHAPModelCount", "TrueSHAPSupportingModels",
            *(column for column in TRUE_SHAP_SOURCE_COUNTS if column in selected))


def _prepare_recommended_ppi_importance(stage: Path, args: argparse.Namespace, task: str) -> None:
    from core.data_contracts import read_protein_evidence
    from core.selected_proteins import eligible_selected_proteins

    prefix = args.prefix.strip("_") or "biomarkerml"
    source = stage / f"{prefix}_recommended_biomarkers.csv"
    if not source.is_file():
        raise RuntimeError(f"Missing staged PPI recommendation input: {source}")
    measured = _expression_matrix(
        args.proteinExpFile, excluded_columns=getattr(args, "covariates", None),
        label=getattr(args, "label", "Label"), identifiers=tuple(getattr(args, "identifiers", ("SampleID",))),
    ).columns
    selected, _ = eligible_selected_proteins(read_protein_evidence(source), measured, args.SHAPthresh)
    values, kind = _recommended_network_values(selected)
    output = pd.DataFrame({
        "Feature": selected["Protein"],
        "ImportanceValue": selected[values],
        "FeatureRole": selected["FeatureRole"],
        "RecommendedBiomarkerScore": selected["RecommendedBiomarkerScore"],
        values: selected[values],
        "IsTrueSHAP": True,
        "ImportanceType": kind,
        "Importance_Source": kind,
        "Model": "RecommendedBiomarkers",
        "Task": task,
        "FeatureSource": "recommended_biomarkers",
        "Fold": "Full",
        "ClassName": "Global",
        "IsProteinLevel": True,
    })
    for column in _recommended_shap_evidence_fields(selected):
        output[column] = selected[column]
    output.to_csv(stage / f"{prefix}_recommended_ppi_importance_values.csv", index=False)


def _ppi_owned_names(prefix: str, *, aliases: bool, prepared_importance: bool, pattern: str) -> set[str]:
    names = {
        f"{prefix}_ppi_expansion_diagnostics.csv",
        f"{prefix}_ppi_expansion_mapping_failures.csv",
        f"{prefix}_publication_summary.csv",
        f"{prefix}_publication_summary.xlsx",
        f"{prefix}_hub_proteins.csv",
        f"{prefix}_ppi_network_nodes.csv",
        f"{prefix}_ppi_network_edges.csv",
        f"{prefix}_ppi_expanded_network_nodes.csv",
        f"{prefix}_ppi_expanded_network_edges.csv",
        f"{prefix}_ppi_network.geometry.json", f"{prefix}_ppi_expanded_network.geometry.json",
        "Network_1.geometry.json", "Network_2.geometry.json",
    }
    for stem in ("ppi_network", "ppi_expanded_network", "ppi_network_hub_proteins", "ppi_expanded_network_hub_proteins"):
        names.update(f"{prefix}_{stem}.{suffix}" for suffix in ("png", "pdf", "tiff", "figure-formats.json"))
    names.update(f"{prefix}_{stem}_figure_status.csv" for stem in ("ppi_network", "ppi_expanded_network"))
    for stem in ("Network_1", "Network_2"):
        names.update(f"{stem}.{suffix}" for suffix in ("png", "pdf", "tiff", "figure-formats.json"))
    for stem in ("community_summary", "hub_stability"):
        names.update({f"{prefix}_{stem}.csv", f"{stem}.csv"})
    for suffix in ("csv", "md", "xlsx"):
        names.update({f"{prefix}_ppi_report.{suffix}", f"ppi_report.{suffix}"})
    if aliases:
        for stem in ("ppi_network", "ppi_expanded_network"):
            names.update(f"{stem}.{suffix}" for suffix in ("png", "pdf", "tiff", "figure-formats.json"))
        names.update({
            "ppi_network_nodes.csv", "ppi_network_edges.csv",
            "ppi_expanded_network_nodes.csv", "ppi_expanded_network_edges.csv",
            "hub_proteins.csv",
        })
    if prepared_importance or pattern != "recommended_ppi_importance_values.csv":
        names.add(f"{prefix}_recommended_ppi_importance_values.csv")
    return names


def _ppi_stage_inputs(workdir: Path, stage: Path, args: argparse.Namespace, owned: set[str]) -> None:
    prefix = args.prefix.strip("_") or "biomarkerml"
    names = {
        f"{prefix}_{stem}.csv" for stem in (
            "recommended_biomarkers", "consensus_biomarkers", "consensus_biomarker_summary",
            "consensus_model_candidates", "consensus_comparative_metrics", "biomarker_frequency", "biomarker_stability_summary",
            "consensus_hub_proteins",
        )
    }
    names.update(Path(path).name for path in glob.glob(str(workdir / f"{prefix}_*{args.patternChosen}")))
    names.difference_update(getattr(args, "_ppi_ignore_inputs", ()))
    for name in sorted(names - owned):
        source = workdir / name
        if source.is_file():
            shutil.copy2(source, stage / name)


def _ppi_file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _validate_ppi_stage(stage: Path, prefix: str, graphs: dict, owned: set[str], aliases: bool, prepared_importance: bool) -> dict[str, str]:
    from core.data_contracts import read_protein_evidence

    from PIL import Image

    required = {
        f"{prefix}_ppi_expansion_diagnostics.csv": {"ExpansionRetrievalStatus"},
        f"{prefix}_ppi_expansion_mapping_failures.csv": {"Protein", "Reason"},
        f"{prefix}_ppi_network_nodes.csv": {"Protein", "IsSeedBiomarker"},
        f"{prefix}_ppi_expanded_network_nodes.csv": {"Protein", "IsExpandedInteractor"},
        f"{prefix}_ppi_network_edges.csv": {"Source", "Target"},
        f"{prefix}_ppi_expanded_network_edges.csv": {"Source", "Target"},
        f"{prefix}_hub_proteins.csv": {"Protein", "HubRank"},
        f"{prefix}_community_summary.csv": {"Network", "CommunityID"},
        "community_summary.csv": {"Network", "CommunityID"},
        f"{prefix}_hub_stability.csv": {"Protein", "HubStabilityScore"},
        "hub_stability.csv": {"Protein", "HubStabilityScore"},
        f"{prefix}_ppi_report.csv": {"Section", "Metric", "Value"},
        "ppi_report.csv": {"Section", "Metric", "Value"},
        f"{prefix}_publication_summary.csv": {"Field", "Value"},
    }
    if prepared_importance:
        required[f"{prefix}_recommended_ppi_importance_values.csv"] = {
            "Feature", "ImportanceValue", "FeatureRole", "RecommendedBiomarkerScore",
            "IsTrueSHAP", "ImportanceType", "Importance_Source",
        }
        required[f"{prefix}_recommended_biomarkers.csv"] = {
            "Protein", "FeatureRole", "RecommendedBiomarkerScore", "IsTrueSHAP",
        }
        required["recommended_biomarkers.csv"] = required[f"{prefix}_recommended_biomarkers.csv"]
    for name, columns in required.items():
        path = stage / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(f"Missing staged PPI artifact: {name}")
        if not columns.issubset(pd.read_csv(path, nrows=0).columns):
            raise RuntimeError(f"Invalid staged PPI CSV schema: {name}")
    if prepared_importance:
        canonical_recommendation = stage / f"{prefix}_recommended_biomarkers.csv"
        if _ppi_file_hash(canonical_recommendation) != _ppi_file_hash(stage / "recommended_biomarkers.csv"):
            raise RuntimeError("Staged PPI recommendation alias differs from its current source")
        selected = graphs.get("selected_recommendations")
        if selected is None:
            raise RuntimeError("Staged PPI preparation lacks current recommendation evidence")
        path = stage / f"{prefix}_recommended_ppi_importance_values.csv"
        prepared = read_protein_evidence(path)
        values, kind = _recommended_network_values(selected)
        evidence_fields = _recommended_shap_evidence_fields(selected)
        if not {values, *evidence_fields}.issubset(prepared):
            raise RuntimeError(f"Missing staged PPI recommendation evidence: {path}")
        if prepared["Feature"].astype(str).tolist() != selected["Protein"].astype(str).tolist():
            raise RuntimeError(f"Staged PPI importance proteins differ from current selected seeds: {path}")
        for column, expected in (("ImportanceValue", selected[values]),
                                 (values, selected[values]),
                                 ("RecommendedBiomarkerScore", selected["RecommendedBiomarkerScore"])):
            actual = pd.to_numeric(prepared[column], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(actual, expected.to_numpy(dtype=float), rtol=1e-12, atol=0):
                raise RuntimeError(f"Staged PPI {column} differs from current recommendation evidence: {path}")
        if (not prepared["FeatureRole"].eq("BIOMARKER").fillna(False).all()
                or not prepared["IsTrueSHAP"].eq(True).fillna(False).all()
                or not prepared["ImportanceType"].eq(kind).all()
                or not prepared["Importance_Source"].eq(kind).all()
                or any(prepared[column].astype(str).tolist() != selected[column].astype(str).tolist()
                       for column in evidence_fields)):
            raise RuntimeError(f"Staged PPI importance provenance is invalid: {path}")
    diagnostics = pd.read_csv(stage / f"{prefix}_ppi_expansion_diagnostics.csv")
    if diagnostics.empty or str(diagnostics.iloc[0]["ExpansionRetrievalStatus"]).lower() == "failed":
        raise RuntimeError("Incomplete staged PPI retrieval")
    for name in (f"{prefix}_ppi_report.md", "ppi_report.md", f"{prefix}_ppi_report.xlsx", "ppi_report.xlsx", f"{prefix}_publication_summary.xlsx"):
        path = stage / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty staged PPI report: {name}")
        if path.suffix == ".xlsx" and not zipfile.is_zipfile(path):
            raise RuntimeError(f"Invalid staged PPI workbook: {name}")
    for tag, graph in (("ppi_network", graphs["standard"]), ("ppi_expanded_network", graphs["expanded"])):
        mirror = "Network_1" if tag == "ppi_network" else "Network_2"
        figure = stage / f"{prefix}_{tag}.png"
        geometry_path = figure.with_suffix(".geometry.json")
        formats_path = figure.with_suffix(".figure-formats.json")
        if formats_path.is_file():
            record = json.loads(formats_path.read_text(encoding="utf-8"))
            digests = record.get("sha256") if isinstance(record, dict) else None
            if (not isinstance(digests, dict) or record.get("contract") != "three-format-v1"
                    or set(digests) != {"png", "pdf", "tiff"}
                    or any(not (part := figure.with_suffix(f".{fmt}")).is_file()
                           or _ppi_file_hash(part) != digest for fmt, digest in digests.items())):
                raise RuntimeError(f"Invalid staged PPI scientific figure formats: {formats_path}")
            if not geometry_path.is_file():
                raise RuntimeError(f"Missing staged PPI renderer geometry: {geometry_path}")
        if geometry_path.exists():
            geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
            rendered_edges = _rendered_edges(graph)
            rendered_nodes = _visualization_graph(graph, rendered_edges)
            if (not isinstance(geometry, dict) or geometry.get("figure") != figure.name
                    or geometry.get("rendering_status") != "rendered"
                    or not figure.is_file() or geometry.get("figure_sha256") != _ppi_file_hash(figure)
                    or geometry.get("node_identifiers") != sorted(map(str, graph.nodes))
                    or geometry.get("edge_identifiers") != sorted(sorted(map(str, edge)) for edge in graph.edges)
                    or geometry.get("rendered_node_identifiers") != sorted(map(str, rendered_nodes))
                    or geometry.get("rendered_edge_identifiers") != sorted(sorted((str(a), str(b))) for a, b, _ in rendered_edges)
                    or geometry.get("rendered_nodes") != len(rendered_nodes)
                    or geometry.get("rendered_edges") != len(rendered_edges)):
                raise RuntimeError(f"Staged geometry does not match the current graph and figure: {geometry_path}")
            validate_ppi_geometry_summary(geometry, source=geometry_path, complete=True, rendered_edges=len(rendered_edges))
            mirrored_geometry = json.loads((stage / f"{mirror}.geometry.json").read_text(encoding="utf-8"))
            if mirrored_geometry != {**geometry, "figure": f"{mirror}.png"}:
                raise RuntimeError(f"Staged PPI mirror geometry differs from its source: {mirror}")
        nodes = read_protein_evidence(stage / f"{prefix}_{tag}_nodes.csv")
        edges = read_protein_evidence(stage / f"{prefix}_{tag}_edges.csv")
        if not nodes["Protein"].is_unique or set(nodes["Protein"].astype(str)) != set(map(str, graph.nodes)):
            raise RuntimeError(f"Staged PPI nodes differ from the validated graph: {tag}")
        exported_edges = {frozenset(pair) for pair in edges[["Source", "Target"]].astype(str).itertuples(index=False, name=None)}
        graph_edges = {frozenset(map(str, pair)) for pair in graph.edges}
        if len(exported_edges) != len(edges) or exported_edges != graph_edges:
            raise RuntimeError(f"Staged PPI edges differ from the validated graph: {tag}")
        for row in nodes.itertuples(index=False):
            attrs = graph.nodes[str(row.Protein)]
            if bool(row.IsSeedBiomarker) != bool(attrs["IsSeedBiomarker"]) or bool(row.IsExpandedInteractor) != bool(attrs["IsExpandedInteractor"]):
                raise RuntimeError(f"Staged PPI node roles differ from the validated graph: {tag}")
            if row.Degree != graph.degree(str(row.Protein)):
                raise RuntimeError(f"Staged PPI node degree differs from the validated graph: {tag}")
        # Graph edges are undirected, but STRING endpoint metadata is not.
        oriented = {(str(left), str(right)) for left, right in graph.edges}
        for row in edges.itertuples(index=False):
            source, target = str(row.Source), str(row.Target)
            attrs = graph.edges[source, target]
            if (source, target) not in oriented:
                attrs = dict(attrs, SourceSTRINGID=attrs.get("TargetSTRINGID"), TargetSTRINGID=attrs.get("SourceSTRINGID"))
            for field in ("SourceSTRINGID", "TargetSTRINGID", "ConnectedSeedProtein", "ExpandedProtein"):
                recorded, original = getattr(row, field), attrs.get(field)
                if ("" if pd.isna(recorded) else str(recorded)) != ("" if pd.isna(original) else str(original)):
                    raise RuntimeError(f"Staged PPI edge identity differs from the validated graph: {tag} {field}")
            expected = float(attrs.get("STRINGScore", np.nan))
            if not np.isclose(float(row.STRINGScore), expected, rtol=1e-12, atol=0, equal_nan=True):
                raise RuntimeError(f"Staged PPI edge score differs from the validated graph: {tag}")
        for node in graph.nodes:
            if tag == "ppi_expanded_network" and node not in graphs["standard"]:
                if not any(nx.has_path(graph, node, seed) for seed in graphs["seeds"] if seed in graph):
                    raise RuntimeError(f"Unanchored staged expanded PPI node: {node}")
        figure_status = stage / f"{prefix}_{tag}_figure_status.csv"
        if figure_status.is_file():
            status = pd.read_csv(figure_status, dtype=str, keep_default_na=False).to_dict("records")
            if (len(status) != 1 or status[0].get("Network") != tag
                    or status[0].get("Status") != "rendering_unavailable" or not status[0].get("Reason", "").strip()
                    or any(figure.with_suffix(suffix).exists()
                           for suffix in (".png", ".pdf", ".tiff", ".figure-formats.json", ".geometry.json"))):
                raise RuntimeError(f"Inconsistent staged PPI figure availability: {figure_status}")
        elif graph.number_of_nodes():
            for name in (f"{prefix}_{tag}.png", f"{mirror}.png"):
                path = stage / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise RuntimeError(f"Missing staged PPI figure: {name}")
    produced = {}
    for path in stage.iterdir():
        if path.name not in owned:
            continue
        if not path.is_file() or path.is_symlink() or path.stat().st_size == 0:
            raise RuntimeError(f"Invalid staged PPI output: {path.name}")
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.verify()
        produced[path.name] = _ppi_file_hash(path)
    for stem, mirror in (("ppi_network", "Network_1"), ("ppi_expanded_network", "Network_2")):
        for suffix in ("png", "pdf", "tiff", "figure-formats.json"):
            if produced.get(f"{prefix}_{stem}.{suffix}") != produced.get(f"{mirror}.{suffix}"):
                raise RuntimeError(f"Staged PPI mirror {mirror}.{suffix} differs from its source.")
    if aliases:
        for stem in ("ppi_network", "ppi_expanded_network"):
            for suffix in ("png", "pdf", "tiff", "figure-formats.json"):
                source, alias = f"{prefix}_{stem}.{suffix}", f"{stem}.{suffix}"
                if source in produced and produced.get(alias) != produced[source]:
                    raise RuntimeError(f"Staged PPI alias does not match its source: {alias}")
        for stem in ("ppi_network_nodes", "ppi_network_edges", "ppi_expanded_network_nodes", "ppi_expanded_network_edges", "hub_proteins", "ppi_report"):
            for suffix in (("csv", "md") if stem == "ppi_report" else ("csv",)):
                source, alias = f"{prefix}_{stem}.{suffix}", f"{stem}.{suffix}"
                if produced.get(alias) != produced.get(source):
                    raise RuntimeError(f"Staged PPI alias does not match its source: {alias}")
    for stem in ("community_summary", "hub_stability", "ppi_report"):
        suffixes = ("csv", "md") if stem == "ppi_report" else ("csv",)
        for suffix in suffixes:
            source, alias = f"{prefix}_{stem}.{suffix}", f"{stem}.{suffix}"
            if produced.get(alias) != produced.get(source):
                raise RuntimeError(f"Staged PPI report alias does not match its source: {alias}")
    return produced


def _commit_ppi_stage(stage: Path, workdir: Path, owned: set[str], produced: dict[str, str], rollback: dict) -> None:
    backup = Path(tempfile.mkdtemp(prefix=".ppi-rollback-", dir=workdir))
    moved = []
    installed = []
    cleanup_backup = False
    try:
        for name in sorted(owned):
            destination = workdir / name
            if destination.exists() or destination.is_symlink():
                if destination.is_dir() and not destination.is_symlink():
                    raise RuntimeError(f"PPI output path is a directory: {destination}")
                # Record intent before rename, including interruptions after it succeeds.
                moved.append(name)
                os.replace(destination, backup / name)
        for name in sorted(produced):
            installed.append(name)
            os.replace(stage / name, workdir / name)
        if any(_ppi_file_hash(workdir / name) != digest for name, digest in produced.items()):
            raise RuntimeError("Committed PPI artifact hash mismatch")
        if any((workdir / name).exists() or (workdir / name).is_symlink() for name in owned - produced.keys()):
            raise RuntimeError("Stale PPI artifact survived commit")
        rollback["Outcome"] = "not_needed"
        cleanup_backup = True
    except BaseException as original:
        cleanup_backup = False
        try:
            for name in installed:
                (workdir / name).unlink(missing_ok=True)
            for name in moved:
                saved = backup / name
                if saved.exists() or saved.is_symlink():
                    os.replace(saved, workdir / name)
            rollback["Outcome"] = "restored"
            cleanup_backup = True
        except BaseException as restore_error:
            rollback["Outcome"] = f"failed: {type(restore_error).__name__}; backup={backup}"
            original.add_note(f"PPI rollback failed; preserved backup at {backup}: {restore_error}")
        raise
    finally:
        if cleanup_backup:
            try:
                shutil.rmtree(backup)
            except OSError:
                logging.exception("Could not remove private PPI rollback directory: %s", backup)


@publication_annotation_run()
def run_network(args: argparse.Namespace) -> None:
    workdir = Path.cwd()
    prefix = args.prefix.strip("_") or "biomarkerml"
    aliases = bool(getattr(args, "_ppi_aliases", True))
    prepared_importance = callable(getattr(args, "_prepare_ppi_stage", None))
    owned = _ppi_owned_names(prefix, aliases=aliases, prepared_importance=prepared_importance, pattern=args.patternChosen)
    if prepared_importance and getattr(args, "recommended_path", None):
        owned.update({f"{prefix}_recommended_biomarkers.csv", "recommended_biomarkers.csv"})
    staged_args = copy.copy(args)
    expression = Path(staged_args.proteinExpFile)
    if not expression.is_absolute() and (workdir / expression).exists():
        staged_args.proteinExpFile = str((workdir / expression).resolve())
    failure_stage = "prepare"
    rollback = {"Outcome": "not_needed"}
    staged_outputs = {}
    diagnostic_payloads = {}
    with tempfile.TemporaryDirectory(prefix=".ppi-stage-", dir=workdir) as stage_path:
        stage = Path(stage_path)
        try:
            _ppi_stage_inputs(workdir, stage, staged_args, owned)
            if getattr(args, "recommended_path", None):
                from core.selected_proteins import require_current_recommendation_source

                recommendation = Path(args.recommended_path).resolve()
                if not recommendation.is_file():
                    raise RuntimeError(f"Missing PPI recommendation input: {recommendation}")
                require_current_recommendation_source(recommendation, prefix, task=getattr(args, "task", None))
                staged_recommendation = stage / f"{prefix}_recommended_biomarkers.csv"
                shutil.copy2(recommendation, staged_recommendation)
                if prepared_importance:
                    shutil.copy2(staged_recommendation, stage / "recommended_biomarkers.csv")
                staged_args.recommended_path = str(staged_recommendation)
            prepare = getattr(args, "_prepare_ppi_stage", None)
            if prepare is not None:
                prepare(stage)
            previous = Path.cwd()
            try:
                os.chdir(stage)
                failure_stage = "compute"
                with publication_annotation_run(workdir, prefix):
                    graphs = _run_network_uncommitted(staged_args)
                if aliases:
                    failure_stage = "aliases"
                    from core.workflow_tasks import _alias_ppi_outputs
                    _alias_ppi_outputs(prefix, stage)
            finally:
                os.chdir(previous)
            failure_stage = "validate"
            staged_outputs = _validate_ppi_stage(stage, prefix, graphs, owned, aliases, prepared_importance)
            diagnostic_payloads = {
                suffix: (stage / f"{prefix}_{suffix}").read_bytes()
                for suffix in ("ppi_expansion_diagnostics.csv", "ppi_expansion_mapping_failures.csv")
            }
            failure_stage = "commit"
            _commit_ppi_stage(stage, workdir, owned, staged_outputs, rollback)
        except Exception as error:
            try:
                failure_dir = workdir / ".ppi_failed_attempts" / uuid.uuid4().hex
                failure_dir.mkdir(parents=True)
                for suffix in ("ppi_expansion_diagnostics.csv", "ppi_expansion_mapping_failures.csv"):
                    source = stage / f"{prefix}_{suffix}"
                    if source.is_file():
                        shutil.copy2(source, failure_dir / source.name)
                    elif suffix in diagnostic_payloads:
                        (failure_dir / source.name).write_bytes(diagnostic_payloads[suffix])
                diagnostics = failure_dir / f"{prefix}_ppi_expansion_diagnostics.csv"
                record = pd.read_csv(diagnostics).iloc[0].to_dict() if diagnostics.is_file() else {}
                (failure_dir / "failure.json").write_text(json.dumps({
                    "FailureStage": failure_stage,
                    "Error": f"{type(error).__name__}: {error}",
                    "RetrievalStatus": record.get("ExpansionRetrievalStatus"),
                    "StandardRetrievalStatus": record.get("StandardRetrievalStatus"),
                    "StandardFailureCategory": record.get("StandardRetrievalFailureCategory"),
                    "StandardComplete": record.get("StandardRetrievalComplete"),
                    "SeedFailureCategory": record.get("SeedRetrievalFailureCategory"),
                    "MeasuredFailureCategory": record.get("MeasuredRetrievalFailureCategory"),
                    "SeedComplete": record.get("SeedRetrievalComplete"),
                    "MeasuredComplete": record.get("MeasuredRetrievalComplete"),
                    "AttemptedOutputs": sorted(owned),
                    "StagedOutputs": sorted(staged_outputs),
                    "RollbackOutcome": rollback["Outcome"],
                }, default=str, indent=2), encoding="utf-8")
            except Exception:
                logging.exception("Could not persist failed PPI attempt diagnostics; preserving original error")
            raise


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    args.prefix = build_output_prefix(args.input, args.prefix)
    outdir = task_output_dir(args.outdir, "ppi")
    patterns = [
        f"{args.prefix}_*{args.patternChosen}",
        *(f"{args.prefix}_{stem}.csv" for stem in (
            "recommended_biomarkers", "consensus_biomarkers", "consensus_biomarker_summary",
            "consensus_model_candidates", "consensus_comparative_metrics", "biomarker_frequency", "biomarker_stability_summary",
            "consensus_hub_proteins",
        )),
    ]
    stage_task_inputs(args.input, outdir, args.prefix, patterns=patterns)
    if args.proteinExpFile == "Case1.csv" and args.input and Path(args.input).is_file():
        args.proteinExpFile = str(Path(args.input).resolve())
    with task_run_context(args.outdir, "ppi"):
        run_network(args)


if __name__ == "__main__":
    main()
