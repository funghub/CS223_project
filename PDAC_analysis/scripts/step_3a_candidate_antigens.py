"""Dataset 3: nominate candidate tumor-associated antigens from the saved atlas.

Run from any folder: python code/step_3a_candidate_antigens.py
Replot saved DE only: python code/step_3a_candidate_antigens.py --volcano-only
Input is the immune-CellTypist H5AD, using its UPDATED combined annotations.
This file's .raw is full-gene log1p(CP10K), not original counts. Accordingly,
DE is exploratory cell-level Scanpy Wilcoxon, not donor-level pseudobulk.
Nothing is written to the source H5AD. No expression is uploaded anywhere.
The first run downloads public HGNC annotations if the local cache is absent.

Dependencies: anndata, h5py, numpy, pandas, scipy, scanpy, matplotlib, requests.
This nominates RNA-expression candidates, not validated vaccine targets.
"""

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import anndata as ad
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scanpy as sc
from scipy import sparse
from scipy.special import log_ndtr


# ------------------------------ Configuration ------------------------------
ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "processed_data/dataset_3_immune_celltypist.h5ad"
OUTPUT_DIR = ROOT / "output" / "step3a" / "candidate_antigens"
ANNOTATION_COLUMN = "cell_type_immune_refined"
PATIENT_COLUMN = "Patient"
CONDITION_COLUMN = "CONDITION"
MALIGNANT_LABELS = {"Malignant epithelial"}
NORMAL_DUCTAL_LABELS = {"Ductal cell type 1", "Ductal cell type 2", "Ductal cell", "Ductal cells"}
TUMOR_CONDITION, NORMAL_CONDITION = "T", "N"

# These are transparent screening rules, not validated therapeutic cutoffs.
STRICT = dict(min_log2fc=2.0, max_padj=0.05, min_malignant_pct=50.0,
              max_normal_ductal_pct=10.0, min_patient_pct=70.0)
RELAXED = dict(min_log2fc=1.0, max_padj=0.10, min_malignant_pct=25.0,
               max_normal_ductal_pct=25.0, min_patient_pct=50.0)
FEW_CANDIDATES = 20
MIN_MALIGNANT_CELLS_PER_PATIENT = 20
PATIENT_DETECTION_PCT = 20.0  # A patient expresses a gene at >=20% malignant-cell detection.
MIN_COMPARISON_CELLS = 5
DETECTION_CUTOFF = 0.0  # Positive normalized expression counts as detected.
NORMALIZATION_TARGET = 10000.0
NORMALIZATION_RTOL = 0.02
NORMALIZATION_SAMPLE_CELLS = 256
LOG2FC_PSEUDOCOUNT = 1.0  # Added to arithmetic mean CP10K, not to mean log expression.
TOP_GENES_TO_PLOT = 20
MIN_CELL_TYPE_CELLS_FOR_PLOT = 20
PROFILE_CHUNK_SIZE = 2048
RANDOM_SEED = 1337
PLOT_DPI = 250
SCORE_WEIGHTS = dict(specificity=0.35, malignant_detection=0.25,
                     patient_consistency=0.20, expression=0.20)
KNOWN_ANTIGENS = ["MUC1", "GPC1", "ADAM9", "EFNB2", "MET", "TMOD3", "TPX2", "WNT7A", "MSLN"]
HOUSEKEEPING_REVIEW = {"ACTB", "ACTG1", "GAPDH", "B2M", "EEF1A1", "EEF2", "PPIA",
                       "UBC", "UBB", "HPRT1", "PGK1", "TUBB", "TUBA1B", "TBP"}
CELL_CYCLE_REVIEW = {"MKI67", "TOP2A", "TPX2", "UBE2C", "BIRC5", "CCNB1", "CCNB2",
                     "CDK1", "CDC20", "CENPF", "TK1", "TYMS", "PCNA", "MCM2", "MCM3",
                     "MCM4", "MCM5", "MCM6", "MCM7", "AURKA", "AURKB", "PLK1"}
HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
HGNC_CACHE = ROOT / "output" / "step3a" / "gene_annotation_reference/hgnc_complete_set.tsv"
STEP2A_CHECKPOINTS = ROOT / "output" / "step2a" / "dataset_3/checkpoint_interactions.csv"

LIMITATIONS = (
    "Malignant identity is inherited from existing annotations, not independently established by CNV analysis. "
    "Only explicitly malignant-labeled tumor cells are used; other tumor ductal/epithelial cells are not "
    "automatically declared malignant. Wilcoxon treats cells as observations and does not account for "
    "within-patient dependence, patient/batch effects, or subtype composition. Adjusted cell-level p-values "
    "may overstate evidence across biological replicates. Patient consistency here is descriptive, not a "
    "replacement for donor-level differential expression. Normal-ductal specificity is not whole-body "
    "normal-tissue specificity. This run does not analyze the other two datasets. RNA expression does not "
    "establish protein abundance, antigen presentation, immunogenicity, or therapeutic safety; MUC1 "
    "tumor-specific glycosylation and protein isoforms are not resolved by this gene-level screen."
)


def note(message, notes):
    logging.info(message)
    notes.append(str(message))


def matrix_reader(node):
    return ad.io.sparse_dataset(node) if isinstance(node, h5py.Group) else node


def to_csr(values):
    result = sparse.csr_matrix(values, dtype=np.float32)
    result.eliminate_zeros()
    return result


def verify_lognorm(x, description):
    """Verify log1p(CP10K), never round/reconstruct integer counts from it."""
    if not np.isfinite(x.data).all() or (x.data.size and x.data.min() < 0):
        raise ValueError(f"{description}: nonfinite/negative values; scaled data are unsuitable.")
    if x.data.size and x.data.max() > np.log1p(NORMALIZATION_TARGET) + NORMALIZATION_RTOL:
        raise ValueError(f"{description}: values do not match the expected log1p(CP10K) scale.")
    linear = x.astype(np.float64, copy=True)
    linear.data = np.expm1(linear.data)
    totals = np.asarray(linear.sum(axis=1)).ravel()
    if not np.allclose(totals, NORMALIZATION_TARGET, rtol=NORMALIZATION_RTOL, atol=0):
        raise ValueError(f"{description}: expm1 row totals are not approximately {NORMALIZATION_TARGET:g}. "
                         "Check the source matrix/normalization instead of normalizing it blindly.")
    return float(totals.min()), float(totals.max())


def expression_metrics(x):
    """Arithmetic mean normalized expression, mean log expression, detection %."""
    if x.shape[0] == 0:
        raise ValueError("Cannot summarize an empty cell population.")
    linear = x.astype(np.float64, copy=True)
    linear.data = np.expm1(linear.data)
    return {
        "mean_normalized_expression": np.asarray(linear.mean(axis=0)).ravel(),
        "mean_log1p_expression": np.asarray(x.mean(axis=0)).ravel(),
        "pct_expressing": np.asarray((x > DETECTION_CUTOFF).sum(axis=0)).ravel() * 100 / x.shape[0],
    }


def select_groups(obs, out, notes):
    required = [ANNOTATION_COLUMN, PATIENT_COLUMN, CONDITION_COLUMN]
    missing = [c for c in required if c not in obs]
    if missing:
        raise ValueError(f"Missing metadata: {missing}. Available columns: {list(obs.columns)}")
    if not obs.index.is_unique:
        raise ValueError("Cell identifiers must be unique.")
    labels = obs[ANNOTATION_COLUMN].astype("string").fillna("Uncertain").astype(str)
    conditions = obs[CONDITION_COLUMN].astype("string").fillna("Unknown").astype(str)
    patients = obs[PATIENT_COLUMN].astype("string").str.strip()
    patients = patients.mask(patients.str.lower().isin(["", "nan", "none", "unknown", "na", "n/a"]))
    malignant = labels.isin(MALIGNANT_LABELS) & conditions.eq(TUMOR_CONDITION)
    normal = labels.isin(NORMAL_DUCTAL_LABELS) & conditions.eq(NORMAL_CONDITION)
    audit = pd.DataFrame({"annotation": labels, "condition": conditions, "patient": patients}, index=obs.index)
    audit["analysis_group"] = np.select([malignant, normal], ["Malignant", "Normal ductal"], default="Other")
    if "cell_type_original" in obs:
        audit["cell_type_original"] = obs["cell_type_original"]
    audit.to_csv(out / "cell_group_assignments.csv", index_label="cell_id")
    rows = []
    for name, mask in [("Malignant", malignant), ("Normal ductal", normal)]:
        rows.append(dict(group=name, n_cells=int(mask.sum()), n_patients=int(patients[mask].nunique()),
                         cells_missing_patient=int(patients[mask].isna().sum())))
    counts = pd.DataFrame(rows)
    counts.to_csv(out / "group_counts.csv", index=False)
    note("Comparison groups:\n" + counts.to_string(index=False), notes)
    if not normal.any():
        raise ValueError("No normal ductal cells match the existing annotations and condition. "
                         "No unrelated normal population will be substituted.")
    if not malignant.any():
        raise ValueError("No explicitly malignant-labeled tumor cells found; tumor origin alone is insufficient.")
    if min(int(malignant.sum()), int(normal.sum())) < MIN_COMPARISON_CELLS:
        raise ValueError("Too few cells in a comparison group; inspect group_counts.csv.")
    note("Available metadata columns: " + ", ".join(obs.columns), notes)
    pd.crosstab(conditions, labels).to_csv(out / "metadata_annotation_counts.csv")
    return audit, malignant.to_numpy(), normal.to_numpy()


def run_de(x, comparison_obs, genes, notes):
    """All-gene log-normalized comparison, never scaled X or an embedding."""
    cells = ad.AnnData(X=x, obs=comparison_obs[["analysis_group"]].copy(),
                       var=pd.DataFrame(index=genes))
    cells.obs["analysis_group"] = cells.obs["analysis_group"].astype("category")
    sc.tl.rank_genes_groups(cells, groupby="analysis_group", groups=["Malignant"],
                           reference="Normal ductal", method="wilcoxon", tie_correct=True,
                           corr_method="benjamini-hochberg", n_genes=len(genes), use_raw=False)
    result = sc.get.rank_genes_groups_df(cells, group="Malignant").rename(columns={
        "names": "gene", "pvals": "p_value", "pvals_adj": "adjusted_p_value",
        "logfoldchanges": "scanpy_approx_log2fc", "scores": "wilcoxon_score",
    }).set_index("gene").reindex(genes)
    note(f"DE: exploratory cell-level Scanpy Wilcoxon; BH correction over {len(genes):,} genes.", notes)
    note("Reported log2 fold change uses arithmetic mean CP10K with pseudocount "
         f"{LOG2FC_PSEUDOCOUNT:g}. Scanpy's approximate fold change is retained separately.", notes)
    return result


def summarize_patients(x, comparison_obs, genes, out, notes):
    """Describe consistency across patients without treating cells as replicates."""
    malignant = comparison_obs.analysis_group.eq("Malignant")
    ids = comparison_obs.loc[malignant, "patient"].dropna().unique()
    coverage = np.zeros(len(genes), dtype=int)
    eligible_count = 0
    heatmaps, rows = {}, []
    for patient in sorted(ids):
        mask = (malignant & comparison_obs.patient.eq(patient).fillna(False)).to_numpy(dtype=bool)
        metrics = expression_metrics(x[mask])
        n = int(mask.sum())
        eligible = n >= MIN_MALIGNANT_CELLS_PER_PATIENT
        expressed = metrics["pct_expressing"] >= PATIENT_DETECTION_PCT
        if eligible:
            eligible_count += 1
            coverage += expressed
        heatmaps[patient] = metrics["mean_log1p_expression"]
        rows.append(pd.DataFrame({"gene": genes, "patient": patient, "n_malignant_cells": n,
                                  "eligible_patient": eligible, "patient_expresses_gene": expressed, **metrics}))
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out / "patient_level_expression.csv", index=False)
    else:
        pd.DataFrame(columns=["gene", "patient", "n_malignant_cells", "eligible_patient",
                              "patient_expresses_gene", "mean_normalized_expression", "mean_log1p_expression",
                              "pct_expressing"]).to_csv(out / "patient_level_expression.csv", index=False)
    pct = 100 * coverage / eligible_count if eligible_count else np.full(len(genes), np.nan)
    note(f"Eligible tumor patients: {eligible_count}/{len(ids)}; eligibility >= "
         f"{MIN_MALIGNANT_CELLS_PER_PATIENT} malignant cells, gene detection >= {PATIENT_DETECTION_PCT:g}%.", notes)
    if eligible_count == 0:
        note("No eligible patients: consistency is unavailable and neither candidate list can pass its patient filter.", notes)
    return pct, coverage, eligible_count, pd.DataFrame(heatmaps, index=genes)


def fetch_hgnc(cache, offline):
    """Download a public reference once; never send sample/gene query data."""
    if not cache.is_file():
        if offline:
            raise ValueError(f"Protein-coding annotation cache missing: {cache}. "
                             f"Supply --hgnc PATH or download {HGNC_URL} first.")
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(".tmp")
        with requests.get(HGNC_URL, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(1024 * 1024):
                    handle.write(chunk)
        # Check the schema before promoting the cached download.
        if not {"symbol", "locus_group", "ensembl_gene_id"}.issubset(pd.read_csv(temporary, sep="\t", nrows=1).columns):
            raise ValueError("Downloaded HGNC file has an unexpected schema.")
        temporary.replace(cache)
    return pd.read_csv(cache, sep="\t", dtype=str, low_memory=False).fillna("")


def annotate_genes(var, genes, hgnc_path, offline, notes):
    result = pd.DataFrame(index=genes)
    ensembl_column = next((c for c in ["ENSEMBL", "ensembl_gene_id", "gene_ids"] if c in var), None)
    ensembl = var[ensembl_column].astype("string").fillna("").str.split(".").str[0] if ensembl_column else pd.Series("", index=var.index)
    result["ensembl_gene_id"] = ensembl.to_numpy()
    biotype_column = next((c for c in ["gene_biotype", "gene_type", "feature_biotype", "biotype"]
                           if c in var and var[c].astype(str).str.lower().isin(
                               ["protein_coding", "protein-coding gene", "gene with protein product"]).any()), None)
    if biotype_column:
        result["gene_biotype"] = var[biotype_column].astype(str).to_numpy()
        result["is_protein_coding"] = result.gene_biotype.str.lower().isin(
            ["protein_coding", "protein-coding gene", "gene with protein product"])
        note("Protein-coding source: input .raw.var[" + biotype_column + "].", notes)
    else:
        reference = fetch_hgnc(hgnc_path, offline)
        if "status" in reference:
            reference = reference.loc[reference.status.eq("Approved")]
        symbols = reference.drop_duplicates("symbol").set_index("symbol")["locus_group"]
        ids = reference.loc[reference.ensembl_gene_id.ne("")].drop_duplicates("ensembl_gene_id").set_index("ensembl_gene_id")["locus_group"]
        by_id = pd.Series(result.ensembl_gene_id.map(ids).to_numpy(), index=genes)
        by_symbol = pd.Series(genes.map(symbols), index=genes)
        result["gene_biotype"] = by_id.fillna(by_symbol).fillna("unknown")
        result["is_protein_coding"] = result.gene_biotype.eq("protein-coding gene")
        note(f"Protein-coding source: HGNC cache {hgnc_path}; SHA256 "
             + hashlib.sha256(hgnc_path.read_bytes()).hexdigest(), notes)
    result["is_mitochondrial"] = genes.str.upper().str.startswith("MT-")
    # Avoid incorrectly excluding RPS6K-family kinases as ribosomal proteins.
    ribo = genes.str.match(r"^(?:RPL|RPS|MRPL|MRPS)\d") & ~genes.str.startswith("RPS6K")
    result["is_ribosomal"] = ribo | genes.isin(["RPLP0", "RPLP1", "RPLP2", "RPSA"])
    result["housekeeping_review"] = genes.isin(HOUSEKEEPING_REVIEW)
    result["cell_cycle_review"] = genes.isin(CELL_CYCLE_REVIEW)
    result["review_flags"] = [";".join(label for label, flag in [
        ("housekeeping_or_broad_expression", row.housekeeping_review),
        ("cell_cycle_associated", row.cell_cycle_review),
        ("protein_coding_unconfirmed", not row.is_protein_coding),
    ] if flag) for row in result.itertuples()]
    note(f"Protein-coding genes confirmed: {int(result.is_protein_coding.sum()):,}/{len(result):,}.", notes)
    return result


def candidate_filters(table, thresholds):
    tests = {
        "Protein coding": table.is_protein_coding,
        "Exclude mitochondrial/ribosomal": ~(table.is_mitochondrial | table.is_ribosomal),
        f"Log2FC >= {thresholds['min_log2fc']:g}": table.log2_fold_change.ge(thresholds["min_log2fc"]),
        f"Adjusted p <= {thresholds['max_padj']:g}": table.adjusted_p_value.le(thresholds["max_padj"]),
        f"Malignant detection >= {thresholds['min_malignant_pct']:g}%": table.pct_malignant_expressing.ge(thresholds["min_malignant_pct"]),
        f"Normal ductal detection <= {thresholds['max_normal_ductal_pct']:g}%": table.pct_normal_ductal_expressing.le(thresholds["max_normal_ductal_pct"]),
        f"Patient coverage >= {thresholds['min_patient_pct']:g}%": table.pct_tumor_patients_expressing.ge(thresholds["min_patient_pct"]),
    }
    keep = pd.Series(True, index=table.index)
    counts = [dict(filter="All genes", individual_pass=len(table), cumulative_pass=len(table))]
    for label, test in tests.items():
        keep &= test.fillna(False)
        counts.append(dict(filter=label, individual_pass=int(test.sum()), cumulative_pass=int(keep.sum())))
    return keep, pd.DataFrame(counts)


def rank_candidates(table):
    """A transparent heuristic score, not a probability or treatment-effect score."""
    if not np.isclose(sum(SCORE_WEIGHTS.values()), 1):
        raise ValueError("SCORE_WEIGHTS must sum to one.")
    specificity = 1 - table.pct_normal_ductal_expressing / 100
    expression = table.mean_normalized_expression_malignant.rank(pct=True)
    table["priority_score"] = 100 * (
        SCORE_WEIGHTS["specificity"] * specificity
        + SCORE_WEIGHTS["malignant_detection"] * table.pct_malignant_expressing / 100
        + SCORE_WEIGHTS["patient_consistency"] * table.pct_tumor_patients_expressing.fillna(0) / 100
        + SCORE_WEIGHTS["expression"] * expression)
    return table.sort_values(["priority_score", "log2_fold_change", "adjusted_p_value"],
                             ascending=[False, False, True], kind="stable")


def profile_cell_types(reader, audit, all_genes, wanted_genes):
    """Stream full atlas rows, retaining only nominated/known genes in summaries."""
    genes = pd.Index([g for g in wanted_genes if g in all_genes])
    positions = all_genes.get_indexer(genes)
    keys = pd.MultiIndex.from_frame(audit[["condition", "annotation"]])
    codes, names = pd.factorize(keys, sort=True)
    n = np.bincount(codes, minlength=len(names))
    sums = np.zeros((len(names), len(genes)), dtype=np.float64)
    linear_sums, detected = np.zeros_like(sums), np.zeros_like(sums)
    for start in range(0, len(audit), PROFILE_CHUNK_SIZE):
        stop = min(start + PROFILE_CHUNK_SIZE, len(audit))
        block = to_csr(reader[start:stop, :])[:, positions]
        indicator = sparse.csr_matrix((np.ones(stop-start), (codes[start:stop], np.arange(stop-start))),
                                      shape=(len(names), stop-start))
        sums += (indicator @ block).toarray()
        linear = block.astype(np.float64, copy=True)
        linear.data = np.expm1(linear.data)
        linear_sums += (indicator @ linear).toarray()
        detected += (indicator @ (block > DETECTION_CUTOFF)).toarray()
    rows = []
    for code, (condition, annotation) in enumerate(names):
        patient_mask = codes == code
        rows.append(pd.DataFrame({"gene": genes, "condition": condition, "cell_type": annotation,
                                  "n_cells": n[code], "n_patients": audit.loc[patient_mask, "patient"].nunique(),
                                  "mean_normalized_expression": linear_sums[code]/n[code],
                                  "mean_log1p_expression": sums[code]/n[code],
                                  "pct_expressing": 100*detected[code]/n[code]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def save_plot(fig, out, name):
    for extension in ("png", "pdf"):
        fig.savefig(out / f"{name}.{extension}", dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)


def placeholder(out, name, text):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True)
    ax.set_axis_off()
    save_plot(fig, out, name)


def dotplot(profiles, genes, out, name, title):
    selected = profiles.loc[profiles.gene.isin(genes) & (
        profiles.condition.eq(NORMAL_CONDITION) | profiles.cell_type.isin(MALIGNANT_LABELS)
    ) & profiles.n_cells.ge(MIN_CELL_TYPE_CELLS_FOR_PLOT)].copy()
    if selected.empty:
        placeholder(out, name, "No available genes/groups for this plot.")
        return
    selected["group"] = selected.condition + " | " + selected.cell_type
    groups = selected.group.drop_duplicates().tolist()
    selected["xx"] = selected.gene.map({gene: i for i, gene in enumerate(genes)})
    selected["yy"] = selected.group.map({group: i for i, group in enumerate(groups)})
    fig, ax = plt.subplots(figsize=(max(9, len(genes)*0.48), max(5, len(groups)*0.33)))
    dots = ax.scatter(selected.xx, selected.yy, s=selected.pct_expressing*1.5,
                      c=selected.mean_log1p_expression, cmap="viridis", vmin=0)
    ax.set_xticks(range(len(genes)), genes, rotation=65, ha="right")
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_title(title + f"\nGroups with >= {MIN_CELL_TYPE_CELLS_FOR_PLOT} cells; area = detection %")
    fig.colorbar(dots, ax=ax, label="Mean log1p(CP10K)", fraction=0.03)
    handles = [ax.scatter([], [], s=p*1.5, c="grey", label=f"{p}%") for p in [10, 50, 100]]
    ax.legend(handles=handles, title="Detected", bbox_to_anchor=(1.15, 1), loc="upper left")
    save_plot(fig, out, name)


def volcano_y_values(table):
    """Use saved adjusted p-values; recover underflowed zeros for display only.

    Scanpy Wilcoxon uses a two-sided normal approximation. For zero p-values,
    recover log(p) from the saved Z scores and apply BH directly in log space.
    Stored Z scores are rounded, so recovered heights are approximate. Neither
    the original DE statistics nor candidate assignments are changed.
    """
    adjusted = table["adjusted_p_value"].to_numpy(dtype=float)
    if np.any(np.isfinite(adjusted) & ((adjusted < 0) | (adjusted > 1))):
        raise ValueError("Adjusted p-values must lie between zero and one.")
    y = np.full(len(table), np.nan)
    positive = np.isfinite(adjusted) & (adjusted > 0)
    y[positive] = -np.log10(adjusted[positive])
    underflow = adjusted == 0
    if underflow.any():
        scores = table["wilcoxon_score"].to_numpy(dtype=float)
        if not np.isfinite(scores[underflow]).all():
            raise ValueError("Cannot recover zero p-values without finite saved Wilcoxon scores.")
        raw_p = table["p_value"].to_numpy(dtype=float)
        log_p = np.zeros(len(table))  # Non-estimable genes contribute p=1 to BH.
        raw_positive = np.isfinite(raw_p) & (raw_p > 0) & (raw_p <= 1)
        log_p[raw_positive] = np.log(raw_p[raw_positive])
        raw_zero = (raw_p == 0) & np.isfinite(scores)
        log_p[raw_zero] = np.log(2.0) + log_ndtr(-np.abs(scores[raw_zero]))
        order = np.argsort(log_p, kind="stable")
        ranked = log_p[order] + np.log(len(table)) - np.log(np.arange(1, len(table)+1))
        adjusted_log = np.minimum.accumulate(ranked[::-1])[::-1]
        log_q = np.empty(len(table))
        log_q[order] = np.minimum(adjusted_log, 0)
        y[underflow] = -log_q[underflow] / np.log(10.0)
    return y, int(underflow.sum())


def plot_volcano(table, out):
    """Replot all genes with a strict-only overlay, without an artificial cap."""
    y, recovered = volcano_y_values(table)
    x = table["log2_fold_change"].to_numpy(dtype=float)
    strict = table["passes_strict"].fillna(False).astype(bool).to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(x[valid], y[valid], c="lightgrey", s=9, alpha=0.6,
               label="All genes", rasterized=True)
    highlight = valid & strict
    ax.scatter(x[highlight], y[highlight], c="firebrick", s=22, alpha=0.9,
               edgecolors="white", linewidths=0.3, label="Strict candidates", rasterized=True)
    ax.axvline(STRICT["min_log2fc"], c="grey", ls="--", lw=0.8)
    ax.axhline(-np.log10(STRICT["max_padj"]), c="grey", ls="--", lw=0.8)
    ax.set(xlabel=f"Log2((mean malignant CP10K + {LOG2FC_PSEUDOCOUNT:g}) / "
                  f"(mean normal ductal CP10K + {LOG2FC_PSEUDOCOUNT:g}))",
           ylabel="-log10(adjusted cell-level p-value)",
           title="Dataset 3: malignant versus normal ductal cells\nExploratory cell-level Wilcoxon (BH-adjusted)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    if recovered:
        fig.text(0.5, -0.015,
                 f"{recovered:,} underflowed p-values approximated from saved Z scores in log space; DE tables unchanged.",
                 ha="center", fontsize=8)
    save_plot(fig, out, "differential_expression_volcano")
    return {"plotted_genes": int(valid.sum()), "strict_candidates": int(highlight.sum()),
            "recovered_underflow_values": recovered, "maximum_y": float(y[valid].max())}


def make_plots(table, top, top_label, known_present, profiles, patient_heatmap, filter_counts, out):
    plot_volcano(table, out)
    if top:
        dotplot(profiles, top, out, "candidate_antigen_dotplot", "Candidate antigens: " + top_label)
        heat = patient_heatmap.reindex(top)
        if heat.shape[1]:
            fig, ax = plt.subplots(figsize=(max(10, heat.shape[1]*0.42), max(4, len(top)*0.3)))
            image = ax.imshow(heat.to_numpy(), aspect="auto", cmap="viridis", vmin=0)
            ax.set_xticks(range(len(heat.columns)), heat.columns, rotation=90)
            ax.set_yticks(range(len(heat)), heat.index)
            ax.set_title("Malignant-cell expression by tumor patient: " + top_label)
            fig.colorbar(image, ax=ax, label="Mean log1p(CP10K)")
            save_plot(fig, out, "candidate_antigens_by_patient")
        else:
            placeholder(out, "candidate_antigens_by_patient", "No identifiable tumor patients.")
    else:
        for name in ["candidate_antigen_dotplot", "candidate_antigens_by_patient"]:
            placeholder(out, name, "No genes pass strict or relaxed screening; see filter_counts.csv.")
    dotplot(profiles, known_present, out, "known_antigen_dotplot", "Previously reported/project-specified genes")
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(filter_counts)), filter_counts.cumulative_pass, color="steelblue")
    ax.set_xticks(range(len(filter_counts)), filter_counts["filter"], rotation=40, ha="right")
    ax.set(ylabel="Genes remaining", title="Strict candidate filtering (cumulative)")
    for i, value in enumerate(filter_counts.cumulative_pass):
        ax.text(i, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    save_plot(fig, out, "candidate_filter_counts")


def analyze(args, notes):
    out = args.output.resolve()
    np.random.seed(RANDOM_SEED)
    config = {"input": str(args.input.resolve()), "annotation_column": ANNOTATION_COLUMN,
              "strict": STRICT, "relaxed": RELAXED, "score_weights": SCORE_WEIGHTS,
              "min_malignant_cells_per_patient": MIN_MALIGNANT_CELLS_PER_PATIENT,
              "patient_detection_pct": PATIENT_DETECTION_PCT, "log2fc_pseudocount": LOG2FC_PSEUDOCOUNT,
              "normalization_target": NORMALIZATION_TARGET, "seed": RANDOM_SEED,
              "malignant_labels": sorted(MALIGNANT_LABELS), "normal_ductal_labels": sorted(NORMAL_DUCTAL_LABELS)}
    (out / "analysis_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    with h5py.File(args.input, "r") as handle:
        if "raw" not in handle or "X" not in handle["raw"]:
            raise ValueError("Expected full-gene log-normalized .raw. Scaled/HVG .X will not be substituted.")
        obs, var = ad.io.read_elem(handle["obs"]), ad.io.read_elem(handle["raw/var"])
        genes = pd.Index(var.index.astype(str), name="gene")
        if not genes.is_unique:
            raise ValueError("Gene symbols in .raw must be unique; resolve duplicates explicitly first.")
        reader = matrix_reader(handle["raw/X"])
        note(f"Input: {args.input.resolve()}\nFull-gene .raw shape: {reader.shape}; .X is not used.", notes)
        layers = list(handle.get("layers", {}))
        note(f"Available layers: {layers}. This dataset-specific script uses log-normalized .raw, not pseudobulk counts.", notes)
        sample_rows = np.linspace(0, len(obs)-1, min(NORMALIZATION_SAMPLE_CELLS, len(obs)), dtype=int)
        sample_range = verify_lognorm(to_csr(reader[sample_rows, :]), "Atlas normalization sample")
        note(f"Normalization sample expm1 row-total range: {sample_range}; expected CP10K.", notes)
        audit, malignant, normal = select_groups(obs, out, notes)
        selected = malignant | normal
        comparison_obs = audit.loc[selected]
        x = to_csr(reader[np.flatnonzero(selected), :])
        # Check all cells used in DE, rather than only trusting the atlas sample.
        for start in range(0, x.shape[0], PROFILE_CHUNK_SIZE):
            verify_lognorm(x[start:start+PROFILE_CHUNK_SIZE], "DE comparison cells")
        m = comparison_obs.analysis_group.eq("Malignant").to_numpy()
        table = pd.DataFrame(index=genes)
        for suffix, mask in [("malignant", m), ("normal_ductal", ~m)]:
            metrics = expression_metrics(x[mask])
            table[f"mean_normalized_expression_{suffix}"] = metrics["mean_normalized_expression"]
            table[f"mean_log1p_expression_{suffix}"] = metrics["mean_log1p_expression"]
            table[f"pct_{suffix}_expressing"] = metrics["pct_expressing"]
        table["log2_fold_change"] = np.log2(
            (table.mean_normalized_expression_malignant + LOG2FC_PSEUDOCOUNT)
            / (table.mean_normalized_expression_normal_ductal + LOG2FC_PSEUDOCOUNT))
        table = table.join(run_de(x, comparison_obs, genes, notes))
        pct, n_expressing, n_eligible, heatmap = summarize_patients(x, comparison_obs, genes, out, notes)
        table["pct_tumor_patients_expressing"] = pct
        table["n_tumor_patients_expressing"] = n_expressing
        table["n_eligible_tumor_patients"] = n_eligible
        table = table.join(annotate_genes(var, genes, args.hgnc.resolve(), args.offline, notes))
        table["passes_strict"], counts = candidate_filters(table, STRICT)
        table["passes_relaxed"], relaxed_counts = candidate_filters(table, RELAXED)
        table["de_method"] = "exploratory_cell_level_wilcoxon_BH"
        table = rank_candidates(table)
        strict = table.loc[table.passes_strict].copy()
        relaxed = table.loc[table.passes_relaxed].copy()
        strict.insert(0, "candidate_rank", np.arange(1, len(strict)+1))
        relaxed.insert(0, "candidate_rank", np.arange(1, len(relaxed)+1))
        table.to_csv(out / "differential_expression_all_genes.csv", index_label="gene")
        strict.to_csv(out / "candidate_antigens_ranked.csv", index_label="gene")
        relaxed.to_csv(out / "candidate_antigens_relaxed.csv", index_label="gene")
        counts.to_csv(out / "filter_counts.csv", index=False)
        relaxed_counts.to_csv(out / "filter_counts_relaxed.csv", index=False)
        known = table.reindex(KNOWN_ANTIGENS).copy()
        known["present_in_matrix"] = known.index.isin(genes)
        known["analysis_note"] = np.where(known.present_in_matrix, "Project-specified/previously reported; not validated here", "Absent from full-gene matrix")
        known.to_csv(out / "known_antigen_analysis.csv", index_label="gene")
        known_present = [gene for gene in KNOWN_ANTIGENS if gene in genes]
        wanted = list(dict.fromkeys(strict.index.tolist() + relaxed.index.tolist() + known_present))
        profiles = profile_cell_types(reader, audit, genes, wanted)
        profiles.to_csv(out / "cell_type_expression.csv", index=False)
        note(f"Strict candidates: {len(strict)}; relaxed candidates: {len(relaxed)} (includes strict passers).", notes)
        note("Strict filters: " + json.dumps(STRICT) + "\nRelaxed filters: " + json.dumps(RELAXED), notes)
        note("Individual/cumulative strict-filter counts:\n" + counts.to_string(index=False), notes)
        if len(strict) < FEW_CANDIDATES:
            note(f"Fewer than {FEW_CANDIDATES} strict candidates. Secondary results are explicitly labeled relaxed; strict thresholds were not changed.", notes)
        top_source, top_label = (strict, "strict") if len(strict) else (relaxed, "relaxed (no strict candidates)")
        top = top_source.head(TOP_GENES_TO_PLOT).index.tolist()
        make_plots(table, top, top_label, known_present, profiles, heatmap, counts, out)
        note("Candidate plots use " + top_label + f" candidates, up to {TOP_GENES_TO_PLOT} genes.", notes)
        note("cell_type_expression.csv covers strict/relaxed candidates and available known genes, across all observed cell-type/condition groups.", notes)
        missing_known = sorted(set(KNOWN_ANTIGENS)-set(known_present))
        note("Known genes absent from matrix: " + (", ".join(missing_known) or "none"), notes)
    if STEP2A_CHECKPOINTS.is_file():
        checkpoints = pd.read_csv(STEP2A_CHECKPOINTS)
        checkpoints["candidate_route"] = "checkpoint_pathway_review"
        checkpoints["interpretation"] = "Predicted RNA interaction; not an antigen nomination or an encoded payload design. Consensus ranks are not adjusted p-values."
        checkpoints.to_csv(out / "step2a_checkpoint_pathway_review.csv", index=False)
        note("Step 2a checkpoint pairs saved separately for pathway review; they do not determine the antigen rankings.", notes)
    note("Priority score is a heuristic combination of normal-ductal specificity, malignant detection, patient coverage, and expression percentile.", notes)
    note(LIMITATIONS, notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--hgnc", type=Path, default=HGNC_CACHE, help="Cached HGNC complete-set TSV")
    parser.add_argument("--offline", action="store_true", help="Require an existing HGNC cache; do not download it")
    parser.add_argument("--volcano-only", action="store_true", help="Replot saved DE without rerunning analysis or changing tables")
    args = parser.parse_args()
    if args.volcano_only:
        saved = args.output / "differential_expression_all_genes.csv"
        if not saved.is_file():
            parser.error(f"Saved DE table not found: {saved}")
        table = pd.read_csv(saved, index_col="gene")
        details = plot_volcano(table, args.output)
        print("Regenerated volcano PNG/PDF only: " + json.dumps(details))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[logging.StreamHandler(),
        logging.FileHandler(args.output / "analysis.log", mode="w", encoding="utf-8")])
    notes = ["Dataset 3 candidate-antigen analysis", "UTC: " + datetime.now(timezone.utc).isoformat()]
    packages = {}
    for package in ["scanpy", "anndata", "numpy", "pandas", "scipy"]:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    notes.append("Package versions: " + json.dumps(packages))
    try:
        analyze(args, notes)
        note("Status: completed. Original H5AD and annotations were not modified.", notes)
    except Exception as exc:
        note("Status: failed. " + str(exc), notes)
        logging.exception("Analysis stopped; no substitute cell population or threshold was used.")
        raise
    finally:
        (args.output / "analysis_summary.txt").write_text("\n\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
