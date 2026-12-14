"""Step 2b v2.1: CellTypist-defined CD8 signature and compound reversal search.

Run: python "code/step_2b_v2.1.py"
Use --skip-search to generate only the signature, or --search-only to retry
the saved API request. Paths are resolved relative to this project.
Results: output/step2b_v2.1/dataset_3. The original script/results are untouched.
The normal reference is small; this does not identify suppressed states.

API documentation: https://maayanlab.cloud/L1000CDS2/help/
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scanpy as sc
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "output" / "dataset_3_immune_celltypist"
    / "dataset_3_immune_celltypist.h5ad"
)
OUTPUT_DIR = PROJECT_ROOT / "output" / "step2b_v2.1" / "dataset_3"
API_URL = "https://maayanlab.cloud/L1000CDS2/query"
CELL_TYPE = "CD8 T cell"
CELL_TYPE_COL = "step2b_cell_type"
# Same explicit receiver mapping as Step 2a v2.1; no CD4 cytotoxic, NK,
# NKT, MAIT, gamma-delta or unspecified cycling T cells are added to CD8.
CD8_CELLTYPIST_LABELS = [
    "Tcm/Naive cytotoxic T cells", "Tem/Temra cytotoxic T cells",
    "Tem/Trm cytotoxic T cells", "Trm cytotoxic T cells",
]
MIN_CONFIDENCE = 0.5
EXCLUDE_REVIEW_FLAGGED = False  # Same default as Step 2a v2.1; flags are heuristics.
MIN_EXPRESSING_CELLS = 3
# Add one CP10K unit to each arithmetic group mean, rather than the tiny
# epsilon used by Scanpy's approximate fold change when a group mean is zero.
FOLD_CHANGE_PSEUDOCOUNT = 1.0
MAX_GENES_PER_DIRECTION = 150
MAX_ADJUSTED_P = 0.05
MIN_ABS_LOG2FC = 0.5
MIN_EXPRESSED_FRACTION = 0.1
EXCLUDE_MT_RIBOSOMAL = True
NOTES = (
    "Exploratory cell-level Wilcoxon comparison of tumor-associated versus "
    "normal-associated CD8-compatible CellTypist subtypes; these labels do not "
    "establish suppression. Cells from the same patient are not "
    "independent biological replicates. This is not a donor-level differential "
    "expression test. The small normal group and existing cell annotations "
    "limit interpretation. Asymptotic Wilcoxon p-values can also be unreliable "
    "for sparse genes with such a small normal reference. Gene filtering and "
    "fold-change stabilization do not solve donor effects or contamination. "
    "Review-flagged cells remain included by default. The signature captures tumor-associated changes, "
    "not exclusively immunosuppression. Reversing-compound hits are computational "
    "candidates from cell-line experiments, not evidence of efficacy in PDAC."
)


def save_json(filename, value):
    (OUTPUT_DIR / filename).write_text(
        json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_figure(fig, stem):
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT_DIR / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def select_cd8_population(obs):
    """Select the same confident CellTypist CD8 subtypes in BOTH conditions."""
    audit = obs.copy()
    compatible = (
        audit["celltypist_selected"].astype(bool)
        & audit["celltypist_label_filtered"].astype(str).isin(CD8_CELLTYPIST_LABELS)
    )
    reasons = pd.Series("", index=audit.index, dtype=object)
    reasons.loc[~compatible] += "not_a_selected_CD8_subtype;"
    reasons.loc[compatible & (
        audit["celltypist_confidence"].isna()
        | audit["celltypist_confidence"].lt(MIN_CONFIDENCE)
    )] += "low_confidence;"
    reasons.loc[~audit["CONDITION"].astype(str).isin(["T", "N"])] += "unsupported_condition;"
    if EXCLUDE_REVIEW_FLAGGED:
        reasons.loc[compatible & audit["celltypist_review_required"].astype(bool)] += "review_flag;"
    audit["step2b_exclusion_reason"] = reasons.str.rstrip(";")
    audit["step2b_included"] = audit["step2b_exclusion_reason"].eq("")
    audit[CELL_TYPE_COL] = np.where(audit["step2b_included"], CELL_TYPE, "Not selected")
    return audit


def gene_statistics(x, conditions, gene_names):
    """Expression support and arithmetic CP10K means from natural-log input."""
    conditions = np.asarray(conditions)
    stats = pd.DataFrame({"gene": np.asarray(gene_names)})
    for condition in ("T", "N"):
        values = x[conditions == condition]
        if values.shape[0] == 0:
            raise ValueError(f"No cells in condition {condition}.")
        detected = np.asarray((values > 0).sum(axis=0)).ravel()
        stats[f"n_expressed_{condition}"] = detected
        stats[f"fraction_expressed_{condition}"] = detected / values.shape[0]
        linear = values.copy()
        if sparse.issparse(linear):
            linear.data = np.expm1(linear.data)
        else:
            linear = np.expm1(linear)
        stats[f"mean_CP10K_{condition}"] = np.asarray(linear.mean(axis=0)).ravel()
    # A gene must have both >=10% prevalence AND >=3 expressing cells in
    # at least one condition. This is a screening rule, not validation.
    stats["tested"] = (
        (stats["fraction_expressed_T"].ge(MIN_EXPRESSED_FRACTION)
         & stats["n_expressed_T"].ge(MIN_EXPRESSING_CELLS))
        | (stats["fraction_expressed_N"].ge(MIN_EXPRESSED_FRACTION)
           & stats["n_expressed_N"].ge(MIN_EXPRESSING_CELLS))
    )
    stats["log2_fold_change"] = np.log2(
        (stats["mean_CP10K_T"] + FOLD_CHANGE_PSEUDOCOUNT)
        / (stats["mean_CP10K_N"] + FOLD_CHANGE_PSEUDOCOUNT)
    )
    return stats


def generate_signature():
    print(f"Reading: {INPUT_PATH}", flush=True)
    adata = ad.read_h5ad(INPUT_PATH)
    required = [
        "CONDITION", "Patient", "cell_type_original", "cluster_cell_type",
        "cell_type_immune_refined", "celltypist_selected", "celltypist_label_filtered",
        "celltypist_confidence", "celltypist_review_required", "celltypist_review_reason",
    ]
    missing = [column for column in required if column not in adata.obs]
    if missing or adata.raw is None:
        raise ValueError(f"Missing columns: {missing}; all-gene .raw expression is required.")
    audit = select_cd8_population(adata.obs)
    audit_columns = required + [CELL_TYPE_COL, "step2b_included", "step2b_exclusion_reason"]
    audit[audit_columns].to_csv(OUTPUT_DIR / "cd8_selection_audit.csv", index_label="cell_id")
    audit.loc[audit["step2b_included"], audit_columns].to_csv(OUTPUT_DIR / "selected_cells.csv", index_label="cell_id")
    cells = adata[audit["step2b_included"].to_numpy()].copy()
    cells.obs[CELL_TYPE_COL] = CELL_TYPE
    del adata
    cells.obs["CONDITION"] = cells.obs["CONDITION"].astype("category").cat.remove_unused_categories()
    counts = cells.obs["CONDITION"].value_counts()
    if any(counts.get(condition, 0) < 5 for condition in ("T", "N")):
        raise ValueError("At least five CD8 T cells are required in both conditions.")
    if not cells.raw.var_names.is_unique:
        raise ValueError("Gene symbols in .raw must be unique.")

    counts.rename_axis("CONDITION").to_csv(
        OUTPUT_DIR / "cell_counts_by_condition.csv", header=["n_cells"]
    )
    donor_counts = (
        cells.obs.groupby(["CONDITION", "Patient"], observed=True)
        .size().rename("n_cells").reset_index()
    )
    donor_counts.to_csv(OUTPUT_DIR / "cell_counts_by_patient.csv", index=False)
    print(f"{CELL_TYPE}: tumor={counts['T']:,}, normal={counts['N']:,}", flush=True)
    if counts["N"] < 20:
        print(f"Small normal reference ({counts['N']} cells): treat the signature as exploratory.", flush=True)
    print(NOTES, flush=True)
    print("Calculating differential expression using log-normalized .raw...", flush=True)

    stats = gene_statistics(cells.raw.X, cells.obs["CONDITION"].astype(str), cells.raw.var_names)
    stats.to_csv(OUTPUT_DIR / "gene_filter_audit.csv", index=False)
    tested = stats["tested"].to_numpy()
    if not tested.any():
        raise ValueError("No genes passed the expression-support filter.")
    # A fresh object ensures all tested genes come from .raw, never scaled HVGs.
    # Filtering genes does not re-normalize the expression matrix.
    expression = ad.AnnData(
        X=cells.raw.X[:, tested].copy(), obs=cells.obs[["CONDITION", "Patient"]].copy(),
        var=cells.raw.var.iloc[np.flatnonzero(tested)].copy(), uns={"log1p": {"base": None}},
    )
    sc.tl.rank_genes_groups(
        expression,
        groupby="CONDITION",
        groups=["T"],
        reference="N",
        method="wilcoxon",
        tie_correct=True,
        corr_method="benjamini-hochberg",
        use_raw=False,
        n_genes=expression.n_vars,
        pts=True,
    )
    de = sc.get.rank_genes_groups_df(expression, group="T").rename(
        columns={"names": "gene", "logfoldchanges": "scanpy_approx_log2_fold_change"}
    )
    de = de.merge(stats, on="gene", how="left", validate="one_to_one")
    de["gene"] = de["gene"].astype(str).str.upper()
    eligible = (
        np.isfinite(de["log2_fold_change"])
        & de["pvals_adj"].lt(MAX_ADJUSTED_P)
        & de["log2_fold_change"].abs().ge(MIN_ABS_LOG2FC)
        & de[["fraction_expressed_T", "fraction_expressed_N"]].max(axis=1).ge(MIN_EXPRESSED_FRACTION)
    )
    if EXCLUDE_MT_RIBOSOMAL:
        eligible &= ~de["gene"].str.startswith(("MT-", "RPS", "RPL"))
    de["passes_signature_filters"] = eligible
    selected = de.loc[eligible].sort_values("pvals_adj", kind="stable").drop_duplicates("gene")
    up = selected.loc[selected["log2_fold_change"].gt(0)].head(MAX_GENES_PER_DIRECTION)
    down = selected.loc[selected["log2_fold_change"].lt(0)].head(MAX_GENES_PER_DIRECTION)
    de["selected_direction"] = ""
    de.loc[up.index, "selected_direction"] = "up"
    de.loc[down.index, "selected_direction"] = "down"
    de.to_csv(OUTPUT_DIR / "differential_expression.csv", index=False)
    up.to_csv(OUTPUT_DIR / "upregulated_genes.csv", index=False)
    down.to_csv(OUTPUT_DIR / "downregulated_genes.csv", index=False)
    for filename, frame in (("up_genes.txt", up), ("down_genes.txt", down)):
        (OUTPUT_DIR / filename).write_text("".join(frame["gene"] + "\n"), encoding="utf-8")

    payload = {
        "data": {"upGenes": up["gene"].tolist(), "dnGenes": down["gene"].tolist()},
        "config": {
            "aggravate": False,
            "searchMethod": "geneSet",
            "share": False,
            "combination": False,
            "db-version": "latest",
        },
    }
    save_json("query_payload.json", payload)
    summary = {
        "input": str(INPUT_PATH.relative_to(PROJECT_ROOT)),
        "cell_type": CELL_TYPE,
        "celltypist_subtypes": CD8_CELLTYPIST_LABELS,
        "minimum_celltypist_confidence": MIN_CONFIDENCE,
        "exclude_review_flagged": EXCLUDE_REVIEW_FLAGGED,
        "included_review_flagged_cells": int(cells.obs["celltypist_review_required"].sum()),
        "comparison": "T versus N (positive fold change means higher in T)",
        "expression": "All-gene log-normalized .raw; no scaling or re-normalization",
        "method": "Cell-level Wilcoxon with tie correction; Benjamini-Hochberg across expression-filtered genes",
        "fold_change": "log2((arithmetic mean CP10K in T + 1)/(arithmetic mean CP10K in N + 1)); Scanpy approximation saved separately",
        "cells": {str(k): int(v) for k, v in counts.items()},
        "patients": {str(k): int(v) for k, v in donor_counts.groupby("CONDITION", observed=True)["Patient"].nunique().items()},
        "genes_tested": len(de),
        "genes_available_in_raw": cells.raw.n_vars,
        "filters": {
            "adjusted_p_less_than": MAX_ADJUSTED_P,
            "minimum_absolute_log2_fold_change": MIN_ABS_LOG2FC,
            "minimum_expression_fraction_in_either_condition": MIN_EXPRESSED_FRACTION,
            "minimum_expressing_cells_in_same_condition": MIN_EXPRESSING_CELLS,
            "mean_CP10K_fold_change_pseudocount": FOLD_CHANGE_PSEUDOCOUNT,
            "exclude_mitochondrial_and_ribosomal": EXCLUDE_MT_RIBOSOMAL,
            "maximum_genes_per_direction": MAX_GENES_PER_DIRECTION,
            "selection_order": "Adjusted p-value ascending",
        },
        "up_genes": len(up),
        "down_genes": len(down),
        "notes": NOTES,
        "api_url": API_URL,
        "search_status": "not_started",
    }
    save_json("run_summary.json", summary)
    plot_signature(de)
    print(f"Saved signature: {len(up)} up genes, {len(down)} down genes.", flush=True)
    return payload, summary


def plot_signature(de):
    fig, ax = plt.subplots(figsize=(9, 6))
    y = -np.log10(de["pvals_adj"].clip(lower=1e-300))
    for direction, colour, label in (("", "lightgrey", "Not selected"),
                                      ("up", "firebrick", "Selected up in tumor"),
                                      ("down", "royalblue", "Selected down in tumor")):
        mask = de["selected_direction"].eq(direction)
        ax.scatter(de.loc[mask, "log2_fold_change"], y[mask], s=10,
                   color=colour, alpha=0.65, label=label, rasterized=True)
    ax.axhline(-np.log10(MAX_ADJUSTED_P), linestyle="--", color="grey", linewidth=0.8)
    for value in (-MIN_ABS_LOG2FC, MIN_ABS_LOG2FC):
        ax.axvline(value, linestyle="--", color="grey", linewidth=0.8)
    ax.set(xlabel="Log2 fold change of mean CP10K (tumor / normal; pseudocount = 1)",
           ylabel="-log10(adjusted cell-level p-value)",
           title=f"{CELL_TYPE}: tumor versus normal (exploratory)")
    ax.legend(frameon=False)
    save_figure(fig, "differential_expression_volcano")


def parse_compounds(response_data):
    if isinstance(response_data, dict) and response_data.get("err"):
        raise ValueError(f"L1000CDS2 rejected the signature: {response_data['err']}")
    rows = response_data.get("topMeta")
    if not isinstance(rows, list):
        raise ValueError("API response did not contain a topMeta results list; inspect compound_response.json.")
    columns = ["api_rank", "pert_desc", "pert_id", "sig_id", "score", "cell_id"]
    if not rows:
        empty = pd.DataFrame(columns=columns)
        return empty, empty.copy()
    hits = pd.json_normalize(rows)
    if not {"pert_desc", "sig_id", "score"}.issubset(hits.columns):
        raise ValueError("API results are missing compound names, signature IDs, or scores.")
    hits.insert(0, "api_rank", np.arange(1, len(hits) + 1))
    hits["score"] = pd.to_numeric(hits["score"], errors="raise")
    if not np.isfinite(hits["score"]).all():
        raise ValueError("API returned non-finite compound scores.")
    hits = hits.sort_values("score", ascending=False, kind="stable")
    # Keep distinct experimental signatures, but one best hit per compound
    # in the summary. This deduplication is limited to the returned results.
    compound_id = hits["pert_id"].fillna("") if "pert_id" in hits else pd.Series("", index=hits.index)
    compound_id = compound_id.where(compound_id.ne(""), hits["pert_desc"])
    best = hits.loc[~compound_id.duplicated()].copy()
    best.insert(0, "compound_rank", np.arange(1, len(best) + 1))
    return hits, best


def search_compounds(payload, summary):
    # Service validation confirmed that gene-set searches need >=3 up genes.
    # Stop before a futile request; never pad a signature with unselected genes.
    if len(payload["data"]["upGenes"]) < 3:
        summary.update(
            search_status="blocked_insufficient_up_genes",
            search_error="L1000CDS2 gene-set search requires at least 3 up-regulated genes; "
                         f"the saved signature has {len(payload['data']['upGenes'])}.",
        )
        summary.pop("search_note", None)
        save_json("run_summary.json", summary)
        raise SystemExit(summary["search_error"] + " Review the signature before resubmitting.")
    if not payload["data"]["upGenes"] or not payload["data"]["dnGenes"]:
        summary["search_status"] = "skipped_empty_gene_list"
        save_json("run_summary.json", summary)
        raise SystemExit("One gene list is empty after filtering; saved DE results need review before querying.")
    summary["search_status"] = "running"
    summary.pop("search_note", None)
    save_json("run_summary.json", summary)
    print(f"Searching reversing compounds: {API_URL}", flush=True)
    try:
        response = requests.post(API_URL, json=payload, timeout=(15, 90))
        summary["http_status"] = response.status_code
        (OUTPUT_DIR / "api_response.txt").write_text(response.text, encoding="utf-8")
        response.raise_for_status()
        data = response.json()
        save_json("compound_response.json", data)
        hits, best = parse_compounds(data)
        hits.to_csv(OUTPUT_DIR / "compound_signatures.csv", index=False)
        best.to_csv(OUTPUT_DIR / "reversing_compounds.csv", index=False)
    except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
        summary.update(search_status="failed", search_error=str(exc))
        save_json("run_summary.json", summary)
        raise SystemExit(
            f"Compound search failed: {exc}\nGene lists are saved in {OUTPUT_DIR}.\n"
            'Retry with: python "code/step_2b_v2.1.py" --search-only'
        ) from exc
    summary.update(search_status="completed" if len(hits) else "completed_no_hits",
                   returned_signatures=len(hits), distinct_compounds=len(best))
    save_json("run_summary.json", summary)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * min(len(best), 20) + 2)))
    if best.empty:
        ax.text(0.5, 0.5, "The API returned no compound hits.", ha="center", va="center")
        ax.set_axis_off()
    else:
        top = best.head(20).iloc[::-1]
        ax.barh(range(len(top)), top["score"], color="teal")
        ax.set_yticks(range(len(top)), top["pert_desc"])
        ax.set_xlabel("L1000CDS2 reversal overlap score (higher = stronger match)")
    ax.set_title("Top reversing compounds: best returned signature per compound")
    save_figure(fig, "top_reversing_compounds")
    print(f"Returned {len(hits)} signatures representing {len(best)} compounds.")
    if not best.empty:
        print(best[[c for c in ("compound_rank", "pert_desc", "score", "cell_id", "sig_id")
                    if c in best]].head(10).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--skip-search", action="store_true", help="Generate gene lists and plots without submitting them.")
    options.add_argument("--search-only", action="store_true", help="Retry the saved request without repeating differential expression.")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.search_only:
        payload = json.loads((OUTPUT_DIR / "query_payload.json").read_text(encoding="utf-8"))
        summary = json.loads((OUTPUT_DIR / "run_summary.json").read_text(encoding="utf-8"))
        summary.pop("search_error", None)
    else:
        payload, summary = generate_signature()
    if args.skip_search:
        summary["search_status"] = "skipped_by_request"
        save_json("run_summary.json", summary)
    else:
        search_compounds(payload, summary)
    print(f"Saved Step 2b v2.1 outputs to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
