"""Step 2b: dataset 3 CD8 T-cell signature and reversing-compound search.

Run: python "code/step 2b.py"
Use --skip-search to generate only the signature, or --search-only to retry
the saved API request. Paths are resolved relative to this project.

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "output_v2.4" / "dataset_3" / "dataset_3_annotated.h5ad"
OUTPUT_DIR = PROJECT_ROOT / "output" / "step2b" / "dataset_3"
API_URL = "https://maayanlab.cloud/L1000CDS2/query"
CELL_TYPE = "CD8 T cell"
CELL_TYPE_COL = "cluster_cell_type"
MAX_GENES_PER_DIRECTION = 150
MAX_ADJUSTED_P = 0.05
MIN_ABS_LOG2FC = 0.5
MIN_EXPRESSED_FRACTION = 0.1
EXCLUDE_MT_RIBOSOMAL = True
NOTES = (
    "Exploratory cell-level Wilcoxon comparison of tumor-associated versus "
    "normal-associated CD8 T cells; cells from the same patient are not "
    "independent biological replicates. This is not a donor-level differential "
    "expression test. The small normal group and existing cell annotations "
    "limit interpretation. The signature captures tumor-associated changes, "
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


def generate_signature():
    print(f"Reading: {INPUT_PATH}", flush=True)
    adata = ad.read_h5ad(INPUT_PATH)
    required = [CELL_TYPE_COL, "CONDITION", "Patient"]
    missing = [column for column in required if column not in adata.obs]
    if missing or adata.raw is None:
        raise ValueError(f"Missing columns: {missing}; all-gene .raw expression is required.")
    keep = (
        adata.obs[CELL_TYPE_COL].astype(str).eq(CELL_TYPE)
        & adata.obs["CONDITION"].astype(str).isin(["T", "N"])
    )
    cells = adata[keep].copy()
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
    print(NOTES, flush=True)
    print("Calculating differential expression using log-normalized .raw...", flush=True)

    sc.tl.rank_genes_groups(
        cells,
        groupby="CONDITION",
        groups=["T"],
        reference="N",
        method="wilcoxon",
        tie_correct=True,
        corr_method="benjamini-hochberg",
        use_raw=True,
        n_genes=cells.raw.n_vars,
        pts=True,
    )
    de = sc.get.rank_genes_groups_df(cells, group="T").rename(
        columns={"names": "gene", "logfoldchanges": "log2_fold_change"}
    )
    # With an explicit N reference, pts contains separate T and N columns.
    fractions = cells.uns["rank_genes_groups"]["pts"]
    de["fraction_expressed_T"] = de["gene"].map(fractions["T"])
    de["fraction_expressed_N"] = de["gene"].map(fractions["N"])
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
        "comparison": "T versus N (positive fold change means higher in T)",
        "expression": "All-gene log-normalized .raw; no scaling or re-normalization",
        "method": "Cell-level Wilcoxon with tie correction; Benjamini-Hochberg adjustment",
        "cells": {str(k): int(v) for k, v in counts.items()},
        "patients": {str(k): int(v) for k, v in donor_counts.groupby("CONDITION", observed=True)["Patient"].nunique().items()},
        "genes_tested": len(de),
        "filters": {
            "adjusted_p_less_than": MAX_ADJUSTED_P,
            "minimum_absolute_log2_fold_change": MIN_ABS_LOG2FC,
            "minimum_expression_fraction_in_either_condition": MIN_EXPRESSED_FRACTION,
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
    ax.set(xlabel="Scanpy approximate log2 fold change (tumor / normal)",
           ylabel="-log10(adjusted cell-level p-value)",
           title=f"{CELL_TYPE}: tumor versus normal (exploratory)")
    ax.legend(frameon=False)
    save_figure(fig, "differential_expression_volcano")


def parse_compounds(response_data):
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
    if not payload["data"]["upGenes"] or not payload["data"]["dnGenes"]:
        summary["search_status"] = "skipped_empty_gene_list"
        save_json("run_summary.json", summary)
        raise SystemExit("One gene list is empty after filtering; saved DE results need review before querying.")
    summary["search_status"] = "running"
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
            'Retry with: python "code/step 2b.py" --search-only'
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
    print(f"Saved Step 2b outputs to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
