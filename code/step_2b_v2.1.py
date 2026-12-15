"""Step 2b v2.1: CellTypist-defined CD8 signature and SigCom LINCS search.

Run: python "code/step_2b_v2.1.py"
Use --skip-search to generate only the signature, or --search-only to query
the saved gene lists without repeating DE. --prepare-only prepares the saved
lists for review without any network calls. Paths are relative to this project.
Results: output/step2b_v2.1/dataset_3. The original script/results are untouched.
SigCom search files go in its sigcom_lincs subfolder; prior L1000CDS2 files stay.
The normal reference is small; this does not identify suppressed states.

API documentation: https://maayanlab.cloud/sigcom-lincs/static/tutorial/ldp3/LDP3Tutorial.html
"""

import argparse
import hashlib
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
SEARCH_OUTPUT_DIR = OUTPUT_DIR / "sigcom_lincs"
METADATA_API = "https://maayanlab.cloud/sigcom-lincs/metadata-api"
API_URL = "https://maayanlab.cloud/sigcom-lincs/data-api/api/v1/enrich/ranktwosided"
SIGCOM_DATABASE = "l1000_cp"
SIGCOM_LIBRARY = "54198d6e-fe17-5ef8-91ac-02b425761653"
SEARCH_LIMIT = 50  # SigCom returns up to this many results per direction.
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

    payload = build_search_input(up["gene"].tolist(), down["gene"].tolist())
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



def build_search_input(up_genes, down_genes):
    """Keep the selected directions; SigCom does not need three genes per list."""
    def clean(genes):
        return list(dict.fromkeys(g.strip().upper() for g in genes if g.strip()))
    up, down = clean(up_genes), clean(down_genes)
    if not up or not down:
        raise ValueError("The two-sided SigCom search requires a nonempty up and down list.")
    overlap = set(up).intersection(down)
    if overlap:
        raise ValueError("Genes cannot be in both directions: " + ", ".join(sorted(overlap)))
    return {"service": "SigCom LINCS", "database": SIGCOM_DATABASE,
            "search_type": "reversal", "up_genes": up, "down_genes": down}


def load_saved_signature():
    lists = []
    for filename in ("up_genes.txt", "down_genes.txt"):
        path = OUTPUT_DIR / filename
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run this script with --skip-search first.")
        lists.append(path.read_text(encoding="utf-8-sig").splitlines())
    return build_search_input(*lists)


def save_search_json(filename, value):
    (SEARCH_OUTPUT_DIR / filename).write_text(
        json.dumps(value, indent=2, allow_nan=False), encoding="utf-8"
    )


def prepare_search(payload, source_summary):
    SEARCH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    save_search_json("input_signature.json", payload)
    summary = {key: source_summary[key] for key in
               ("input", "comparison", "cells", "patients", "notes") if key in source_summary}
    summary.update(
        service="SigCom LINCS", api_url=API_URL, database=SIGCOM_DATABASE,
        up_genes=len(payload["up_genes"]), down_genes=len(payload["down_genes"]),
        signature_sha256=hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(),
        search_status="ready_not_submitted", search_request_submitted=False,
        search_note="Two-sided rank search of L1000 chemical perturbations. Only reversing chemical "
                    "signatures are retained. Score = -z-sum; higher is stronger reversal, not efficacy "
                    "or statistical significance. No saved user_input entry is created on SigCom.",
    )
    save_search_json("search_summary.json", summary)
    return summary


def post_search_json(session, url, payload, stem):
    response = session.post(url, json=payload, timeout=(15, 90))
    (SEARCH_OUTPUT_DIR / f"{stem}_response.txt").write_text(response.text, encoding="utf-8")
    response.raise_for_status()
    data = response.json()
    save_search_json(f"{stem}_response.json", data)
    if isinstance(data, dict) and (data.get("err") or data.get("error")):
        raise ValueError(f"SigCom returned an error: {data.get('err') or data.get('error')}")
    return data


def map_sigcom_genes(session, payload):
    genes = payload["up_genes"] + payload["down_genes"]
    query = {"filter": {"where": {"meta.symbol": {"inq": genes}},
                        "fields": ["id", "meta.symbol"], "limit": max(100, 2 * len(genes))}}
    entities = post_search_json(session, METADATA_API + "/entities/find", query, "gene_mapping")
    if not isinstance(entities, list):
        raise ValueError("SigCom gene mapping did not return a list of entities.")
    lookup = {}
    for entity in entities:
        symbol = entity.get("meta", {}).get("symbol", "").upper()
        uid = entity.get("id")
        if symbol and uid:
            if symbol in lookup and lookup[symbol] != uid:
                raise ValueError(f"Ambiguous SigCom gene mapping for {symbol}; review gene_mapping_response.json.")
            lookup[symbol] = uid
    rows = [{"direction": direction, "gene": gene, "sigcom_id": lookup.get(gene, ""),
             "mapped": gene in lookup}
            for direction in ("up", "down") for gene in payload[f"{direction}_genes"]]
    pd.DataFrame(rows).to_csv(SEARCH_OUTPUT_DIR / "gene_mapping.csv", index=False)
    mapped = {direction: list(dict.fromkeys(lookup[g] for g in payload[f"{direction}_genes"] if g in lookup))
              for direction in ("up", "down")}
    if not mapped["up"] or not mapped["down"]:
        raise ValueError("No mapped genes remain in one direction; review gene_mapping.csv.")
    if set(mapped["up"]).intersection(mapped["down"]):
        raise ValueError("Opposite-direction gene symbols mapped to the same SigCom ID.")
    missing = [gene for gene in genes if gene not in lookup]
    if missing:
        print("Genes not mapped by SigCom: " + ", ".join(missing), flush=True)
    return mapped, missing


def parse_compounds(response_data, metadata):
    rows = response_data.get("results") if isinstance(response_data, dict) else None
    if not isinstance(rows, list) or not isinstance(metadata, list):
        raise ValueError("SigCom results and signature metadata must be lists.")
    by_id = {item["id"]: item for item in metadata}
    columns = ["api_rank", "pert_desc", "pert_id", "pubchem_id", "sig_id", "cmap_id",
               "score", "z_sum", "z_up", "z_down", "p_up", "p_down", "fdr_up", "fdr_down",
               "cell_id", "pert_dose", "pert_time", "pert_type", "compound_key"]
    hits = []
    for row in rows:
        if row.get("type") != "reversers":
            continue
        z_sum = float(row["z-sum"])
        if not np.isfinite(z_sum) or z_sum >= 0:
            raise ValueError("A SigCom reverser has a nonnegative/nonfinite z-sum; review the raw response.")
        uid = row["uuid"]
        if uid not in by_id:
            raise ValueError(f"Missing metadata for returned signature {uid}.")
        record = by_id[uid]
        meta = record.get("meta", {})
        if record.get("library") != SIGCOM_LIBRARY or str(meta.get("pert_type", "")).casefold() not in {"chemical", "cp", "trt_cp"}:
            continue
        name = meta.get("pert_name")
        if not name:
            raise ValueError(f"Missing compound name for {uid}.")
        pubchem = meta.get("pubchem_id")
        key = f"pubchem:{pubchem}" if pubchem not in (None, "") else "name:" + name.casefold()
        hits.append({
            "api_rank": row.get("rank"), "pert_desc": name, "pert_id": meta.get("pert_id", ""),
            "pubchem_id": pubchem, "sig_id": uid, "cmap_id": meta.get("cmap_id", ""),
            "score": -z_sum, "z_sum": z_sum, "z_up": row.get("z-up"), "z_down": row.get("z-down"),
            "p_up": row.get("p-up"), "p_down": row.get("p-down"),
            "fdr_up": row.get("fdr-up"), "fdr_down": row.get("fdr-down"),
            "cell_id": meta.get("cell_line", ""), "pert_dose": meta.get("pert_dose", ""),
            "pert_time": meta.get("pert_time", ""), "pert_type": meta["pert_type"], "compound_key": key,
        })
    # Keep the API's score signs unchanged in z_* columns; current responses
    # already align z-down for reversal. Never flip it a second time.
    hits = pd.DataFrame(hits, columns=columns).sort_values("score", ascending=False, kind="stable")
    hits.insert(0, "reversal_rank", np.arange(1, len(hits) + 1))
    best = hits.drop_duplicates("compound_key").copy()
    best.insert(0, "compound_rank", np.arange(1, len(best) + 1))
    return hits, best


def plot_compounds(best):
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * min(len(best), 20) + 2)))
    if best.empty:
        ax.text(0.5, 0.5, "No reversing chemical signatures were returned.", ha="center", va="center")
        ax.set_axis_off()
    else:
        top = best.head(20).iloc[::-1]
        ax.barh(range(len(top)), top["score"], color="teal")
        ax.set_yticks(range(len(top)), top["pert_desc"])
        ax.set_xlabel("SigCom LINCS reversal score (-z-sum; higher = stronger match)")
    ax.set_title("Top reversing compounds: best returned signature per compound")
    for extension in ("png", "pdf"):
        fig.savefig(SEARCH_OUTPUT_DIR / f"top_reversing_compounds.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def search_compounds(payload, source_summary):
    summary = prepare_search(payload, source_summary)
    print(f"Searching SigCom LINCS with {summary['up_genes']} up / {summary['down_genes']} down genes.", flush=True)
    try:
        with requests.Session() as session:
            summary["search_stage"] = "gene_mapping"
            mapped, missing = map_sigcom_genes(session, payload)
            summary.update(mapped_up_genes=len(mapped["up"]), mapped_down_genes=len(mapped["down"]), unmapped_genes=missing)
            query = {"database": SIGCOM_DATABASE, "up_entities": mapped["up"],
                     "down_entities": mapped["down"], "signatures": [], "limit": SEARCH_LIMIT}
            save_search_json("query_payload.json", query)
            summary.update(search_status="running", search_stage="rank_search", search_request_submitted=True)
            save_search_json("search_summary.json", summary)
            data = post_search_json(session, API_URL, query, "compound")
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                raise ValueError("SigCom did not return a results list; inspect compound_response.json.")
            ids = list(dict.fromkeys(row["uuid"] for row in data["results"] if row.get("type") == "reversers"))
            summary["search_stage"] = "signature_metadata"
            metadata = []
            if ids:
                query = {"filter": {"where": {"id": {"inq": ids}}, "limit": len(ids)}}
                metadata = post_search_json(session, METADATA_API + "/signatures/find", query, "signature_metadata")
            hits, best = parse_compounds(data, metadata)
            hits.to_csv(SEARCH_OUTPUT_DIR / "compound_signatures.csv", index=False)
            best.to_csv(SEARCH_OUTPUT_DIR / "reversing_compounds.csv", index=False)
            plot_compounds(best)
    except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError) as exc:
        summary.update(search_status="failed", search_error=str(exc))
        save_search_json("search_summary.json", summary)
        raise SystemExit(
            f"SigCom search failed: {exc}\nSaved genes and DE results are unchanged.\n"
            'Retry with: python "code/step_2b_v2.1.py" --search-only'
        ) from exc
    summary.update(search_status="completed" if len(hits) else "completed_no_hits", search_stage="finished",
                   returned_api_rows=len(data["results"]), returned_signatures=len(hits), distinct_compounds=len(best))
    save_search_json("search_summary.json", summary)
    print(f"Returned {len(hits)} reversing chemical signatures representing {len(best)} compound labels.")
    if not best.empty:
        print(best[["compound_rank", "pert_desc", "score", "cell_id", "sig_id"]].head(10).to_string(index=False))
    print(f"SigCom search outputs: {SEARCH_OUTPUT_DIR}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--skip-search", action="store_true", help="Generate gene lists and plots without submitting them.")
    options.add_argument("--search-only", action="store_true", help="Search SigCom using saved gene lists without repeating DE.")
    options.add_argument("--prepare-only", action="store_true", help="Prepare saved lists for SigCom without DE or network requests.")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.search_only or args.prepare_only:
        try:
            payload = load_saved_signature()
        except ValueError as exc:
            parser.error(str(exc))
        path = OUTPUT_DIR / "run_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    else:
        payload, summary = generate_signature()
    if args.skip_search or args.prepare_only:
        prepare_search(payload, summary)
        if args.skip_search:
            summary["search_status"] = "skipped_by_request"
            save_json("run_summary.json", summary)
        print(f"Prepared SigCom input without submitting: {SEARCH_OUTPUT_DIR / 'input_signature.json'}", flush=True)
    else:
        search_compounds(payload, summary)
    print(f"Saved Step 2b v2.1 outputs to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
