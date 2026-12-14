# NAME: c223_PDAC_step2a_v2.1.py
"""Step 2a v2.1: CellTypist-based groups in dataset 3 tumor tissue.

Run from any working directory. Results: output/step2a_v2.1/dataset_3.
Use --prepare-only to inspect the grouping without running LIANA.
Requires liana, anndata, pandas, numpy, and matplotlib.
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")  # Save figures without opening interactive windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "output" / "dataset_3_immune_celltypist"
    / "dataset_3_immune_celltypist.h5ad"
)
OUTPUT_DIR = PROJECT_ROOT / "output" / "step2a_v2.1" / "dataset_3"
CELL_TYPE_COL = "step2a_cell_type"
SENDER_CELLS = ["Malignant epithelial", "TAM"]
RECEIVER_CELLS = ["CD8 T cell"]
N_PERMS = 1000
MIN_CONFIDENCE = 0.5
MIN_GROUP_CELLS = 5
# Review flags are screening heuristics, not validated cell-exclusion rules.
# Set True for a sensitivity analysis that excludes all flagged candidates.
EXCLUDE_REVIEW_FLAGGED = False

# Exact labels avoid treating CD4 cytotoxic, NK, NKT, MAIT or gamma-delta
# populations as conventional CD8 T cells. Cycling T cells lack a CD8 subtype.
CELLTYPIST_GROUPS = {
    "CD8 T cell": [
        "Tcm/Naive cytotoxic T cells", "Tem/Temra cytotoxic T cells",
        "Tem/Trm cytotoxic T cells", "Trm cytotoxic T cells",
    ],
    # Operational TAM label = CellTypist macrophage prediction in tumor tissue.
    # Tissue-specific reference names are pooled as macrophage-like predictions.
    "TAM": [
        "Macrophages", "Alveolar macrophages", "Intermediate macrophages",
        "Intestinal macrophages", "Kidney-resident macrophages", "Kupffer cells",
        "Hofbauer cells", "Erythrophagocytic macrophages",
    ],
    "Treg": ["Regulatory T cells", "Treg(diff)"],
    "CD4 T cell": [
        "Tcm/Naive helper T cells", "Tem/Effector helper T cells",
        "Tem/Effector helper T cells PD1+", "Follicular helper T cells",
        "Type 1 helper T cells", "Type 17 helper T cells",
        "Memory CD4+ cytotoxic T cells",
    ],
    "Dendritic cell": [
        "DC", "DC1", "DC2", "DC3", "pDC", "Migratory DCs", "Transitional DC", "Cycling DCs",
    ],
    "Dendritic precursor": ["DC precursor", "pDC precursor"],
    "B cell": [
        "B cells", "Age-associated B cells", "Cycling B cells", "Follicular B cells",
        "Germinal center B cells", "Memory B cells", "Naive B cells",
        "Proliferative germinal center B cells", "Transitional B cells",
        "Large pre-B cells", "Small pre-B cells", "Pre-pro-B cells", "Pro-B cells",
    ],
    "Plasma cell": ["Plasma cells", "Plasmablasts"],
    "NK cell": ["NK cells", "CD16+ NK cells", "CD16- NK cells", "Cycling NK cells", "Transitional NK"],
    "Monocyte": ["Monocytes", "Classical monocytes", "Non-classical monocytes", "Cycling monocytes"],
    "Monocyte-macrophage": ["Mono-mac"],
    "gamma-delta T cell": ["gamma-delta T cells", "CRTAM+ gamma-delta T cells", "Cycling gamma-delta T cells"],
    "MAIT cell": ["MAIT cells"],
    "NKT cell": ["NKT cells"],
    "Cycling T cell": ["Cycling T cells"],
}
NONIMMUNE_PREDICTIONS = {
    "Epithelial cells", "Endothelial cells", "Fibroblasts", "Erythrocytes",
    "Early erythroid", "Mid erythroid", "Late erythroid", "Early MK",
    "Megakaryocytes/platelets", "Megakaryocyte precursor",
    "Megakaryocyte-erythroid-mast cell progenitor", "MEMP",
}

# Exact ligand/receptor pairs from the Step 2a example (human gene symbols).
CHECKPOINT_PAIRS = [
    ("CD274", "PDCD1"),       # PD-L1 / PD-1
    ("PDCD1LG2", "PDCD1"),   # PD-L2 / PD-1
    ("LGALS9", "HAVCR2"),    # Galectin-9 / TIM-3
    ("CD80", "CTLA4"),
    ("CD86", "CTLA4"),
    ("PVR", "TIGIT"),
    ("NECTIN2", "TIGIT"),
    ("FGL1", "LAG3"),
    ("HMGB1", "HAVCR2"),
    ("VSIR", "VSIR"),
]
RANK_COLUMNS = ["specificity_rank", "magnitude_rank"]


def assign_analysis_groups(obs):
    """Add reviewable groups while preserving detailed and original labels."""
    audit = obs.copy()
    selected = audit["celltypist_selected"].astype(bool)
    labels = audit["celltypist_label_filtered"].astype(str)
    lookup = {label: group for group, labels_in_group in CELLTYPIST_GROUPS.items()
              for label in labels_in_group}
    # Non-immune groups retain the combined annotation (including the existing
    # malignant/CAF labels); immune candidates use ONLY CellTypist predictions.
    groups = audit["cell_type_immune_refined"].astype(str).copy()
    groups.loc[selected] = labels.loc[selected].map(lookup).fillna(labels.loc[selected])
    # Safe if this helper is used with normal cells outside the main workflow.
    groups.loc[groups.eq("TAM") & ~audit["CONDITION"].astype(str).eq("T")] = "Macrophage"
    audit[CELL_TYPE_COL] = groups
    reasons = pd.Series("", index=audit.index, dtype=object)
    uncertain = selected & (
        labels.isin(["Uncertain", "Not assessed", "Unassigned", "Heterogeneous", "nan"])
        | audit["celltypist_confidence"].isna()
        | audit["celltypist_confidence"].lt(MIN_CONFIDENCE)
    )
    reasons.loc[uncertain] += "uncertain_or_low_confidence;"
    reasons.loc[selected & labels.isin(NONIMMUNE_PREDICTIONS)] += "nonimmune_model_prediction;"
    if EXCLUDE_REVIEW_FLAGGED:
        reasons.loc[selected & audit["celltypist_review_required"].astype(bool)] += "review_flag;"
    audit["step2a_exclusion_reason"] = reasons.str.rstrip(";")
    audit["step2a_included"] = audit["step2a_exclusion_reason"].eq("")
    return audit


def load_tumor_data():
    """Use confident immune groups plus non-immune tumor-sample background."""
    adata = ad.read_h5ad(INPUT_PATH)
    required = [
        "CONDITION", "Patient", "cell_type_original", "cluster_cell_type",
        "cell_type_immune_refined", "celltypist_selected", "celltypist_label_filtered",
        "celltypist_confidence", "celltypist_review_required", "celltypist_review_reason",
    ]
    for column in required:
        if column not in adata.obs:
            raise ValueError(f"Required annotation column is missing: {column}")
    if adata.raw is None:
        raise ValueError("Expected all-gene log-normalized expression in adata.raw.")

    # T = tumor, N = normal in this dataset. Do not pool the normal samples.
    adata = adata[adata.obs["CONDITION"].astype(str).eq("T")].copy()
    if adata.n_obs == 0:
        raise ValueError("No cells have CONDITION == 'T'.")
    audit = assign_analysis_groups(adata.obs)
    group_sizes = audit.loc[audit["step2a_included"], CELL_TYPE_COL].value_counts()
    small = audit["step2a_included"] & audit[CELL_TYPE_COL].isin(group_sizes[group_sizes < MIN_GROUP_CELLS].index)
    audit.loc[small, "step2a_exclusion_reason"] = "fewer_than_5_cells_in_group"
    audit.loc[small, "step2a_included"] = False
    adata.obs[CELL_TYPE_COL] = audit[CELL_TYPE_COL]
    adata = adata[audit["step2a_included"].to_numpy()].copy()
    adata.obs[CELL_TYPE_COL] = (
        adata.obs[CELL_TYPE_COL].astype("category").cat.remove_unused_categories()
    )
    counts = adata.obs[CELL_TYPE_COL].value_counts()
    missing = [label for label in SENDER_CELLS + RECEIVER_CELLS
               if counts.get(label, 0) < MIN_GROUP_CELLS]
    if missing:
        raise ValueError(f"Expected at least 5 tumor-sample cells per group: {missing}")
    return adata, audit


def select_interactions(lr_results):
    """Select sender-to-receiver interactions and exact checkpoint pairs."""
    directed = lr_results.loc[
        lr_results["source"].isin(SENDER_CELLS)
        & lr_results["target"].isin(RECEIVER_CELLS)
    ].copy().sort_values(RANK_COLUMNS)
    pairs = pd.DataFrame(
        CHECKPOINT_PAIRS, columns=["ligand_complex", "receptor_complex"]
    )
    checkpoints = directed.merge(
        pairs, on=["ligand_complex", "receptor_complex"], how="inner"
    ).sort_values(RANK_COLUMNS)
    return directed, checkpoints


def save_dotplot(results, stem, title, top_n=None):
    """Plot only the supplied interaction rows; smaller consensus ranks score higher."""
    plot_data = results.copy()
    plot_data["pair"] = (
        plot_data["ligand_complex"].astype(str) + " -> "
        + plot_data["receptor_complex"].astype(str)
    )
    if top_n is not None:
        top_pairs = plot_data.sort_values(RANK_COLUMNS)["pair"].drop_duplicates().head(top_n)
        plot_data = plot_data.loc[plot_data["pair"].isin(top_pairs)]

    pairs = plot_data["pair"].drop_duplicates().tolist()
    directions = [f"{s} -> {t}" for s in SENDER_CELLS for t in RECEIVER_CELLS]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.35 * len(pairs) + 2)))
    if plot_data.empty:
        ax.text(0.5, 0.5, "No matching interactions passed LIANA's filters.",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    else:
        direction = (
            plot_data["source"].astype(str) + " -> " + plot_data["target"].astype(str)
        )
        colour = -np.log10(plot_data["magnitude_rank"].clip(lower=1e-10, upper=1))
        specificity = -np.log10(plot_data["specificity_rank"].clip(lower=1e-10, upper=1))
        # A fixed transform keeps dot sizes comparable between the two plots.
        sizes = 30 + 35 * specificity
        dots = ax.scatter(direction.map({v: i for i, v in enumerate(directions)}),
                          plot_data["pair"].map({v: i for i, v in enumerate(pairs)}),
                          c=colour, s=sizes, cmap="viridis", vmin=0, vmax=10,
                          edgecolors="grey", linewidths=0.4)
        ax.set_xticks(range(len(directions)), directions, rotation=15, ha="right")
        ax.set_yticks(range(len(pairs)), pairs)
        ax.set_xlim(-0.6, len(directions) - 0.4)
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.set_ylabel("Ligand -> receptor")
        fig.colorbar(dots, ax=ax, label="-log10(magnitude rank)")
        handles = [ax.scatter([], [], s=30 + 35 * score, color="grey", label=str(score))
                   for score in (0, 2, 4)]
        ax.legend(handles=handles, title="-log10(specificity rank)",
                  loc="upper left", bbox_to_anchor=(0, -0.28), ncol=3)
    ax.set_title(title)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT_DIR / f"{stem}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true", help="Save/inspect groups without LIANA inference")
    parser.add_argument("--n-perms", type=int, default=N_PERMS, help="LIANA permutations (default: 1000)")
    args = parser.parse_args()
    if args.n_perms < 1:
        parser.error("--n-perms must be positive")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading: {INPUT_PATH}", flush=True)
    adata, audit = load_tumor_data()
    audit_columns = [
        "CONDITION", "Patient", "cell_type_original", "cluster_cell_type",
        "cell_type_immune_refined", "celltypist_selected", "celltypist_label_filtered",
        "celltypist_confidence", "celltypist_review_required", "celltypist_review_reason",
        CELL_TYPE_COL, "step2a_included", "step2a_exclusion_reason",
    ]
    audit[audit_columns].to_csv(OUTPUT_DIR / "cell_group_assignments.csv", index_label="cell_id")
    audit.groupby([
        "celltypist_selected", "cell_type_immune_refined", "celltypist_label_filtered",
        CELL_TYPE_COL, "step2a_included", "step2a_exclusion_reason",
    ], observed=True, dropna=False).size().rename("n_cells").to_csv(OUTPUT_DIR / "label_group_mapping.csv")
    counts = adata.obs[CELL_TYPE_COL].value_counts().rename_axis(CELL_TYPE_COL)
    counts.to_csv(OUTPUT_DIR / "tumor_cell_type_counts.csv", header=["n_cells"])
    print(f"Tumor cells: {adata.n_obs:,}; genes in .raw: {adata.raw.n_vars:,}")
    print(counts.to_string(), flush=True)
    flagged = int((audit["step2a_included"] & audit["celltypist_selected"]
                   & audit["celltypist_review_required"]).sum())
    print(f"Excluded {len(audit) - adata.n_obs:,} cells; "
          f"included immune cells with review flags: {flagged:,}.", flush=True)
    summary = {
        "status": "prepared", "input": str(INPUT_PATH), "groupby": CELL_TYPE_COL,
        "tumor_cells_before_grouping": len(audit), "included_cells": adata.n_obs,
        "excluded_cells": len(audit) - adata.n_obs,
        "group_counts": {str(k): int(v) for k, v in counts.items()},
        "included_immune_cells_with_review_flags": flagged,
        "exclude_review_flagged": EXCLUDE_REVIEW_FLAGGED,
        "minimum_celltypist_confidence": MIN_CONFIDENCE,
        "minimum_cells_per_group": MIN_GROUP_CELLS,
        "celltypist_mapping": CELLTYPIST_GROUPS,
        "n_perms": args.n_perms, "expr_prop": 0.1, "use_raw": True,
        "notes": "TAM is an operational tumor-sample macrophage group, not proof of polarization. "
                 "Malignant/CAF labels are inherited from the earlier annotation. Other marker review "
                 "flags remain available for review and sensitivity analysis; retained predictions "
                 "are not manually validated. Tumor samples are pooled, not compared at donor level. "
                 "Consensus ranks depend on this grouping/background and are not directly comparable "
                 "to the old run as absolute effect sizes.",
    }

    def save_summary():
        (OUTPUT_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    save_summary()
    if args.prepare_only:
        print(f"Saved grouping audit to: {OUTPUT_DIR}", flush=True)
        return
    try:
        import liana as li
    except ModuleNotFoundError as exc:
        if exc.name == "liana":
            raise SystemExit("Install LIANA in this environment: python -m pip install liana") from exc
        raise

    # .X contains scaled HVGs; .raw contains the all-gene log-normalized matrix.
    # Pool tumor samples, as in the example; this is not a donor-level comparison.
    summary["status"] = "running"
    save_summary()
    try:
        li.mt.rank_aggregate(
            adata,
            groupby=CELL_TYPE_COL,
            resource_name="consensus",
            expr_prop=0.1,
            min_cells=MIN_GROUP_CELLS,
            use_raw=True,
            n_perms=args.n_perms,
            seed=1337,
            verbose=True,
        )
    except Exception as exc:
        summary.update(status="failed", error=str(exc))
        save_summary()
        raise
    lr_results = adata.uns["liana_res"].copy()
    directed, checkpoints = select_interactions(lr_results)
    lr_results.to_csv(OUTPUT_DIR / "liana_results.csv", index=False)
    directed.to_csv(OUTPUT_DIR / "tumor_to_tcell_interactions.csv", index=False)
    checkpoints.to_csv(OUTPUT_DIR / "checkpoint_interactions.csv", index=False)

    print(f"\nDirected interactions: {len(directed):,}; checkpoint matches: {len(checkpoints):,}")
    print("Checkpoint candidates are ranked predictions, not confirmed activity.")
    print("Lower consensus ranks score higher; these ranks are not p-values.")
    if not checkpoints.empty:
        columns = ["source", "target", "ligand_complex", "receptor_complex",
                   "lr_means", "cellphone_pvals", "magnitude_rank", "specificity_rank"]
        print(checkpoints[[c for c in columns if c in checkpoints]].to_string(index=False))
    else:
        print("No exact checkpoint pairs passed the resource/expression filters.")

    save_dotplot(directed, "top_tumor_to_tcell_interactions",
                 "Top tumor-to-CD8 T cell interactions", top_n=20)
    save_dotplot(checkpoints, "checkpoint_interactions", "Checkpoint interaction candidates")
    summary.update(status="completed", liana_rows=len(lr_results),
                   directed_rows=len(directed), checkpoint_rows=len(checkpoints))
    save_summary()
    print(f"\nSaved results and plots to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
