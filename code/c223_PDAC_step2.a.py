# NAME: c223_PDAC_step2.a (1).py
"""Step 2a: rank ligand-receptor interactions in dataset 3 tumor tissue.

Run from any working directory. Results are saved to output/step2a/dataset_3.
Requires liana, anndata, pandas, numpy, and matplotlib.
"""

from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")  # Save figures without opening interactive windows.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "output_v2.4" / "dataset_3" / "dataset_3_annotated.h5ad"
)
OUTPUT_DIR = PROJECT_ROOT / "output" / "step2a" / "dataset_3"
CELL_TYPE_COL = "cluster_cell_type"
SENDER_CELLS = ["Malignant epithelial", "TAM"]
RECEIVER_CELLS = ["CD8 T cell"]
N_PERMS = 1000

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


def load_tumor_data():
    """Keep all annotated cell types from tumor samples as the LIANA background."""
    adata = ad.read_h5ad(INPUT_PATH)
    for column in ("CONDITION", CELL_TYPE_COL):
        if column not in adata.obs:
            raise ValueError(f"Required annotation column is missing: {column}")
    if adata.raw is None:
        raise ValueError("Expected all-gene log-normalized expression in adata.raw.")

    # T = tumor, N = normal in this dataset. Do not pool the normal samples.
    adata = adata[adata.obs["CONDITION"].astype(str).eq("T")].copy()
    if adata.n_obs == 0:
        raise ValueError("No cells have CONDITION == 'T'.")
    adata.obs[CELL_TYPE_COL] = (
        adata.obs[CELL_TYPE_COL].astype("category").cat.remove_unused_categories()
    )
    counts = adata.obs[CELL_TYPE_COL].value_counts()
    missing = [label for label in SENDER_CELLS + RECEIVER_CELLS
               if counts.get(label, 0) < 5]
    if missing:
        raise ValueError(f"Expected at least 5 tumor-sample cells per group: {missing}")
    return adata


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
    try:
        import liana as li
    except ModuleNotFoundError as exc:
        if exc.name == "liana":
            raise SystemExit("Install LIANA in this environment: python -m pip install liana") from exc
        raise

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Reading: {INPUT_PATH}", flush=True)
    adata = load_tumor_data()
    counts = adata.obs[CELL_TYPE_COL].value_counts().rename_axis(CELL_TYPE_COL)
    counts.to_csv(OUTPUT_DIR / "tumor_cell_type_counts.csv", header=["n_cells"])
    print(f"Tumor cells: {adata.n_obs:,}; genes in .raw: {adata.raw.n_vars:,}")
    print(counts.to_string(), flush=True)

    # .X contains scaled HVGs; .raw contains the all-gene log-normalized matrix.
    # Pool tumor samples, as in the example; this is not a donor-level comparison.
    li.mt.rank_aggregate(
        adata,
        groupby=CELL_TYPE_COL,
        resource_name="consensus",
        expr_prop=0.1,
        use_raw=True,
        n_perms=N_PERMS,
        seed=1337,
        verbose=True,
    )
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
    print(f"\nSaved results and plots to: {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
