"""Simplified scBubbleTree for annotated .h5ad files (pure-Python re-implementation).

Per file:  k-means (K bubbles) on the first N_PCS Harmony PCs
           -> Ward tree on the bubble centroids
           -> one figure: tree | cell-type fractions | patient fractions |
              marker expression (adata.raw) | QC means | marker scores
           -> <stem>_scBubbleTree.png, <stem>_bubble_summary.csv, <stem>_cell_to_bubble.csv
Plus one combined all_datasets_bubble_summary.csv.

Usage:  python cs223_bubbletree_simple.py                 (uses INPUT_FILES)
        python cs223_bubbletree_simple.py a.h5ad b.h5ad   (explicit files)

Step 3 hook: add one more DataFrame (rows = bubble id, columns = compounds) to `tables`
in run(); it is drawn as a heatmap and added to the summary CSV automatically.
"""
import gc
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans

# ----------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "bubbletree"

INPUT_FILES = [
    "processed_data/dataset_3_annotated.h5ad",
    "processed_data/human_cell_landscape_at single_cell_level_annotated.h5ad",
    "processed_data/Pancreas_Automatic_cell_type_annotated.h5ad",
]

# Keys are file stems. "extra" = optional obs columns drawn as additional fraction panels.
# Titles must match what each file really contains (checked from the cell counts:
# 10,602 cells / 3 donors = HCL pancreas subset; 110,713 cells / 20 groups = pancreas atlas).
CFG = {
    "dataset_3_annotated": dict(
        title="PDAC (dataset_3)", celltype="cluster_cell_type", patient="Patient",
        extra=["CONDITION"]),
    "human_cell_landscape_at single_cell_level_annotated": dict(
        title="Human Cell Landscape, pancreas subset", celltype="cluster_cell_type", patient="donor_id"),
    "Pancreas_Automatic_cell_type_annotated": dict(
        title="Pancreas atlas, harmonized (islet)", celltype="cluster_cell_type", patient="donor_id",
        extra=["Dataset"]),
}

K = 25                       # number of bubbles
N_PCS = 30
GENES = ["MUC1", "GPC1", "EPCAM", "KRT19", "CD274", "PDCD1", "FOXP3", "CD8A"]
QC_COLS = ["n_genes_by_counts", "pct_counts_mt", "doublet_score"]
SCORE_COLS = ["score_CD8 T", "score_Pan T", "score_Treg",
              "score_Fibroblast_CAF", "score_Macrophage_TAM", "score_Dendritic"]
GREY_LABELS = {"Unassigned", "Uncertain"}
PATIENT_MIN_FRACTION = 0.05  # a patient "contributes" to a bubble if >= 5 % of it


# ----------------------------------------------------------------------------- helpers
def palette(categories):
    """{category: colour}; 'Unassigned'/'Uncertain' are grey."""
    cats = [str(c) for c in categories]
    named = [c for c in cats if c not in GREY_LABELS]
    n = len(named)
    if n <= 20:
        cmap = plt.get_cmap("tab20")
        shade_order = list(range(0, 20, 2)) + list(range(1, 20, 2))   # dark shades first
        colors = [cmap(shade_order[i]) for i in range(n)]
    else:
        cmap = plt.get_cmap("nipy_spectral")
        colors = [cmap(0.05 + 0.9 * i / (n - 1)) for i in range(n)]
    pal = dict(zip(named, colors))
    pal.update({c: "#b0b0b0" for c in cats if c in GREY_LABELS})
    return pal


def draw_tiles(ax, frac, title, annotate_max=16, scale_to_data=False):
    """Tile plot (as in the scBubbleTree paper): bubble x category,
    colour and printed number = % of the bubble's cells (blue 0 -> red 100)."""
    v = frac.to_numpy(float) * 100
    vmax = max(5, float(np.ceil(v.max() / 5) * 5)) if scale_to_data else 100   # many small tiles: stretch the scale
    im = ax.imshow(v, aspect="auto", cmap="RdYlBu_r", vmin=0, vmax=vmax, interpolation="nearest")
    if frac.shape[1] <= annotate_max:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                txt = f"{v[i, j]:.0f}" if v[i, j] in (0, 100) else f"{v[i, j]:.1f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=5)
    ax.set_xticks(range(frac.shape[1]))
    ax.set_xticklabels(frac.columns, rotation=90, fontsize=7 if frac.shape[1] <= 20 else 5)
    ax.set_title(title, fontsize=9, pad=16)
    cb = plt.colorbar(im, cax=ax.inset_axes([0.1, 1.01, 0.8, 0.012]), orientation="horizontal")
    cb.set_ticks([0, vmax / 2, vmax])
    cb.ax.tick_params(labelsize=5)
    cb.ax.xaxis.set_ticks_position("top")
    ax.tick_params(left=False, labelleft=False)


def draw_heat(ax, df, title):
    """Heatmap, colour = column min-max, printed number = raw value."""
    v = df.to_numpy(float)
    lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
    scaled = (v - lo) / np.where(hi - lo == 0, 1, hi - lo)
    ax.imshow(scaled, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    if len(df) <= 40:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if not np.isnan(v[i, j]):
                    ax.text(j, i, f"{v[i, j]:.2f}" if abs(v[i, j]) < 100 else f"{v[i, j]:.0f}", ha="center", va="center", fontsize=5,
                            color="white" if scaled[i, j] < 0.6 else "black")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels([str(c).replace("score_", "") for c in df.columns], rotation=90, fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.tick_params(left=False, labelleft=False)


# ----------------------------------------------------------------------------- one file
def run(path):
    stem = path.stem
    cfg = CFG.get(stem)
    if cfg is None:
        print(f"[warn] {stem} not in CFG; using defaults")
        cfg = dict(title=stem, celltype="cluster_cell_type", patient="Patient")
    print(f"\n=== {stem} ===", flush=True)

    adata = sc.read_h5ad(path)
    obs = adata.obs
    for col in (cfg["celltype"], cfg["patient"]):
        if col not in obs.columns:
            raise ValueError(f"obs column '{col}' missing. Available: {list(obs.columns)}")
    if obs[cfg["patient"]].nunique() > 200:
        raise ValueError(f"'{cfg['patient']}' has {obs[cfg['patient']].nunique()} values (cell IDs?)")
    cell_type = obs[cfg["celltype"]].astype(str).to_numpy()
    patient = obs[cfg["patient"]].astype(str).to_numpy()

    # 1. bubbles: k-means on the Harmony embedding, tree on the centroids
    key = "X_pca_harmony" if "X_pca_harmony" in adata.obsm else "X_pca"
    emb = np.asarray(adata.obsm[key])[:, :N_PCS]
    print(f"  {adata.n_obs} cells, embedding {key} {emb.shape}, k={K}", flush=True)
    labels = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(emb)
    centroids = np.vstack([emb[labels == b].mean(axis=0) for b in range(K)])
    tree = dendrogram(linkage(centroids, method="ward"), no_plot=True)
    order = tree["leaves"]                      # bubble ids, top to bottom

    # 2. per-bubble tables
    idx = range(K)
    ct = pd.crosstab(labels, cell_type).reindex(idx, fill_value=0)
    pt = pd.crosstab(labels, patient).reindex(idx, fill_value=0)
    pt = pt[pt.sum().sort_values(ascending=False).index]
    extras = {}
    for col in cfg.get("extra", []):
        if col in obs.columns:
            e = pd.crosstab(labels, obs[col].astype(str).to_numpy()).reindex(idx, fill_value=0)
            extras[col] = e.div(e.sum(axis=1), axis=0)
        else:
            print(f"  [info] extra column '{col}' not in obs; skipped")
    counts = ct.sum(axis=1)
    ct_frac, pt_frac = ct.div(counts, axis=0), pt.div(counts, axis=0)
    majority, purity = ct.idxmax(axis=1), ct_frac.max(axis=1)

    tables, pct_expr = {}, None
    genes = [g for g in GENES if adata.raw is not None and g in adata.raw.var_names]
    if genes:
        x = adata.raw[:, genes].X
        x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
        tables["Mean log-norm expression (raw)"] = pd.DataFrame(x, columns=genes).groupby(labels).mean()
        pct_expr = (pd.DataFrame(x > 0, columns=genes).groupby(labels).mean() * 100).reindex(idx)
    print(f"  markers found: {genes}; missing: {[g for g in GENES if g not in genes]}")
    for name, cols in (("Mean QC", QC_COLS), ("Mean marker score", SCORE_COLS)):
        have = [c for c in cols if c in obs.columns]
        if have:
            tables[name] = obs[have].astype(float).reset_index(drop=True).groupby(labels).mean()
        print(f"  {name}: using {have}; missing {[c for c in cols if c not in have]}")
    tables = {n: t.reindex(idx) for n, t in tables.items()}
    # Step 3: tables["Predicted compound efficacy"] = <DataFrame, rows = bubble id>

    # leaf labels as in the guidance: ID (count, percent of dataset), e.g. "3 (0.6K, 15.1%)"
    p = counts / counts.sum()
    short_k = lambda n: f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "K"
    lab_short = {b: f"{b} ({short_k(counts[b])}, {100 * p[b]:.1f}%)" for b in idx}
    lab_long = {b: f"{b} ({counts[b]}, {100 * p[b]:.1f}%)" for b in idx}

    # 3. figure (all panels share the y axis = leaf order)
    pal_ct = palette(ct_frac.columns)
    ncols = ([3, max(1.8, 0.28 * ct_frac.shape[1]), max(1.8, min(3.5, 0.16 * pt_frac.shape[1]))]
             + [max(1.3, 0.35 * f.shape[1]) for f in extras.values()]
             + [max(1.0, 0.3 * t.shape[1]) for t in tables.values()])
    fig, axes = plt.subplots(1, len(ncols), sharey=True, gridspec_kw=dict(width_ratios=ncols, wspace=0.08),
                             figsize=(sum(ncols) * 1.15 + 4, max(7, 0.3 * K + 3)))
    ax_tree = axes[0]
    dmax = max(max(d) for d in tree["dcoord"])
    for ic, dc in zip(tree["icoord"], tree["dcoord"]):
        ax_tree.plot(dc, (np.array(ic) - 5) / 10, color="black", lw=0.8)
    n_ord = counts.loc[order].to_numpy()
    diam = lambda n: 5 + 17 * n / n_ord.max()        # bubble radius grows linearly with cell count
    ax_tree.scatter(np.zeros(K), range(K), s=diam(n_ord) ** 2, zorder=3, clip_on=False,
                    c=[pal_ct[majority[b]] for b in order], edgecolors="black", linewidths=0.8)
    for i, b in enumerate(order):
        ax_tree.text(-0.13 * dmax, i, lab_long[b], va="center", fontsize=7)
    ax_tree.set_xlim(dmax * 1.03, -0.6 * dmax)
    ax_tree.set_ylim(K - 0.5, -0.5)
    ax_tree.set_title("Bubble tree\n(radius ~ #cells)", fontsize=9, pad=16)
    ax_tree.set_xlabel("Ward distance (centroids)", fontsize=8)
    for s in ("top", "right", "left"):
        ax_tree.spines[s].set_visible(False)
    ax_tree.tick_params(left=False, labelleft=False, labelsize=7)

    draw_tiles(axes[1], ct_frac.loc[order], "Composition [%]\ncell type")
    draw_tiles(axes[2], pt_frac.loc[order], f"Composition [%]\npatient ({pt_frac.shape[1]})",
               scale_to_data=True)
    for ax, (col, frac) in zip(axes[3:3 + len(extras)], extras.items()):
        draw_tiles(ax, frac.loc[order], f"Composition [%]\n{col}")
    for ax, (name, t) in zip(axes[3 + len(extras):], tables.items()):
        draw_heat(ax, t.loc[order], name)

    fig.suptitle(f"scBubbleTree - {cfg['title']} (k={K}, {adata.n_obs} cells)", fontsize=13)
    fig.legend(handles=[Patch(color=c, label=n) for n, c in pal_ct.items()], loc="center right",
               fontsize=7, title="cell type", frameon=False)
    refs = [float(f"{n_ord.max() * f:.2g}") for f in (0.25, 0.5, 1)]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="black",
                               markersize=diam(r), label=f"{int(r)}") for r in refs],
               title="Cells", loc="lower left", ncol=3, bbox_to_anchor=(0.02, 0.005),
               frameon=False, fontsize=7, labelspacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.80, top=0.88, bottom=0.24)

    # 4. outputs
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}_scBubbleTree.png", dpi=150)
    pos = {b: i for i, b in enumerate(order)}
    summary = pd.DataFrame({
        "dataset": stem, "bubble_id": list(idx), "n_cells": counts.to_numpy(),
        "p": p.round(4).to_numpy(), "pct": (100 * p).round(1).to_numpy(),
        "lab_short": [lab_short[b] for b in idx], "lab_long": [lab_long[b] for b in idx],
        "majority_cell_type": majority.to_numpy(), "purity": purity.to_numpy(),
        "n_patients_ge5pct": (pt_frac >= PATIENT_MIN_FRACTION).sum(axis=1).to_numpy(),
        "leaf_position": [pos[b] for b in idx]})
    for t in tables.values():
        for c in t.columns:
            summary[f"mean_{c}"] = t[c].to_numpy()
    if pct_expr is not None:                      # share of cells expressing each marker (density proxy)
        for g in genes:
            summary[f"pct_expressing_{g}"] = pct_expr[g].to_numpy()
    summary.to_csv(OUT_DIR / f"{stem}_bubble_summary.csv", index=False)
    pd.DataFrame({"barcode": adata.obs_names, "bubble": labels, "cell_type": cell_type,
                  "patient": patient}).to_csv(OUT_DIR / f"{stem}_cell_to_bubble.csv", index=False)
    print(f"  saved outputs to {OUT_DIR}", flush=True)
    return summary


def main():
    files = [Path(p) for p in sys.argv[1:]] or [ROOT / p for p in INPUT_FILES]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        sys.exit(f"Missing input files: {missing}")
    summaries = []
    for f in files:
        try:
            summaries.append(run(f))
        except Exception:                      # one bad file must not stop the others
            print(f"[ERROR] {f.name}")
            traceback.print_exc()
        finally:
            plt.close("all")
            gc.collect()
    if summaries:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat(summaries, ignore_index=True).to_csv(OUT_DIR / "all_datasets_bubble_summary.csv", index=False)


if __name__ == "__main__":
    main()
