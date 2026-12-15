"""Simplified scBubbleTree for annotated .h5ad files.

Per file:  cluster cells (k-means, Leiden or Louvain) on the first N_PCS Harmony PCs
           -> number bubbles by size (0 = largest) -> Ward tree on the bubble centroids
           -> one figure, all tracks row-aligned with the leaves:
              tree + bubbles | cell-type, patient and condition composition |
              mean marker expression | marker density distributions | [optional layers]
           -> <stem>_scBubbleTree.png, <stem>_bubble_summary.csv, <stem>_cell_to_bubble.csv

Bubble radius is proportional to cell count. Leaf label: ID (count, % of dataset).
There are no QC or marker-score panels. Anything extra is passed in explicitly through `layers` (heatmap panels) and/or
`node_color` (colours the tree bubbles themselves), see "Layer hook" below.

Usage:  python bubbletree_simple.py            (uses INPUT_FILES)
        python bubbletree_simple.py a.h5ad     (explicit files)

Layer hook (later steps)
------------------------
run(path, layers=..., node_color=...) accepts:

  layers     {"panel title": DataFrame}   rows = bubble id (0..K-1), columns = variables
             e.g. {"Target antigens": expression_layer(adata, labels, ["MUC1", "GPC1"]),
                   "Predicted efficacy": efficacy_df}          # columns = compounds
  node_color ("label", Series)            index = bubble id; colours the tree nodes
             e.g. ("Predicted efficacy: drugA", efficacy_df["drugA"])

Because bubble ids come from k-means inside run(), the cleanest way to feed data in
is a callback: pass `layer_fn(adata, labels) -> (layers, node_color)` and it is called
once the bubbles exist. See LAYER_FN below.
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans

# ----------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "output" / "bubbletree_v4"

INPUT_FILES = [
    "processed_data/dataset_3_immune_celltypist.h5ad",
]

CFG = {
    "dataset_3_immune_celltypist": dict(
        title="PDAC (dataset_3)", celltype="cell_type_immune_refined", patient="Patient",
        extra=["CONDITION"]),      # further categorical obs columns to show as composition tiles
}

CLUSTER_METHOD = "kmeans"    
K = 25                       
LABEL_STYLE = "long"         # "long": 3 (590, 15.1%)   "short": 3 (0.6K, 15.1%)
MAX_DIAM = 18                # diameter (points) of the largest bubble
GENES = ["FXYD3", "C19orf33", "MUC1", "GPC1", "TSPAN1", "LYZ", "C15orf48", "GPRC5A", "FXYD5", "LCN2",
         "S100P", "TMC5", "CRIP1", "NQO1", "CTSE", "TFF1", "CEACAM6", "GPX2", "TFF3", "TFF2", "CLDN18"]
# DENSITY_GENES = ["MUC1", "GPC1", "LYZ", "S100P", "TFF1"]   # genes for violin distribution plot
N_PCS = 30
GREY_LABELS = {"Unassigned", "Uncertain"}
PATIENT_MIN_FRACTION = 0.05  # a patient "contributes" to a bubble if >= 5 % of it

# True for cell type panel
SHOW_CELLTYPE_PANEL = True
# True for patient composition and abundance
SHOW_PATIENT_PANEL = False

# Optional: set to a function (adata, labels) -> (layers, node_color) to add data at a later step.
# Example (target antigens only):
#   LAYER_FN = lambda adata, labels: ({"Target antigens": expression_layer(adata, labels, ["MUC1", "GPC1"])}, None)
LAYER_FN = None

# CellTypist labels are pooled into these groups; labels not listed keep their own name.
CELLTYPIST_GROUPS = {
    "CD8 T cell": [
        "Tcm/Naive cytotoxic T cells", "Tem/Temra cytotoxic T cells",
        "Tem/Trm cytotoxic T cells", "Trm cytotoxic T cells",
    ],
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
    "Ductal cell": ["Ductal cell type 1", "Ductal cell type 2", "Epithelial cells"],
    "Fibroblast": ["Fibroblast cell", "Fibroblasts"],
    "Endothelial cell": ["Endothelial cell", "Endothelial cells"],
    "Rare lymphoid": ["ETP", "Early lymphoid/T lymphoid", "Double-positive thymocytes", "ILC", "ILC3"],
    "Other myeloid": ["MNP", "Mast cells", "Myelocytes", "Megakaryocyte precursor"],
    "Plasma cell": ["Plasma cells", "Plasmablasts"],
    "NK cell": ["NK cells", "CD16+ NK cells", "CD16- NK cells", "Cycling NK cells", "Transitional NK"],
    "Monocyte": ["Monocytes", "Classical monocytes", "Non-classical monocytes", "Cycling monocytes"],
    "Monocyte-macrophage": ["Mono-mac"],
    "gamma-delta T cell": ["gamma-delta T cells", "CRTAM+ gamma-delta T cells", "Cycling gamma-delta T cells"],
    "MAIT cell": ["MAIT cells"],
    "NKT cell": ["NKT cells"],
    "Cycling T cell": ["Cycling T cells"],
}
LABEL_TO_GROUP = {label: group for group, labels in CELLTYPIST_GROUPS.items() for label in labels}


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
        colors = [cmap(0.05 + 0.9 * i / max(n - 1, 1)) for i in range(n)]
    pal = dict(zip(named, colors))
    pal.update({c: "#b0b0b0" for c in cats if c in GREY_LABELS})
    return pal


def draw_tiles(ax, frac, title, annotate_max=30, scale_to_data=False):
    """Tile plot: bubble x category, colour and number = % of the bubble's cells."""
    v = frac.to_numpy(float) * 100
    vmax = max(5, float(np.ceil(v.max() / 5) * 5)) if scale_to_data else 100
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
    """Layer panel: colour = column min-max, printed number = raw value."""
    v = df.to_numpy(float)
    lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
    scaled = (v - lo) / np.where(hi - lo == 0, 1, hi - lo)
    ax.imshow(scaled, aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    if len(df) <= 40:
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                if not np.isnan(v[i, j]):
                    ax.text(j, i, f"{v[i, j]:.2f}" if abs(v[i, j]) < 100 else f"{v[i, j]:.0f}",
                            ha="center", va="center", fontsize=5,
                            color="white" if scaled[i, j] < 0.6 else "black")
    ax.set_xticks(range(df.shape[1]))
    ax.set_xticklabels([str(c) for c in df.columns], rotation=90, fontsize=7)
    ax.set_title(title, fontsize=9)
    ax.tick_params(left=False, labelleft=False)


def get_expression(adata, genes):
    """cells x genes DataFrame of log-normalised expression (adata.raw if present, else adata.X).
    If the matrix holds integer counts it is normalised here (1e4 per cell, then log1p)."""
    src = adata.raw if adata.raw is not None else adata
    present = [g for g in genes if g in src.var_names]
    if missing := [g for g in genes if g not in present]:
        print(f"  [warn] genes not found: {missing}")
    if not present:
        return pd.DataFrame(index=range(adata.n_obs))
    x = src[:, present].X
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    x = x.astype(float)
    head = src[:200].X
    head = head.toarray() if hasattr(head, "toarray") else np.asarray(head)
    if head.min() >= 0 and np.allclose(head, np.round(head)):
        print("  [info] expression looks like raw counts; applying 1e4 normalisation + log1p")
        total = np.asarray(src.X.sum(axis=1)).ravel()
        x = np.log1p(x * (1e4 / np.maximum(total, 1))[:, None])
    return pd.DataFrame(x, columns=present)


def expression_layer(adata, labels, genes, stat="mean"):
    """Per-bubble expression for `genes` (rows = bubble id). stat: 'mean' or 'pct' (% cells > 0)."""
    df = get_expression(adata, genes)
    out = df.groupby(labels).mean() if stat == "mean" else (df > 0).groupby(labels).mean() * 100
    return out.reindex(range(int(labels.max()) + 1))


def draw_density(ax, values, labels, order, gene, bins=30):
    """One violin-like histogram of per-cell expression for every bubble, on a shared x axis."""
    edges = np.linspace(0, max(values.max(), 1e-9), bins + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    for i, b in enumerate(order):
        h = np.histogram(values[labels == b], edges)[0].astype(float)
        h = np.convolve(h, [0.25, 0.5, 0.25], mode="same")
        h *= 0.45 / max(h.max(), 1e-9)          # every row has the same peak height
        ax.fill_between(mid, i - h, i + h, color="#4c72b0", lw=0.4)
    ax.set_title(gene, fontsize=9)
    ax.set_xlim(edges[0], edges[-1])
    ax.tick_params(left=False, labelleft=False, labelsize=6)


# ----------------------------------------------------------------------------- engine
def build_bubbles(emb, method=None):
    """Cluster cells into bubbles, then build a Ward tree on the bubble centroids.
    This is the only function to swap out if bubbles/tree later come from R scBubbletree:
    it must return (labels, tree) with labels = cluster id per cell (0 = largest) and
    tree = a scipy dendrogram dict (keys 'leaves', 'icoord', 'dcoord')."""
    method = method or CLUSTER_METHOD
    if method == "kmeans":
        raw = KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(emb)
    elif method in ("leiden", "louvain"):
        tmp = sc.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(emb))]))
        tmp.obsm["X_emb"] = emb
        sc.pp.neighbors(tmp, use_rep="X_emb")
        if method == "leiden":
            sc.tl.leiden(tmp, resolution=RESOLUTION, flavor="igraph", n_iterations=2, directed=False)
        else:
            sc.tl.louvain(tmp, flavor="igraph", directed=False)
        raw = tmp.obs[method].astype(int).to_numpy()
    else:
        raise ValueError(f"unknown CLUSTER_METHOD '{method}'")
    # renumber by size: 0 = most cells
    by_size = pd.Series(raw).value_counts().index
    labels = pd.Series(raw).map({old: new for new, old in enumerate(by_size)}).to_numpy()
    centroids = np.vstack([emb[labels == b].mean(axis=0) for b in range(len(by_size))])
    tree = dendrogram(linkage(centroids, method="ward"), no_plot=True)
    return labels, tree


def leaf_labels(counts):
    """(short, long) labels per bubble, e.g. '3 (0.6K, 15.1%)' and '3 (590, 15.1%)'."""
    pct = 100 * counts / counts.sum()
    short_k = lambda n: f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "K"
    short = {b: f"{b} ({short_k(n)}, {pct[b]:.1f}%)" for b, n in counts.items()}
    long = {b: f"{b} ({n}, {pct[b]:.1f}%)" for b, n in counts.items()}
    return short, long


# ----------------------------------------------------------------------------- plotting
def plot_bubbletree(tree, counts, majority, compositions, expr, labels, layers, node_color, title):
    k = len(counts)
    order = tree["leaves"]                                  # bubble ids, top to bottom
    short, long = leaf_labels(counts)
    lab = short if LABEL_STYLE == "short" else long
    ct_frac = compositions["cell type group"]

    # panels: (kind, data, title, stretch colour scale to data)
    totals = compositions["patient"].mul(counts, axis=0).sum().round().astype(int)    # cells per patient
    panels = []
    for name, df in compositions.items():
        if name == "cell type group" and not SHOW_CELLTYPE_PANEL:
            continue
        if name in ("patient", "share of each patient") and not SHOW_PATIENT_PANEL:
            continue
        ttl = f"Composition [%]\n{name} ({df.shape[1]}); rows sum to 100"
        if name == "share of each patient":
            df = df.rename(columns=lambda c: f"{c} (n={totals[c]})")
            ttl = "Patient cell density [%]\n% of each patient's cells; columns sum to 100"
        panels.append(("tiles", df, ttl, name != "cell type group"))
    if expr.shape[1]:
        panels.append(("heat", expr.groupby(labels).mean(),
                       "Mean log-norm expression (colour scaled per gene)", None))
    # panel for distribution plot
    # panels += [("density", expr[g].to_numpy(), g, None) for g in DENSITY_GENES if g in expr.columns]
    for name, df in (layers or {}).items():
        panels.append(("heat", df, name, None))

    widths = [3]
    for kind, df, _, _ in panels:
        if kind == "tiles":
            widths.append(max(2.4, (0.28 if df.shape[1] <= 30 else 0.18) * df.shape[1]))
        elif kind == "heat":
            widths.append(max(1.0, 0.3 * df.shape[1]))
        else:
            widths.append(0.9)
    fig, axes = plt.subplots(1, len(widths), sharey=True, squeeze=False,
                             gridspec_kw=dict(width_ratios=widths, wspace=0.08),
                             figsize=(sum(widths) * 1.15 + 4, max(7, 0.3 * k + 3)))
    axes = axes[0]

    # tree + bubbles
    ax = axes[0]
    dmax = max(max(d) for d in tree["dcoord"])
    for ic, dc in zip(tree["icoord"], tree["dcoord"]):
        ax.plot(dc, (np.array(ic) - 5) / 10, color="black", lw=0.8)
    n_ord = counts.loc[order].to_numpy()
    diam = lambda n: MAX_DIAM * n / n_ord.max()             # radius proportional to cell count

    if node_color is not None:
        cname, cvals = node_color
        cvals = cvals.reindex(order).astype(float)
        norm = Normalize(cvals.min(), cvals.max())
        face = plt.get_cmap("viridis")(norm(cvals.to_numpy()))
        sm = ScalarMappable(norm=norm, cmap="viridis")
    else:
        pal_ct = palette(ct_frac.columns)
        face = [pal_ct[majority[b]] for b in order]
    ax.scatter(np.zeros(k), range(k), s=diam(n_ord) ** 2, zorder=3, clip_on=False,
               c=face, edgecolors="black", linewidths=0.8)
    for i, b in enumerate(order):
        ax.text(-0.13 * dmax, i, lab[b], va="center", fontsize=7)
    ax.set_xlim(dmax * 1.03, -0.6 * dmax)
    ax.set_ylim(k - 0.5, -0.5)
    ax.set_title("Bubble tree\n(radius proportional to #cells)", fontsize=9, pad=16)
    ax.set_xlabel("Ward distance (centroids)", fontsize=8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False, labelleft=False, labelsize=7)

    for ax, (kind, df, ttl, scale) in zip(axes[1:], panels):
        if kind == "tiles":
            draw_tiles(ax, df.loc[order], ttl, scale_to_data=scale)
        elif kind == "heat":
            draw_heat(ax, df.loc[order], ttl)
        else:
            draw_density(ax, df, labels, order, ttl)

    fig_w, fig_h = fig.get_size_inches()
    fig.suptitle(title, fontsize=13, y=1 - 0.15 / fig_h)
    if node_color is not None:                              # colourbar for node colour
        cax = fig.add_axes([1 - 1.9 / fig_w, 0.55, 0.15 / fig_w, 0.25])
        fig.colorbar(sm, cax=cax).set_label(cname, fontsize=8)
        cax.tick_params(labelsize=7)
    else:                                                   # legend for majority cell type
        fig.legend(handles=[Patch(color=c, label=n) for n, c in pal_ct.items()],
                   loc="center right", fontsize=7, title="majority cell type", frameon=False)
    refs = [float(f"{n_ord.max() * f:.2g}") for f in (0.25, 0.5, 1)]
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="black",
                               markersize=diam(r), label=f"{int(r)}") for r in refs],
               title="Cells", loc="lower left", ncol=3, bbox_to_anchor=(0.02, 0.005),
               frameon=False, fontsize=7, labelspacing=1.5)
    fig.subplots_adjust(left=0.01, right=1 - 2.4 / fig_w, top=1 - 1.5 / fig_h, bottom=1.9 / fig_h)
    return fig


# ----------------------------------------------------------------------------- one file
def run(path, layers=None, node_color=None, layer_fn=None):
    """layers / node_color: see module docstring. layer_fn(adata, labels) -> (layers, node_color)
    is called after bubbles are built and takes precedence over the static arguments if it
    returns non-None values."""
    layer_fn = layer_fn or LAYER_FN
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
    fine_type = obs[cfg["celltype"]].astype(str)
    cell_group = fine_type.map(LABEL_TO_GROUP).fillna(fine_type).to_numpy()
    patient = obs[cfg["patient"]].astype(str).to_numpy()

    # 1. bubbles + tree
    key = "X_pca_harmony" if "X_pca_harmony" in adata.obsm else "X_pca"
    emb = np.asarray(adata.obsm[key])[:, :N_PCS]
    print(f"  {adata.n_obs} cells, embedding {key} {emb.shape}, clustering: {CLUSTER_METHOD}", flush=True)
    labels, tree = build_bubbles(emb)

    # 2. per-bubble composition and marker expression
    n_bubbles = int(labels.max()) + 1
    idx = range(n_bubbles)
    columns = {"cell type group": cell_group, "patient": patient}
    for col in cfg.get("extra", []):
        if col in obs.columns:
            columns[col] = obs[col].astype(str).to_numpy()
        else:
            print(f"  [info] extra column '{col}' not in obs; skipped")
    compositions = {}
    for name, values in columns.items():
        tab = pd.crosstab(labels, values).reindex(idx, fill_value=0)
        if name == "patient":
            tab = tab[tab.sum().sort_values(ascending=False).index]
        compositions[name] = tab.div(tab.sum(axis=1), axis=0)          # rows sum to 100 %
        if name == "patient":                                          # columns sum to 100 %
            compositions["share of each patient"] = tab.div(tab.sum(axis=0), axis=1)
    counts = pd.Series(labels).value_counts().reindex(idx)
    ct_frac, pt_frac = compositions["cell type group"], compositions["patient"]
    majority, purity = ct_frac.idxmax(axis=1), ct_frac.max(axis=1)
    expr = get_expression(adata, GENES)

    # 3. optional layers (empty by default)
    if layer_fn is not None:
        fn_layers, fn_node = layer_fn(adata, labels)
        layers = fn_layers if fn_layers is not None else layers
        node_color = fn_node if fn_node is not None else node_color
    layers = {n: d.reindex(idx) for n, d in (layers or {}).items()}
    if node_color is not None:
        node_color = (node_color[0], node_color[1].reindex(idx))

    # 4. figure
    fig = plot_bubbletree(tree, counts, majority, compositions, expr, labels, layers, node_color,
                          f"scBubbleTree - {cfg['title']} ({CLUSTER_METHOD}, {n_bubbles} bubbles, {adata.n_obs} cells)")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}_scBubbleTree.png", dpi=150)

    # 5. tables
    p = counts / counts.sum()
    pos = {b: i for i, b in enumerate(tree["leaves"])}
    short, long = leaf_labels(counts)
    summary = pd.DataFrame({
        "dataset": stem, "bubble_id": list(idx), "n_cells": counts.to_numpy(),
        "p": p.round(2).to_numpy(), "pct": (100 * p).round(1).to_numpy(),
        "lab_short": [short[b] for b in idx], "lab_long": [long[b] for b in idx],
        "majority_cell_type": majority.to_numpy(), "purity": purity.to_numpy(),
        "n_patients_ge5pct": (pt_frac >= PATIENT_MIN_FRACTION).sum(axis=1).to_numpy(),
        "leaf_position": [pos[b] for b in idx]})
    extra_cols = [(f"pct_{name}: {c}", 100 * df[c]) for name, df in compositions.items() for c in df.columns]
    means, pct_on = expr.groupby(labels).mean(), (expr > 0).groupby(labels).mean() * 100
    extra_cols += [(f"mean_{g}", means[g]) for g in expr.columns]
    extra_cols += [(f"pct_expressing_{g}", pct_on[g]) for g in expr.columns]
    summary = pd.concat([summary] + [pd.Series(v.to_numpy(), name=n) for n, v in extra_cols], axis=1)
    for lname, df in layers.items():                        # layers are added to the CSV automatically
        for c in df.columns:
            summary[f"{lname}: {c}"] = df[c].to_numpy()
    summary.to_csv(OUT_DIR / f"{stem}_bubble_summary.csv", index=False)
    pd.DataFrame({"barcode": adata.obs_names, "bubble": labels, "cell_type": fine_type.to_numpy(),
                  "cell_group": cell_group, "patient": patient}
                 ).to_csv(OUT_DIR / f"{stem}_cell_to_bubble.csv", index=False)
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
