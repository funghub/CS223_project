#!/usr/bin/env python
"""
scBubbleTree builder for PDAC tumor-microenvironment scRNA-seq (Scanpy/AnnData files).

Folder layout (relative to this file, which lives in <project>/generated):
    <project>/code       hand-written scripts
    <project>/generated  scripts written by Claude (this one)
    <project>/data       ALL data: raw .h5ad, analyzed .h5ad and everything written here

Memory strategy:
    anndata.read_h5ad() would load adata.raw.X (537k cells x 21.7k genes, several GB)
    completely into RAM and fail with "Cannot allocate memory". This script NEVER loads
    X or raw.X as a whole. It opens the .h5ad with h5py and reads
      * obs (cell metadata)                       -> small
      * obsm["X_pca_harmony"][:, :30]             -> small
      * raw/var (gene names, via anndata's reader) -> small
      * only the 8 marker-gene columns of raw/X   -> streamed in row chunks
    so peak memory stays at a few hundred MB beyond the embedding.

Fix in this version:
    Gene names of raw/var are now read with anndata's own reader (read_elem), which
    handles every index encoding (plain strings, categorical, nullable strings), instead of
    hand-parsing the HDF5 group (which crashed with "object 'codes' doesn't exist").
    If the marker genes are not found in the index, string columns of raw/var
    (e.g. gene_symbols) are searched as well.

Usage examples
    python build_bubbletree.py
    python build_bubbletree.py --k 30 --scan-k --write-h5ad
    python build_bubbletree.py --input data/broad1_annotated_v2.h5ad
"""

# ----------------------------------------------------------------------------
# Imports (scanpy, anndata, numpy, pandas, scipy, scikit-learn, matplotlib; h5py ships with anndata)
# ----------------------------------------------------------------------------
import argparse
import functools
import gc
import sys
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend (must be set before pyplot import)
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc  # noqa: F401  (kept for environment consistency)
import scipy.sparse as sp
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# read_elem moved between anndata versions; support both locations
try:
    from anndata.io import read_elem  # anndata >= 0.11
except Exception:  # pragma: no cover
    from anndata.experimental import read_elem  # older anndata

log = functools.partial(print, flush=True)

# ----------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = DATA_DIR / "figures" / "bubbletree"

# Files to process by default (relative to PROJECT_ROOT)
INPUT_FILES = ["data/dataset_3_annotated.h5ad"]

CELLTYPE_COL = "Cell_type"
PATIENT_COL = "Patient"
EMB_KEY = "X_pca_harmony"
EMB_FALLBACK_KEY = "X_pca"
N_PCS = 30
GENES = ["MUC1", "GPC1", "EPCAM", "KRT19", "CD274", "PDCD1", "FOXP3", "CD8A"]
QC_COLS = ["n_genes_by_counts", "pct_counts_mt"]
PATIENT_MIN_FRACTION = 0.05      # patient "contributes" if >= 5 % of a bubble
MAX_LEGEND_ENTRIES = 20          # omit legends with more categories than this
ANNOTATE_MAX_K = 40              # print numbers in heatmap cells only if k <= this
ROW_CHUNK = 10000                # rows per chunk when streaming raw/X from disk


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------
def ensure_inside_data(path):
    """Safety guard: every path we write to must be inside DATA_DIR."""
    path = Path(path).resolve()
    data = DATA_DIR.resolve()
    if data != path and data not in path.parents:
        raise RuntimeError(f"Refusing to write outside DATA_DIR: {path}")
    return path


def resolve_input(p):
    """Resolve an input path: absolute as-is, otherwise relative to PROJECT_ROOT (then cwd)."""
    p = Path(p)
    if p.is_absolute():
        return p
    cand = PROJECT_ROOT / p
    if cand.exists():
        return cand
    return Path.cwd() / p if (Path.cwd() / p).exists() else cand


def find_input_files(cli_inputs):
    """Decide which files to process."""
    if cli_inputs:
        files = [resolve_input(p) for p in cli_inputs]
    else:
        files = [resolve_input(p) for p in INPUT_FILES]
        files = [f for f in files if f.exists()]
        if not files:
            log("[info] Configured input list not found; searching DATA_DIR for '*_annotated*.h5ad'")
            files = sorted(DATA_DIR.glob("*_annotated*.h5ad"))
    # Never use outputs of this script as inputs
    files = [f for f in files if not f.name.endswith("_bubbletree.h5ad")]
    return files


def make_palette(categories):
    """Create a color palette {category: color}. 'Unassigned' is always grey."""
    cats = [str(c) for c in categories]
    others = [c for c in cats if c != "Unassigned"]
    n = len(others)
    if n <= 10:
        cols = [plt.get_cmap("tab10")(i) for i in range(n)]
    elif n <= 20:
        cols = [plt.get_cmap("tab20")(i) for i in range(n)]
    else:
        cmap = plt.get_cmap("nipy_spectral")
        cols = [cmap(0.05 + 0.9 * i / max(n - 1, 1)) for i in range(n)]
    pal = dict(zip(others, cols))
    if "Unassigned" in cats:
        pal["Unassigned"] = "#b0b0b0"
    return pal


# ----------------------------------------------------------------------------
# Low-memory HDF5 readers (never load the full expression matrix)
# ----------------------------------------------------------------------------
def _attr_str(x):
    """h5py attributes may be bytes or str."""
    return x.decode() if isinstance(x, bytes) else str(x)


def _to_str_array(arr):
    """Convert any array-like of str/bytes to an object array of python str."""
    return np.array([_attr_str(a) if isinstance(a, bytes) else str(a) for a in np.asarray(arr)],
                    dtype=object)


def read_raw_var_tables(f):
    """
    Return a list of candidate name arrays for raw/var: first the dataframe index, then
    every string-like column. Uses anndata's reader so that all encodings are handled.
    Falls back to a manual (defensive) reader of the index if the reader fails.
    """
    grp = f["raw"]["var"]
    candidates = []  # list of (label, np.ndarray of str)
    try:
        var_df = read_elem(grp)
        candidates.append(("index", _to_str_array(var_df.index.to_numpy())))
        for col in var_df.columns:
            ser = var_df[col]
            if ser.dtype == object or str(ser.dtype) in ("category", "string"):
                try:
                    candidates.append((f"column '{col}'", _to_str_array(ser.astype(str).to_numpy())))
                except Exception:
                    pass
        return candidates
    except Exception as exc:
        log(f"[warn] anndata reader failed for raw/var ({exc}); trying manual HDF5 read.")

    # --- manual fallback: handle Dataset or Group-encoded index ------------------
    idx_key = _attr_str(grp.attrs["_index"]) if "_index" in grp.attrs else "_index"
    if idx_key not in grp:
        for cand in ("_index", "index", "gene_ids", "var_names", "features", "gene_symbols"):
            if cand in grp:
                idx_key = cand
                break
        else:
            raise KeyError(f"Could not find the gene-name index in raw/var (keys: {list(grp.keys())})")
    node = grp[idx_key]
    if isinstance(node, h5py.Dataset):
        return [("index", _to_str_array(node[...]))]
    # Group-encoded: try anndata's reader on the node, then known layouts
    try:
        return [("index", _to_str_array(np.asarray(read_elem(node))))]
    except Exception:
        pass
    if "categories" in node and "codes" in node:
        return [("index", _to_str_array(np.asarray(node["categories"][...])[node["codes"][...]]))]
    if "values" in node:
        return [("index", _to_str_array(node["values"][...]))]
    raise KeyError(f"Unsupported encoding of raw/var index group (keys: {list(node.keys())})")


def read_embedding(f, key, n_pcs):
    """Read the first n_pcs columns of obsm[key] directly from disk (float32)."""
    node = f["obsm"][key]
    if isinstance(node, h5py.Dataset):
        arr = node[:, :n_pcs]
    else:  # unusual storage: fall back to the anndata reader
        arr = np.asarray(read_elem(node))[:, :n_pcs]
    return np.ascontiguousarray(arr, dtype=np.float32)


def _sparse_format(grp):
    """Return 'csr' or 'csc' for an h5ad sparse group (new and old attribute names)."""
    enc = grp.attrs.get("encoding-type", grp.attrs.get("h5sparse_format", b""))
    enc = _attr_str(enc).lower()
    if "csc" in enc:
        return "csc"
    if "csr" in enc:
        return "csr"
    raise ValueError(f"Unsupported sparse encoding '{enc}' for raw/X")


def extract_raw_genes_from_disk(f, genes, n_cells, chunk=ROW_CHUNK):
    """
    Stream ONLY the requested gene columns of raw/X from the HDF5 file.
    Returns (present_genes, sparse CSR float32 matrix cells x present_genes).
    Peak memory ~ one row chunk of the matrix, never the full matrix.
    """
    if "raw" not in f or "X" not in f["raw"]:
        log("[warn] adata.raw is missing: all marker genes are skipped.")
        return [], None

    # --- find the gene symbols (index first, then string columns) ---------------
    candidates = read_raw_var_tables(f)
    best_label, names, best_hits = None, None, -1
    for label, arr in candidates:
        hits = sum(g in set(arr) for g in genes)
        if hits > best_hits:
            best_label, names, best_hits = label, arr, hits
        if hits == len(genes):
            break
    log(f"      raw gene names taken from {best_label} ({len(names)} genes, "
        f"{best_hits}/{len(genes)} markers found)")

    name_to_pos = {}
    for i, nm in enumerate(names):
        name_to_pos.setdefault(nm, i)  # first occurrence if duplicated
    present = [g for g in genes if g in name_to_pos]
    skipped = [g for g in genes if g not in name_to_pos]
    if skipped:
        log(f"[info] Genes not found in adata.raw and skipped: {skipped}")
    if not present:
        return [], None
    pos = np.array([name_to_pos[g] for g in present], dtype=np.int64)
    n_genes_raw = len(names)
    ng = len(pos)
    node = f["raw"]["X"]

    # --- dense storage (unlikely): read row chunks, keep needed columns --------
    if isinstance(node, h5py.Dataset):
        parts = []
        order = np.argsort(pos)
        inv = np.argsort(order)
        for s in range(0, n_cells, chunk):
            block = node[s:s + chunk, :][:, pos[order]]
            parts.append(sp.csr_matrix(block[:, inv], dtype=np.float32))
        return present, sp.vstack(parts, format="csr")

    fmt = _sparse_format(node)
    indptr = node["indptr"][...].astype(np.int64)
    data_ds, ind_ds = node["data"], node["indices"]
    lut = np.full(n_genes_raw, -1, dtype=np.int64)   # raw gene position -> output column
    lut[pos] = np.arange(ng)

    if fmt == "csc":
        # Columns are contiguous on disk: read just the needed columns
        cols_out = []
        for p in pos:
            a, b = int(indptr[p]), int(indptr[p + 1])
            rows = ind_ds[a:b].astype(np.int64)
            vals = data_ds[a:b].astype(np.float32)
            cols_out.append(sp.csc_matrix((vals, (rows, np.zeros(len(rows), dtype=np.int64))),
                                          shape=(n_cells, 1), dtype=np.float32))
        return present, sp.hstack(cols_out, format="csr", dtype=np.float32)

    # CSR: stream row chunks, filter to needed columns while reading
    parts = []
    for s in range(0, n_cells, chunk):
        e = min(s + chunk, n_cells)
        a, b = int(indptr[s]), int(indptr[e])
        if b > a:
            idx = ind_ds[a:b].astype(np.int64)
            dat = data_ds[a:b]
            col = lut[idx]
            keep = col >= 0
            row_lengths = np.diff(indptr[s:e + 1])
            rows = np.repeat(np.arange(e - s, dtype=np.int64), row_lengths)
            m = sp.csr_matrix((dat[keep].astype(np.float32), (rows[keep], col[keep])),
                              shape=(e - s, ng), dtype=np.float32)
            del idx, dat, col, keep, rows
        else:
            m = sp.csr_matrix((e - s, ng), dtype=np.float32)
        parts.append(m)
        if (s // chunk) % 10 == 0:
            log(f"      raw/X streaming: {e}/{n_cells} cells")
    return present, sp.vstack(parts, format="csr", dtype=np.float32)


def build_onehot(labels, k):
    """Sparse one-hot matrix (cells x k), float64, CSR."""
    n = labels.shape[0]
    return sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), labels)), shape=(n, k))


def means_sparse(onehot, X, counts):
    """Per-bubble mean of a sparse/dense (cells x g) matrix via a sparse matrix product."""
    sums = (onehot.T @ X)
    sums = sums.toarray() if sp.issparse(sums) else np.asarray(sums)
    return sums / counts[:, None]


def means_dense_nan(onehot, vals, counts):
    """Per-bubble mean of a dense (cells x m) array (NaN-safe) via sparse matrix product."""
    vals = np.asarray(vals, dtype=np.float64)
    valid = ~np.isnan(vals)
    sums = onehot.T @ np.where(valid, vals, 0.0)
    cnt = onehot.T @ valid.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, sums / cnt, np.nan)


# ----------------------------------------------------------------------------
# Generic plotting function (layers are passed in as dictionaries of tables)
# ----------------------------------------------------------------------------
def plot_bubbletree(linkage_matrix,
                    bubble_sizes,
                    majority,
                    composition_tables,
                    numeric_tables,
                    palettes=None,
                    majority_palette_key="cell_type",
                    numeric_options=None,
                    annotate_max_k=ANNOTATE_MAX_K,
                    max_legend_entries=MAX_LEGEND_ENTRIES,
                    title=None):
    """
    Draw a scBubbleTree.

    Parameters
    ----------
    linkage_matrix : (k-1, 4) scipy linkage matrix computed on the bubble centroids
                     (row i of the centroid matrix == bubble id i).
    bubble_sizes   : pd.Series, index = bubble id, values = number of cells.
    majority       : pd.Series, index = bubble id, values = majority category label.
    composition_tables : dict name -> DataFrame (rows = bubble id, columns = category,
                     values = fractions). One stacked-bar panel (+ legend) per entry.
    numeric_tables : dict name -> DataFrame (rows = bubble id, columns = variable).
                     One heatmap panel per entry; every column is min-max scaled to 0-1
                     for the colors, real values are printed in cells if k <= annotate_max_k.
    palettes       : dict name -> {category: color}. The palette stored under
                     `majority_palette_key` colors the bubbles. Missing palettes are generated.
    numeric_options: dict name -> {"cmap": str, "annotate": bool} (all optional).

    Adding another layer later (e.g. predicted drug efficacy) only requires adding
    one more entry to `numeric_tables` (or `composition_tables`); nothing here changes.

    Returns (fig, leaf_order) where leaf_order lists bubble ids from top to bottom.
    """
    palettes = dict(palettes or {})
    numeric_options = numeric_options or {}
    k = linkage_matrix.shape[0] + 1

    # --- Tree geometry from scipy (no plotting) -----------------------------
    ddata = dendrogram(linkage_matrix, no_plot=True)
    leaf_order = list(ddata["leaves"])          # bubble ids, top -> bottom
    icoord = np.asarray(ddata["icoord"])        # leaf i sits at y = 5 + 10*i
    dcoord = np.asarray(ddata["dcoord"])        # merge heights
    max_h = float(dcoord.max()) if dcoord.size else 1.0
    y_pos = 5 + 10 * np.arange(k)

    # Reorder every table into leaf order
    sizes = bubble_sizes.loc[leaf_order].to_numpy(dtype=float)
    maj = majority.loc[leaf_order].astype(str).tolist()
    comp = {name: df.loc[leaf_order] for name, df in composition_tables.items()}
    num = {name: df.loc[leaf_order] for name, df in numeric_tables.items()}

    # Majority palette (shared with the cell_type bars)
    if majority_palette_key not in palettes:
        palettes[majority_palette_key] = make_palette(sorted(set(maj)))
    maj_pal = palettes[majority_palette_key]

    # --- Figure layout: tree | composition panels | heatmaps | legend column ----
    ratios = [5.0]
    ratios += [2.6] * len(comp)
    ratios += [max(1.2, 0.42 * df.shape[1] + 0.4) for df in num.values()]
    ratios += [2.6]  # legend panel
    fig_w = float(sum(ratios))
    fig_h = max(7.0, 0.5 * k + 2.0)
    top, bottom = 0.92, 0.09
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=0.08,
                          left=0.01, right=0.995, top=top, bottom=bottom)

    ax_tree = fig.add_subplot(gs[0, 0])
    panel_axes = []  # all panels share the y axis with the tree
    for j in range(1, len(ratios) - 1):
        panel_axes.append(fig.add_subplot(gs[0, j], sharey=ax_tree))
    ax_leg = fig.add_subplot(gs[0, len(ratios) - 1])
    ax_leg.axis("off")

    # --- Tree panel: lines, bubbles, labels ---------------------------------
    for xs, ys in zip(dcoord, icoord):
        ax_tree.plot(xs, ys, color="black", lw=1.0, solid_capstyle="round", zorder=1)

    row_pt = fig_h * (top - bottom) * 72.0 / k          # row pitch in points
    s_max = min((0.9 * row_pt) ** 2, 1400.0)
    s_min = (0.25 * row_pt) ** 2
    if sizes.max() > sizes.min():
        s = s_min + (s_max - s_min) * (sizes - sizes.min()) / (sizes.max() - sizes.min())
    else:
        s = np.full(k, 0.5 * (s_min + s_max))
    ax_tree.scatter(np.zeros(k), y_pos, s=s, c=[maj_pal[m] for m in maj],
                    edgecolors="black", linewidths=0.6, zorder=3, clip_on=False)
    for i, bid in enumerate(leaf_order):
        offset_pt = np.sqrt(s[i]) / 2.0 + 4.0      # right of the bubble edge -> no overlap
        ax_tree.annotate(f"B{bid} n={int(sizes[i])}", xy=(0, y_pos[i]),
                         xytext=(offset_pt, 0), textcoords="offset points",
                         ha="left", va="center", fontsize=7, annotation_clip=False)

    label_room = 0.6 * max_h                       # empty space on the right for labels
    ax_tree.set_xlim(max_h * 1.05, -label_room)    # root on the left, leaves on the right
    ticks = np.linspace(0, max_h, 4)
    ax_tree.set_xticks(ticks)
    ax_tree.set_xticklabels([f"{t:.3g}" for t in ticks], fontsize=7)
    ax_tree.set_xlabel("Ward distance (centroids)", fontsize=8)
    ax_tree.set_yticks([])
    for side in ("left", "top", "right"):
        ax_tree.spines[side].set_visible(False)
    ax_tree.set_title("Bubble tree\n(area = #cells)", fontsize=9)

    legend_blocks = []  # (title, handles)
    legend_blocks.append((
        "Majority cell type",
        [Line2D([0], [0], marker="o", color="w", markerfacecolor=maj_pal[c],
                markeredgecolor="black", markersize=8, label=c)
         for c in maj_pal if c in set(maj)]))

    # --- Panels: composition tables (stacked horizontal bars) -----------------
    ax_iter = iter(panel_axes)
    for name, df in comp.items():
        ax = next(ax_iter)
        pal = palettes.get(name) or make_palette(list(df.columns))
        palettes[name] = pal
        left = np.zeros(k)
        for col in df.columns:
            w = df[col].to_numpy(dtype=float)
            ax.barh(y_pos, w, left=left, height=8.0, color=pal[str(col)],
                    edgecolor="none", linewidth=0)
            left += w
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"], fontsize=7)
        ax.set_yticks([])
        ax.set_title(f"Fraction of\n{name}", fontsize=9)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        if df.shape[1] <= max_legend_entries:
            legend_blocks.append((name, [Patch(facecolor=pal[str(c)], edgecolor="none", label=str(c))
                                         for c in df.columns]))
        else:
            log(f"[info] Legend for '{name}' omitted ({df.shape[1]} categories > {max_legend_entries}).")

    # --- Panels: numeric tables (heatmaps, columns scaled min-max 0-1) -------
    default_cmaps = ["viridis", "magma", "cividis", "plasma", "inferno"]
    for t, (name, df) in enumerate(num.items()):
        ax = next(ax_iter)
        opts = numeric_options.get(name, {})
        cmap = plt.get_cmap(opts.get("cmap", default_cmaps[t % len(default_cmaps)])).copy()
        cmap.set_bad("#dddddd")
        vals = df.to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            cmin = np.nanmin(vals, axis=0)
            cmax = np.nanmax(vals, axis=0)
        rng = np.where((cmax - cmin) > 0, cmax - cmin, 1.0)
        scaled = (vals - cmin) / rng
        ncol = df.shape[1]
        ax.imshow(np.ma.masked_invalid(scaled), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                  extent=(0, ncol, 10 * k, 0), interpolation="nearest")
        if opts.get("annotate", True) and k <= annotate_max_k:
            for i in range(k):
                for j in range(ncol):
                    v = vals[i, j]
                    if np.isnan(v):
                        continue
                    txt = f"{v:.0f}" if abs(v) >= 100 else f"{v:.2f}"
                    ax.text(j + 0.5, y_pos[i], txt, ha="center", va="center", fontsize=6,
                            color="white" if scaled[i, j] < 0.6 else "black")
        ax.set_xticks(np.arange(ncol) + 0.5)
        ax.set_xticklabels(list(df.columns), rotation=90, fontsize=7)
        ax.set_yticks([])
        ax.set_title(f"{name}\n(column min-max)", fontsize=8)
        for side in ("left", "top", "right", "bottom"):
            ax.spines[side].set_visible(False)

    # Shared y axis: first leaf at the top
    ax_tree.set_ylim(10 * k, 0)

    # --- Legends stacked in the right-most (empty) panel ---------------------
    y_cursor = 1.0
    for title_txt, handles in legend_blocks:
        leg = ax_leg.legend(handles=handles, title=title_txt, loc="upper left",
                            bbox_to_anchor=(0.0, y_cursor), frameon=False,
                            fontsize=8, title_fontsize=9, handlelength=1.2,
                            labelspacing=0.3)
        ax_leg.add_artist(leg)
        y_cursor -= (len(handles) + 2.0) * 0.21 / fig_h
        if y_cursor < 0.02:
            break

    if title:
        fig.suptitle(title, fontsize=12)
    return fig, leaf_order


# ----------------------------------------------------------------------------
# Optional k scan (WCSS + silhouette)
# ----------------------------------------------------------------------------
def scan_k_figure(emb, chosen_k, out_path):
    n = emb.shape[0]
    rng = np.random.default_rng(0)
    idx = rng.choice(n, size=min(5000, n), replace=False)   # fixed subsample for silhouette
    ks = [kk for kk in range(5, 61, 5) if kk < n]
    wcss, sil = [], []
    for kk in ks:
        log(f"[scan-k] k={kk}")
        # n_init=3 here (the scan only needs a trend; final bubbles use n_init=10)
        km = KMeans(n_clusters=kk, n_init=3, random_state=0).fit(emb)
        wcss.append(km.inertia_)
        sil.append(silhouette_score(emb[idx], km.labels_[idx]) if len(np.unique(km.labels_[idx])) > 1 else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ks, wcss, "o-", color="tab:blue")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Within-cluster sum of squares")
    axes[0].set_title("K-means WCSS")
    axes[1].plot(ks, sil, "o-", color="tab:red")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel(f"Mean silhouette (subsample {len(idx)} cells)")
    axes[1].set_title("Silhouette score")
    for ax in axes:
        ax.axvline(chosen_k, color="grey", ls="--", lw=1)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    log(f"[scan-k] Saved {out_path}")


# ----------------------------------------------------------------------------
# Optional: write a NEW lightweight h5ad (never touches the input file)
# ----------------------------------------------------------------------------
def write_bubbletree_h5ad(path, stem, obs_df, labels, Z, emb_key_used, k, out_h5):
    """
    Build a new AnnData with obs (+ bubble_cluster), obsm and uns (linkage) and write it
    with gzip compression. The HVG matrix X is read from disk only now (it is much smaller
    than raw/X); if that fails for memory reasons a matrix-free (n_obs x 0) object is written.
    """
    obs_out = obs_df.copy()
    obs_out["bubble_cluster"] = pd.Categorical(labels.astype(str))
    n = obs_out.shape[0]

    X, var = None, None
    obsm = {}
    with h5py.File(path, "r") as f:
        # obsm: all keys that can be read (small dense arrays)
        for key in f["obsm"].keys():
            try:
                arr = np.asarray(read_elem(f["obsm"][key]))
                if arr.shape[0] == n:
                    obsm[key] = arr.astype(np.float32, copy=False) if arr.dtype.kind == "f" else arr
            except Exception as exc:  # keep going
                log(f"[warn] obsm['{key}'] not copied: {exc}")
        try:
            log("      Reading HVG matrix X for the output h5ad...")
            X = read_elem(f["X"])
            if sp.issparse(X):
                X = X.astype(np.float32)
            var = read_elem(f["var"])
        except Exception as exc:
            log(f"[warn] Could not load X ({exc}); writing the object without expression matrix.")
            X, var = None, None
    if X is None:
        X = sp.csr_matrix((n, 0), dtype=np.float32)
        var = pd.DataFrame(index=pd.Index([], dtype=str))
    out = ad.AnnData(X=X, obs=obs_out, var=var)
    for key, arr in obsm.items():
        out.obsm[key] = arr
    out.uns["bubbletree_linkage"] = Z
    out.uns["bubbletree_params"] = {"k": int(k), "embedding": emb_key_used,
                                    "n_pcs": int(N_PCS), "linkage_method": "ward"}
    log(f"      Writing {out_h5} (gzip)...")
    out.write_h5ad(out_h5, compression="gzip")
    del out, X, obsm
    gc.collect()


# ----------------------------------------------------------------------------
# Per-file pipeline
# ----------------------------------------------------------------------------
def process_file(path, args):
    path = Path(path)
    stem = path.stem
    log(f"\n=== Processing {path} ===")
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ensure_inside_data(FIG_DIR)

    # ---- 1. Open the file lazily; read only what is needed -------------------
    log("[1/9] Opening h5ad with h5py (X and raw.X are NOT loaded as a whole)...")
    with h5py.File(path, "r") as f:
        # obs (cell metadata) is small
        obs = read_elem(f["obs"])
        n_cells = obs.shape[0]
        log(f"      {n_cells} cells; obs columns: {len(obs.columns)}")

        # ---- 2. Validate required columns ------------------------------------
        for col in (CELLTYPE_COL, PATIENT_COL):
            if col not in obs.columns:
                raise ValueError(f"Required obs column '{col}' is missing. "
                                 f"Available obs columns: {list(obs.columns)}")

        # ---- 3. Embedding (Harmony PCA, first 30 PCs); never cluster on X -----
        obsm_keys = list(f["obsm"].keys()) if "obsm" in f else []
        if EMB_KEY in obsm_keys:
            emb_key_used = EMB_KEY
        elif EMB_FALLBACK_KEY in obsm_keys:
            log(f"[warn] obsm['{EMB_KEY}'] missing -> falling back to obsm['{EMB_FALLBACK_KEY}'].")
            emb_key_used = EMB_FALLBACK_KEY
        else:
            raise ValueError(f"Neither '{EMB_KEY}' nor '{EMB_FALLBACK_KEY}' in obsm: {obsm_keys}")
        emb = read_embedding(f, emb_key_used, N_PCS)
        log(f"[2/9] Embedding '{emb_key_used}' shape used for k-means/tree: {emb.shape}")

        # ---- 4. Marker genes: stream only the needed columns of raw/X --------
        log("[3/9] Extracting marker-gene expression from raw/X (streamed, genes only)...")
        genes_present, X_genes = extract_raw_genes_from_disk(f, GENES, n_cells)

    # ---- 5. Metadata arrays ---------------------------------------------------
    barcodes = (obs["barcode"].astype(str).to_numpy() if "barcode" in obs.columns
                else np.asarray(obs.index.astype(str)))
    cell_type = obs[CELLTYPE_COL].astype(str).to_numpy()
    patient = obs[PATIENT_COL].astype(str).to_numpy()
    qc_present = [c for c in QC_COLS if c in obs.columns]
    qc_missing = [c for c in QC_COLS if c not in obs.columns]
    if qc_missing:
        log(f"[info] QC columns missing and skipped: {qc_missing}")
    qc_vals = obs[qc_present].to_numpy(dtype=np.float64) if qc_present else None
    if not args.write_h5ad:
        del obs  # only needed again for the optional h5ad output
        obs = None
    gc.collect()

    # ---- 6. Optional scan of k -------------------------------------------------
    k = int(args.k)
    if k < 2 or k > n_cells:
        raise ValueError(f"Invalid k={k} for {n_cells} cells")
    if args.scan_k:
        log("[4/9] Scanning k = 5..60 (WCSS + silhouette)...")
        scan_k_figure(emb, k, ensure_inside_data(FIG_DIR / f"{stem}_scan_k.png"))
        gc.collect()

    # ---- 7. Over-clustering into bubbles ---------------------------------------
    log(f"[5/9] KMeans (k={k}, n_init=10, random_state=0)...")
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(emb)
    labels = km.labels_.astype(np.int64)
    del km
    onehot = build_onehot(labels, k)                       # cells x k sparse
    counts = np.asarray(onehot.sum(axis=0)).ravel()        # cells per bubble
    if np.any(counts == 0):
        raise RuntimeError("Empty bubble found; choose a smaller k")
    log("      Bubble sizes: min={:.0f} median={:.0f} max={:.0f}".format(
        counts.min(), np.median(counts), counts.max()))

    # ---- 8. Centroids + Ward tree -----------------------------------------------
    log("[6/9] Centroids and Ward linkage...")
    centroids = means_sparse(onehot, emb, counts)          # k x 30, via sparse product
    Z = linkage(centroids, method="ward")

    # ---- 9. Annotation tables -----------------------------------------------------
    log("[7/9] Building annotation tables...")
    bubble_ids = np.arange(k)
    ct_counts = pd.crosstab(labels, cell_type).reindex(bubble_ids, fill_value=0)
    ct_frac = ct_counts.div(ct_counts.sum(axis=1), axis=0)
    majority = ct_frac.idxmax(axis=1)
    purity = ct_frac.max(axis=1)

    pt_counts = pd.crosstab(labels, patient).reindex(bubble_ids, fill_value=0)
    pt_counts = pt_counts[pt_counts.sum(axis=0).sort_values(ascending=False).index]  # big patients first
    pt_frac = pt_counts.div(pt_counts.sum(axis=1), axis=0)
    n_patients_5pct = (pt_frac >= PATIENT_MIN_FRACTION).sum(axis=1)
    log(f"      {ct_frac.shape[1]} cell types, {pt_frac.shape[1]} patients")

    numeric_tables = {}
    if X_genes is not None:
        expr_means = means_sparse(onehot, X_genes, counts)
        numeric_tables["Mean log-norm expression (raw)"] = pd.DataFrame(
            expr_means, index=bubble_ids, columns=genes_present)
    else:
        expr_means = None
    if qc_present:
        qc_means = means_dense_nan(onehot, qc_vals, counts)
        numeric_tables["Mean QC"] = pd.DataFrame(qc_means, index=bubble_ids, columns=qc_present)
    else:
        qc_means = None
    del X_genes, qc_vals
    gc.collect()

    composition_tables = {"cell_type": ct_frac, "patient": pt_frac}
    palettes = {
        "cell_type": make_palette(sorted(ct_frac.columns)),        # shared: bubbles + bars
        "patient": make_palette(list(pt_frac.columns)),
    }

    # ---- 10. Plot --------------------------------------------------------------------
    log("[8/9] Drawing scBubbleTree...")
    fig, leaf_order = plot_bubbletree(
        Z,
        bubble_sizes=pd.Series(counts, index=bubble_ids),
        majority=majority,
        composition_tables=composition_tables,
        numeric_tables=numeric_tables,
        palettes=palettes,
        title=f"scBubbleTree - {stem} (k={k}, {n_cells} cells, PDAC)")
    png = ensure_inside_data(FIG_DIR / f"{stem}_scBubbleTree.png")
    pdf = ensure_inside_data(FIG_DIR / f"{stem}_scBubbleTree.pdf")
    fig.savefig(png, dpi=150)
    fig.savefig(pdf)
    plt.close(fig)
    log(f"      Saved {png}\n      Saved {pdf}")

    # ---- 11. Tables and arrays ----------------------------------------------------------
    log("[9/9] Writing CSV / npy outputs...")
    summary = pd.DataFrame({
        "bubble_id": bubble_ids,
        "n_cells": counts.astype(int),
        "majority_cell_type": majority.to_numpy(),
        "purity": purity.to_numpy(),
    })
    if expr_means is not None:
        for j, g in enumerate(genes_present):
            summary[f"mean_{g}"] = expr_means[:, j]
    if qc_means is not None:
        for j, c in enumerate(qc_present):
            summary[f"mean_{c}"] = qc_means[:, j]
    summary["n_patients_ge5pct"] = n_patients_5pct.to_numpy()
    leaf_pos = {b: i for i, b in enumerate(leaf_order)}
    summary["leaf_position"] = summary["bubble_id"].map(leaf_pos)
    summary_path = ensure_inside_data(FIG_DIR / f"{stem}_bubble_summary.csv")
    summary.to_csv(summary_path, index=False)

    cell_path = ensure_inside_data(FIG_DIR / f"{stem}_cell_to_bubble.csv")
    pd.DataFrame({"barcode": barcodes, "bubble_cluster": labels,
                  "cell_type": cell_type, "patient": patient}).to_csv(cell_path, index=False)

    link_path = ensure_inside_data(FIG_DIR / f"{stem}_linkage.npy")
    np.save(link_path, Z)
    log(f"      Saved {summary_path}\n      Saved {cell_path}\n      Saved {link_path}")

    # ---- 12. Optional new h5ad (never overwrites the input) -------------------------------
    if args.write_h5ad:
        out_h5 = ensure_inside_data(DATA_DIR / f"{stem}_bubbletree.h5ad")
        if out_h5.resolve() == path.resolve():
            raise RuntimeError("Output h5ad would overwrite the input file; aborting.")
        del onehot, emb
        gc.collect()
        write_bubbletree_h5ad(path, stem, obs, labels, Z, emb_key_used, k, out_h5)
    log(f"=== Done: {stem} ===")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Build scBubbleTree plots from analyzed .h5ad files.")
    parser.add_argument("--input", nargs="+", default=None,
                        help="One or more analyzed .h5ad files (default: built-in list, "
                             "else DATA_DIR/*_annotated*.h5ad).")
    parser.add_argument("--k", type=int, default=25, help="Number of bubbles (k-means clusters).")
    parser.add_argument("--scan-k", action="store_true", help="Also save a WCSS/silhouette scan for k=5..60.")
    parser.add_argument("--write-h5ad", action="store_true",
                        help="Write DATA_DIR/<stem>_bubbletree.h5ad with bubble labels and linkage.")
    args = parser.parse_args()

    log(f"PROJECT_ROOT = {PROJECT_ROOT}\nDATA_DIR     = {DATA_DIR}")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    files = find_input_files(args.input)
    if not files:
        log("No input files found.")
        sys.exit(1)
    log("Files to process: " + ", ".join(str(f) for f in files))

    failures = []
    for f in files:
        try:
            process_file(f, args)
        except Exception as exc:  # one failing file must not stop the others
            log(f"[ERROR] {f}: {exc}")
            traceback.print_exc()
            sys.stderr.flush()
            failures.append(f)
        finally:
            plt.close("all")
            gc.collect()

    if failures:
        log(f"\nFinished with {len(failures)} failure(s): {[str(x) for x in failures]}")
    else:
        log("\nAll files processed successfully.")


if __name__ == "__main__":
    main()
