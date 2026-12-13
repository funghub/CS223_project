#!/usr/bin/env python
"""
Step 1 - build one scBubbleTree per analyzed .h5ad in ./processed_data (Python + rpy2 + R scBubbletree).

Run from your project folder (PWD):
    python build_bubbletree.py                         # every ./processed_data/*.h5ad
    python build_bubbletree.py --input processed_data/a.h5ad   # chosen files
    python build_bubbletree.py --k 30 --cores 4

Needs:  pip install anndata h5py rpy2   and, in R:  BiocManager::install("scBubbletree")
        (pin rpy2 to a release that matches your R; e.g. rpy2 3.5.x works with R 4.3/4.4)

Large files: X / raw.X are never loaded whole. Only obs, the first 30 columns of the
integrated embedding and a handful of marker-gene columns of raw.X (read in row chunks) are
read from disk, so a ~3 GB file needs well under 2 GB of RAM before the R clustering.

Outputs per file (./output_bubbletree/):
    <stem>_scBubbleTree.pdf / .png   tree + cell-type, patient, marker and QC tiles
    <stem>_cell_to_bubble.csv        bubble id of every cell (input for Steps 2-3)
    <stem>_bubble_summary.csv        size, majority cell type, purity, #patients per bubble
"""
import argparse
import gc
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

try:
    from anndata.io import read_elem, sparse_dataset  # anndata >= 0.11
except ImportError:
    from anndata.experimental import read_elem, sparse_dataset  # older anndata

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # script sits one folder below the project root
INPUT_DIR = PROJECT_ROOT / "processed_data"          # analyzed .h5ad files are read from here
OUT_DIR = PROJECT_ROOT / "output_bubbletree"
FIG_DIR = OUT_DIR / "bubbletree"


# Integrated embedding (Harmony or scVI). The un-integrated X_pca is deliberately NOT accepted.
EMB_KEYS = ["X_pca_harmony", "X_scVI", "X_scvi"]
N_PCS = 30
# Categorical tiles, left to right: (tile title, candidate obs columns). Optional ones are skipped
# if absent. "Patient" is drawn as % of each patient's cells = cell density across patients.
CAT_TILES = [("Cell_type", ["Cell_type", "cell_type", "celltype"]),
             ("annotation_group", ["annotation_group"]),
             ("CONDITION", ["CONDITION"]),
             ("Type", ["Type"]),
             ("Patient", ["Patient", "patient", "patient_id"])]
REQUIRED = ("Cell_type", "Patient")
QC_COLS = ["n_genes_by_counts", "total_counts", "pct_counts_mt", "pct_counts_ribo",
           "pct_counts_hb", "doublet_score"]          # each present column gets its own tile
SCORE_PREFIX = "score_"                              # per-cell annotation scores (CD8 T, Treg, ...)

TUMOR = ["MUC1", "GPC1", "EPCAM", "KRT19"]
IMMUNE = ["CD274", "PDCD1", "FOXP3", "CD8A"]
# Numeric tile panels: (title, per-cell columns, bubble summary). For Step 3, add a per-cell
# column (e.g. predicted compound efficacy) to `num` in process_file() and one line here.
PANELS = [("Tumor antigens (mean)", TUMOR, "mean"),
          ("Immune markers (mean)", IMMUNE, "mean"),
          ("Antigens (frac. expressing)", TUMOR, "pct nonzero")]
GENES = TUMOR + IMMUNE

# ----------------------------------------------------------------------------
# R side: scBubbletree. All plotting is done by the package's own functions.
# ----------------------------------------------------------------------------
R_CODE = r"""
build_tree <- function(emb, cats, num, num_cols, spec,
                       k, B, N_eff, n_start, cores, out_prefix) {
  suppressPackageStartupMessages({library(scBubbletree); library(ggplot2); library(patchwork)})
  colnames(num) <- num_cols
  set.seed(0)
  btd <- get_bubbletree_kmeans(x = emb, k = k, B = B, N_eff = N_eff, n_start = n_start,
                               cores = cores, round_digits = 1, verbose = FALSE)

  plots <- list(btd$tree);  ncols <- c(0)
  add <- function(w, ...) { plots[[length(plots) + 1]] <<- w$plot
                            ncols[length(ncols) + 1] <<- length(unique(w$table$feature)) }
  # categorical tiles: composition of each bubble; Patient: how each patient's cells spread over
  # the bubbles (corrects for patient size = cell density across patients)
  for (nm in colnames(cats)) {
    v <- (nm == "Patient")
    add(get_cat_tiles(btd, f = as.character(cats[[nm]]), integrate_vertical = v, round_digits = 0,
                      tile_text_size = if (v) 2 else 2.5,
                      x_axis_name = if (v) "Patient (% of patient's cells)" else nm))
  }
  spec$panel <- as.character(spec$panel); spec$column <- as.character(spec$column)
  spec$summary <- as.character(spec$summary)
  for (p in unique(spec$panel)) {
    s <- spec[spec$panel == p, ]
    add(get_num_tiles(btd, fs = num[, s$column, drop = FALSE], summary_function = s$summary[1],
                      round_digits = 2, tile_text_size = 2.5, x_axis_name = p))
  }

  widths <- c(3, 1.4 + 0.3 * ncols[-1])
  fig <- wrap_plots(plots, nrow = 1, widths = widths)
  h <- max(6, 0.3 * k + 2); w <- sum(widths) * 1.1
  ggsave(paste0(out_prefix, ".pdf"), fig, width = w, height = h, limitsize = FALSE)
  ggsave(paste0(out_prefix, ".png"), fig, width = w, height = h, dpi = 150, limitsize = FALSE)
  as.integer(btd$cluster)
}
"""


def run_scbubbletree(emb, cats, num, num_cols, spec, args, out_prefix):
    """Send embedding + metadata to R, return the bubble id (1..k) of every cell."""
    import rpy2.robjects as ro
    from rpy2.robjects import default_converter, numpy2ri, pandas2ri
    from rpy2.robjects.conversion import localconverter

    with localconverter(default_converter + numpy2ri.converter + pandas2ri.converter):
        res = ro.r["build_tree"](emb, cats, num, ro.StrVector(num_cols), spec,
                                 args.k, args.B, args.N_eff, args.n_start, args.cores,
                                 str(out_prefix))
    return np.asarray(res, dtype=np.int64)


# ----------------------------------------------------------------------------
# Low-memory readers
# ----------------------------------------------------------------------------
def read_genes(f, genes, n_cells, chunk=5000):
    """Return (found_genes, float32 array cells x found_genes) streamed from raw/X (or X)."""
    g = f["raw"] if "raw" in f else f
    var = read_elem(g["var"])
    candidates = [pd.Index(var.index.astype(str))]  # gene symbols: index first, then text columns
    candidates += [pd.Index(var[c].astype(str)) for c in var.columns
                   if var[c].dtype == object or str(var[c].dtype) in ("category", "string")]
    names = next((c for c in candidates if c.isin(genes).any()), None)
    if names is None:
        raise ValueError("None of the marker genes were found in raw/var")
    pos = {}
    for i, n in enumerate(names):
        pos.setdefault(n, i)
    found = [x for x in genes if x in pos]
    if len(found) < len(genes):
        print(f"[info] marker genes not found, skipped: {[x for x in genes if x not in pos]}", flush=True)
    cols = [pos[x] for x in found]

    node = g["X"]
    out = np.zeros((n_cells, len(cols)), dtype=np.float32)
    if isinstance(node, h5py.Dataset):                       # dense matrix
        for s in range(0, n_cells, chunk):
            out[s:s + chunk] = node[s:s + chunk][:, cols]
    else:
        ds = sparse_dataset(node)
        if "csc" in str(node.attrs.get("encoding-type", "")):  # column-major: read columns directly
            out[:] = ds[:, cols].toarray()
        else:                                                # row-major: stream row chunks
            for s in range(0, n_cells, chunk):
                out[s:s + chunk] = ds[s:s + chunk][:, cols].toarray()
                print(f"      raw/X streaming: {min(s + chunk, n_cells)}/{n_cells} cells", flush=True)
    return found, out


# ----------------------------------------------------------------------------
# One file
# ----------------------------------------------------------------------------
def process_file(path, args):
    path = Path(path)
    stem = path.stem
    print(f"\n=== {path} ===", flush=True)
    with h5py.File(path, "r") as f:
        obs = read_elem(f["obs"])
        n = obs.shape[0]
        key = next((k for k in EMB_KEYS if "obsm" in f and k in f["obsm"]), None)
        if key is None:
            raise ValueError(f"No integrated embedding in obsm (looked for {EMB_KEYS}); "
                             "run Harmony/scVI first - the tree must not use un-integrated PCs.")
        emb = np.ascontiguousarray(f["obsm"][key][:, :N_PCS], dtype=np.float64)
        found, expr = read_genes(f, GENES, n)
    print(f"{n} cells; embedding '{key}' {emb.shape}; markers {found}", flush=True)
    if not np.isfinite(emb).all():
        raise ValueError("Embedding contains NaN/Inf")

    cats = {}
    for title, options in CAT_TILES:
        col = next((c for c in options if c in obs.columns), None)
        if col is None:
            if title in REQUIRED:
                raise ValueError(f"No {title} column (tried {options}); available: {list(obs.columns)}")
            continue
        cats[title] = obs[col].astype(str).to_numpy()
    cats = pd.DataFrame(cats)
    qc = [c for c in QC_COLS if c in obs.columns]
    scores = [c for c in obs.columns if c.startswith(SCORE_PREFIX)]
    if len(qc) < len(QC_COLS):
        print(f"[info] QC columns missing and skipped: {[c for c in QC_COLS if c not in qc]}", flush=True)

    # per-cell numeric layers shown as tiles: marker genes + QC + annotation scores
    num_cols = found + qc + scores
    num = np.column_stack([expr] + [obs[c].to_numpy(dtype=np.float64) for c in qc + scores]
                          ).astype(np.float64)
    spec = [(t, c, s) for t, cols, s in PANELS for c in cols if c in found]
    spec += [(c, c, "mean") for c in qc]
    spec += [("Cell-type scores (mean)", c, "mean") for c in scores]
    spec = pd.DataFrame(spec, columns=["panel", "column", "summary"])
    barcodes = obs.index.astype(str)
    cell_type, patient = cats["Cell_type"].to_numpy(), cats["Patient"].to_numpy()
    del obs, expr
    gc.collect()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prefix = FIG_DIR / f"{stem}_scBubbleTree"
    labels = run_scbubbletree(emb, cats, num, num_cols, spec, args, prefix)
    print(f"Saved {prefix}.pdf / .png", flush=True)

    cats.insert(0, "bubble", labels)
    cats.insert(0, "barcode", barcodes)
    cats.to_csv(FIG_DIR / f"{stem}_cell_to_bubble.csv", index=False)
    ct, pt = pd.crosstab(labels, cell_type), pd.crosstab(labels, patient)
    pd.DataFrame({"n_cells": ct.sum(axis=1),
                  "majority_cell_type": ct.idxmax(axis=1),
                  "purity": (ct.max(axis=1) / ct.sum(axis=1)).round(3),
                  "n_patients_ge5pct": (pt.div(pt.sum(axis=1), axis=0) >= 0.05).sum(axis=1)}
                 ).rename_axis("bubble").to_csv(FIG_DIR / f"{stem}_bubble_summary.csv")


def main():
    ap = argparse.ArgumentParser(description="Build scBubbleTrees from analyzed .h5ad files.")
    ap.add_argument("--input", nargs="+", default=None, help="default: every ./processed_data/*.h5ad")
    ap.add_argument("--k", type=int, default=25, help="number of bubbles (k-means clusters)")
    ap.add_argument("--B", type=int, default=100, help="bootstrap iterations for the tree")
    ap.add_argument("--N_eff", type=int, default=100, help="cells sampled per bubble per bootstrap")
    ap.add_argument("--n_start", type=int, default=10, help="k-means random starts")
    ap.add_argument("--cores", type=int, default=1, help="cores for the bootstrap")
    args = ap.parse_args()

    files = [Path(p) for p in args.input] if args.input else sorted(INPUT_DIR.glob("*.h5ad"))
    if not files:
        sys.exit(f"No .h5ad files found in {INPUT_DIR.resolve()}")

    import rpy2.robjects as ro
    ro.r(R_CODE)
    if not ro.r("'scBubbletree' %in% rownames(installed.packages())")[0]:
        sys.exit("R package scBubbletree missing. In R: BiocManager::install('scBubbletree')")

    failed = []
    for f in files:
        try:
            process_file(f, args)
        except Exception as exc:                      # one bad file must not stop the others
            print(f"[ERROR] {f}: {exc}", flush=True)
            traceback.print_exc()
            failed.append(f)
        gc.collect()
    print("\nDone." if not failed else f"\nFailed: {[str(x) for x in failed]}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
