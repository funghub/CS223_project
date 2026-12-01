import warnings
warnings.filterwarnings("ignore")

import gc
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("pipeline")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
OUTPUT_ROOT = Path("output_v2.3")

INPUT_FILES = [
    Path("data") / "dataset_3.h5ad",
    Path("data") / "human_cell_landscape_at single_cell_level.h5ad",
    Path("data") / "Pancreas_Automatic_cell_type.h5ad",
]

# Per-dataset metadata keyed by filename stem
DATASET_META = {
    "dataset_3": {
        "patient": "Patient",
        "platform": None,
        "label": "Cell_type",
        "tumor": True,
        "scrublet_key": "Patient",
    },
    "human_cell_landscape_at single_cell_level": {
        "patient": "donor_id",
        "platform": "assay",
        "label": "Curated_annotation",
        "tumor": False,
        "scrublet_key": "donor_id",
    },
    "Pancreas_Automatic_cell_type": {
        "patient": "donor_id",
        "platform": "batch",
        "label": "cell_type",
        "tumor": False,
        "scrublet_key": "donor_id",
    },
}

# Marker sets used for refinement (human gene symbols)
MARKERS = {
    "CD8+ T cells": ["CD3D", "CD3E", "CD8A", "CD8B", "GZMB", "NKG7"],
    "Tregs": ["CD3D", "CD4", "FOXP3", "IL2RA", "CTLA4", "IKZF2"],
    "CAFs": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "PDGFRB"],
    "TAMs": ["CD68", "CD163", "MRC1", "MSR1", "C1QA", "C1QB", "APOE"],
    "Dendritic cells": ["CD1C", "FCER1A", "CLEC9A", "LAMP3", "HLA-DQA1", "CLEC10A"],
}


def log_print(msg):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def get_symbols(adata):
    """Return a Series of gene symbols aligned to adata.var_names."""
    for col in ["SYMBOL", "feature_name"]:
        if col in adata.var.columns:
            return adata.var[col].astype(str)
    return pd.Series(adata.var_names.astype(str), index=adata.var_names)


def mean_marker_score(adata, genes, sym_index):
    """Mean log-normalized expression of present marker genes from adata.raw.
    Returns (score array, number of genes found)."""
    idx = [sym_index[g] for g in genes if g in sym_index]
    if len(idx) == 0:
        return np.zeros(adata.n_obs, dtype=np.float32), 0
    X = adata.raw.X[:, idx]
    if sp.issparse(X):
        m = np.asarray(X.mean(axis=1)).ravel()
    else:
        m = np.asarray(X).mean(axis=1)
    return m.astype(np.float32), len(idx)


def run_scrublet(adata, key):
    """Run standalone Scrublet per sample on raw counts. Untested cells -> NaN score."""
    adata.obs["doublet_score"] = np.nan
    adata.obs["predicted_doublet"] = False
    adata.obs["scrublet_tested"] = False
    try:
        import scrublet as scr
    except Exception as e:
        log.warning(f"Scrublet unavailable ({e}); doublet removal skipped.")
        return
    if key is None or key not in adata.obs.columns:
        groups = pd.Series("all", index=adata.obs_names)
    else:
        groups = adata.obs[key].astype(str)
    failed = []
    for g in groups.unique():
        mask = (groups == g).values
        n = int(mask.sum())
        if n < 100:
            failed.append((g, f"too few cells ({n})"))
            continue
        try:
            X = adata.X[mask]
            if not sp.issparse(X):
                X = sp.csr_matrix(X)
            X = X.tocsr().astype(np.float32)
            scrub = scr.Scrublet(X, expected_doublet_rate=0.06)
            scores, preds = scrub.scrub_doublets(verbose=False, n_prin_comps=min(30, n - 1),)
            if preds is None:
                preds = scores > 0.25
            adata.obs.loc[mask, "doublet_score"] = scores
            adata.obs.loc[mask, "predicted_doublet"] = np.asarray(preds, dtype=bool)
            adata.obs.loc[mask, "scrublet_tested"] = True
            del scrub, X
        except Exception as e:
            failed.append((g, str(e)[:80]))
    if failed:
        log.warning(f"Scrublet failed/untested for {len(failed)} samples: {failed[:10]}")
    gc.collect()


# ----------------------------------------------------------------------------
# Main per-dataset analysis
# ----------------------------------------------------------------------------
def analyze_dataset(input_path, output_dir):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    stem = input_path.stem
    meta = DATASET_META[stem]
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = fig_dir
    sc.settings.autoshow = False

    log_print(f"\n===== Processing {stem} =====")
    adata = sc.read_h5ad(input_path)
    log_print(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

    # Float32 sparse X
    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    adata.X = adata.X.tocsr().astype(np.float32)
    adata.var_names_make_unique()
    adata.obs_names_make_unique()

    # Gene symbols for QC and markers
    symbols = get_symbols(adata)
    adata.var["symbol_upper"] = symbols.str.upper().values

    # Columns
    patient_col = meta["patient"] if meta["patient"] in adata.obs.columns else None
    platform_col = meta["platform"] if meta["platform"] and meta["platform"] in adata.obs.columns else None
    for c in [patient_col, platform_col]:
        if c is not None:
            adata.obs[c] = adata.obs[c].astype(str).astype("category")

    # ---------------- QC ----------------
    log_print("Step: QC metrics (unnormalized counts)")
    sym = adata.var["symbol_upper"]
    adata.var["mt"] = sym.str.startswith("MT-").values
    adata.var["ribo"] = sym.str.startswith(("RPS", "RPL")).values
    adata.var["hb"] = sym.str.match(r"^HB[ABDEGMQZ]\d*$|^HB[ABDEGMQZ]$").values & ~sym.str.startswith("HBP").values
    has_mt = bool(adata.var["mt"].sum() > 0)
    qc_vars = [v for v in ["mt", "ribo", "hb"] if adata.var[v].sum() > 0]
    sc.pp.calculate_qc_metrics(adata, qc_vars=qc_vars, percent_top=None, log1p=False, inplace=True)
    if "pct_counts_mt" not in adata.obs:
        adata.obs["pct_counts_mt"] = 0.0
    log_print(f"Mito genes: {int(adata.var['mt'].sum())}, ribo: {int(adata.var['ribo'].sum())}, hb: {int(adata.var['hb'].sum())}")

    try:
        sc.pl.violin(adata, ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
                     jitter=0.2 if adata.n_obs < 100000 else False, multi_panel=True,
                     save="_qc_before_filtering.png", show=False)
        plt.close("all")
    except Exception as e:
        log.warning(f"QC violin failed: {e}")

    n0, g0 = adata.n_obs, adata.n_vars
    sc.pp.filter_cells(adata, min_genes=200)
    if has_mt:
        adata = adata[adata.obs["pct_counts_mt"] < 10].copy()
    else:
        log_print("Mitochondrial genes not identifiable: skipping mito filter.")
    sc.pp.filter_genes(adata, min_cells=3)
    log_print(f"Filtering: cells {n0} -> {adata.n_obs}; genes {g0} -> {adata.n_vars}")
    gc.collect()

    # ---------------- Scrublet ----------------
    log_print("Step: Scrublet doublet detection (per sample, raw counts)")
    skey = meta["scrublet_key"] if meta["scrublet_key"] in adata.obs.columns else patient_col
    try:
        run_scrublet(adata, skey)
        scores = adata.obs["doublet_score"].dropna()
        if len(scores) > 0:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.hist(scores, bins=50)
            ax.set_xlabel("Scrublet doublet score")
            ax.set_ylabel("Cells")
            fig.tight_layout()
            fig.savefig(fig_dir / "scrublet_doublet_score_hist.png", dpi=120)
            plt.close(fig)
        ndbl = int(adata.obs["predicted_doublet"].sum())
        ntested = int(adata.obs["scrublet_tested"].sum())
        log_print(f"Scrublet: tested {ntested} cells, predicted doublets {ndbl}; untested {adata.n_obs - ntested}")
        if ndbl > 0:
            adata = adata[~adata.obs["predicted_doublet"].values].copy()
    except Exception as e:
        log.warning(f"Scrublet step failed: {e}; continuing without doublet removal.")
    log_print(f"Cells after doublet removal: {adata.n_obs}")
    gc.collect()

    # ---------------- Normalization ----------------
    log_print("Step: normalize_total (1e4) + log1p")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # ---------------- HVGs ----------------
    log_print("Step: HVG selection (2000, seurat)")
    batch_key = patient_col
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", batch_key=batch_key)
    except Exception as e:
        log.warning(f"HVG with batch_key failed ({e}); retrying without batch_key.")
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
    try:
        sc.pl.highly_variable_genes(adata, save="_hvg.png", show=False)
        plt.close("all")
    except Exception as e:
        log.warning(f"HVG plot failed: {e}")

    all_genes = adata
    adata = all_genes[:, all_genes.var["highly_variable"]].copy()
    adata.raw = all_genes
    del all_genes
    gc.collect()

    # ---------------- Scale + PCA ----------------
    log_print("Step: scale + PCA")
    adata.X = sp.csr_matrix(adata.X, dtype=np.float32)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    adata.X = adata.X.astype(np.float32, copy=False)
    n_pcs = min(50, adata.n_vars - 1, adata.n_obs - 1)
    sc.tl.pca(adata, n_comps=n_pcs, zero_center=True, svd_solver="arpack")
    try:
        sc.pl.pca_variance_ratio(adata, n_pcs=n_pcs, save="_pca_variance.png", show=False)
        plt.close("all")
    except Exception as e:
        log.warning(f"PCA variance plot failed: {e}")

    # Annotation source columns (set early so UMAPs can use them)
    src = meta["label"]
    adata.obs["cell_type_original"] = adata.obs[src].astype(str).values
    adata.obs["cell_type_refined"] = adata.obs["cell_type_original"].values
    adata.obs["annotation_note"] = "original label retained"

    # Combined batch key
    cols = [c for c in [patient_col, platform_col] if c is not None]
    if len(cols) == 2:
        adata.obs["harmony_key"] = (adata.obs[cols[0]].astype(str) + "_" + adata.obs[cols[1]].astype(str)).astype("category")
        hkey = "harmony_key"
    elif len(cols) == 1:
        hkey = cols[0]
    else:
        hkey = None

    n_nb_pcs = min(30, n_pcs)
    color_batch = [c for c in cols]

    # UMAP before Harmony (skipped for very large data to save time/memory)
    if adata.n_obs <= 200000:
        try:
            log_print("Step: UMAP before Harmony")
            sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_nb_pcs, use_rep="X_pca")
            sc.tl.umap(adata)
            sc.pl.umap(adata, color=color_batch, save="_before_harmony.png", show=False)
            plt.close("all")
            del adata.obsm["X_umap"]
        except Exception as e:
            log.warning(f"Pre-Harmony UMAP failed: {e}")

    # ---------------- Harmony ----------------
    rep = "X_pca"
    if hkey is not None and adata.obs[hkey].nunique() > 1:
        try:
            log_print(f"Step: Harmony integration on key '{hkey}'")
            import scanpy.external as sce
            sce.pp.harmony_integrate(adata, key=hkey, basis="X_pca", adjusted_basis="X_pca_harmony")
            rep = "X_pca_harmony"
        except Exception as e:
            log.warning(f"Harmony failed ({e}); falling back to uncorrected PCA.")
    else:
        log.warning("No usable batch key for Harmony; using uncorrected PCA.")

    log_print(f"Step: neighbors + UMAP using {rep}")
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_nb_pcs, use_rep=rep)
    sc.tl.umap(adata)

    # ---------------- Leiden ----------------
    log_print("Step: Leiden clustering (res 0.5)")
    sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2,
                 directed=False, key_added="leiden")
    log_print(f"Clusters: {adata.obs['leiden'].nunique()}")

    # ---------------- Annotation refinement ----------------
    log_print("Step: annotation refinement")
    raw_syms = pd.Series(adata.raw.var["symbol_upper"].values if "symbol_upper" in adata.raw.var
                         else adata.raw.var_names.str.upper(), index=range(adata.raw.n_vars))
    sym_index = {}
    for i, s in enumerate(raw_syms.values):
        sym_index.setdefault(s, i)

    orig = adata.obs["cell_type_original"].astype(str)
    refined = orig.copy()
    note = pd.Series("original label retained", index=adata.obs_names)

    if meta["tumor"]:
        # Published classification: ductal type 2 -> malignant
        m = orig.str.lower().str.contains("ductal") & orig.str.contains("2")
        refined[m] = "Malignant epithelial cells"
        note[m] = "Ductal cell type 2 mapped to malignant epithelial (published classification)"

        scores = {}
        for k, g in MARKERS.items():
            s, n = mean_marker_score(adata, g, sym_index)
            scores[k] = (s, n)
            log_print(f"  marker set {k}: {n}/{len(g)} genes found")

        low = orig.str.lower()
        is_t = low.str.contains(r"\bt cell|t-cell|^t ") & ~low.str.contains("nk")
        is_fib = low.str.contains("fibroblast|stellate")
        is_mye = low.str.contains("macrophage|myeloid|monocyte|dendritic")

        # Per-group thresholds from the data (75th percentile within group, with a floor)
        def thr(s, mask):
            return max(0.3, np.percentile(s[mask], 75)) if mask.sum() > 0 else np.inf

        # T cells: CD8 vs Treg with coherent evidence
        if is_t.sum() > 0:
            s8, n8 = scores["CD8+ T cells"]
            sT, nT = scores["Tregs"]
            mt = is_t.values
            cd8a = mean_marker_score(adata, ["CD8A", "CD8B"], sym_index)[0]
            foxp3 = mean_marker_score(adata, ["FOXP3", "IL2RA", "CTLA4"], sym_index)[0]
            cd4 = mean_marker_score(adata, ["CD4"], sym_index)[0]
            c8 = mt & (cd8a > 0.5) & (cd8a > foxp3) & (s8 > 0.3)
            ct = mt & (foxp3 > 0.5) & (cd8a < 0.2) & (sT > 0.3) & ~c8
            refined[c8] = "CD8+ T cells"
            note[c8] = "T cell with CD8A/CD8B expression in tumor sample"
            refined[ct] = "Tregs"
            note[ct] = "T cell with FOXP3/IL2RA/CTLA4 evidence, CD8 low"
            tumor_ok = mt & ~c8 & ~ct
            note[tumor_ok] = "T cell: insufficient subtype evidence, retained"

        # Fibroblasts/stellate -> CAF (tumor context, coherent ECM markers)
        if is_fib.sum() > 0:
            sf, nf = scores["CAFs"]
            mk = mean_marker_score(adata, ["COL1A1", "COL1A2", "DCN"], sym_index)[0]
            mf = is_fib.values & (mk > 0.5) & (sf > 0.4)
            refined[mf] = "CAFs"
            note[mf] = "Fibroblast/stellate with COL1A1/COL1A2/DCN/LUM/FAP/PDGFRB in tumor sample"
            nf_ = is_fib.values & ~mf
            note[nf_] = "Fibroblast/stellate: weak CAF evidence, retained"

        # Myeloid -> TAM / DC
        if is_mye.sum() > 0:
            mm = is_mye.values
            sTAM = mean_marker_score(adata, ["CD68", "CD163", "MRC1", "MSR1", "C1QA", "C1QB"], sym_index)[0]
            sDC = mean_marker_score(adata, ["CD1C", "FCER1A", "CLEC9A", "CLEC10A", "LAMP3"], sym_index)[0]
            dc = mm & (sDC > 0.4) & (sDC > sTAM)
            tam = mm & (sTAM > 0.5) & (sTAM >= sDC) & ~dc
            refined[dc] = "Dendritic cells"
            note[dc] = "Myeloid with CD1C/FCER1A/CLEC9A/CLEC10A evidence"
            refined[tam] = "TAMs"
            note[tam] = "Myeloid with CD68/CD163/MRC1/C1Q evidence in tumor sample"
            note[mm & ~dc & ~tam] = "Myeloid: insufficient evidence, retained"
    else:
        note[:] = "normal reference dataset: original label retained (no malignant/CAF/TAM assignment)"

    adata.obs["cell_type_refined"] = pd.Categorical(refined.values)
    adata.obs["annotation_note"] = note.values
    changed = (adata.obs["cell_type_original"].astype(str).values !=
               adata.obs["cell_type_refined"].astype(str).values)
    adata.obs["annotation_changed"] = changed
    log_print(f"Annotations changed: {int(changed.sum())} cells")

    ann = (pd.DataFrame({"original": adata.obs["cell_type_original"].astype(str).values,
                         "refined": adata.obs["cell_type_refined"].astype(str).values})
           .value_counts().reset_index(name="n_cells"))
    ann.to_csv(output_dir / "annotation_changes.csv", index=False)

    # ---------------- Markers ----------------
    log_print("Step: rank_genes_groups (Wilcoxon, raw)")
    try:
        sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True)
        res = sc.get.rank_genes_groups_df(adata, group=None)
        res = res.groupby("group", observed=True).head(10)
        res.to_csv(fig_dir / "cluster_markers.csv", index=False)
    except Exception as e:
        log.warning(f"Marker ranking failed: {e}")

    # ---------------- Figures ----------------
    log_print("Step: figures")
    colors = ["leiden", "cell_type_original", "cell_type_refined"] + color_batch
    try:
        sc.pl.umap(adata, color=colors, save="_after_integration.png", show=False)
        plt.close("all")
    except Exception as e:
        log.warning(f"UMAP plot failed: {e}")

    try:
        dot_genes = {}
        for k, g in MARKERS.items():
            present = [x for x in g if x in sym_index]
            if present:
                dot_genes[k] = present
        # dotplot needs raw var_names; map symbols to raw var names if needed
        raw_names = adata.raw.var_names
        name_map = {s: raw_names[i] for s, i in sym_index.items()}
        dg = {k: [name_map[x] for x in v] for k, v in dot_genes.items()}
        if dg:
            sc.pl.dotplot(adata, dg, groupby="cell_type_refined", use_raw=True,
                          save="_refinement_markers.png", show=False)
            plt.close("all")
    except Exception as e:
        log.warning(f"Dotplot failed: {e}")

    # ---------------- Save ----------------
    log_print("Step: saving annotated h5ad")
    for c in adata.obs.columns:
        if adata.obs[c].dtype == object:
            adata.obs[c] = adata.obs[c].astype(str)
    adata.write_h5ad(output_dir / f"{stem}_annotated.h5ad", compression="gzip")
    log_print(f"Saved {stem}: {adata.n_obs} cells, {adata.n_vars} HVGs")

    del adata
    gc.collect()


# ----------------------------------------------------------------------------
# Run all datasets sequentially and independently
# ----------------------------------------------------------------------------
for path in INPUT_FILES:
    out_dir = OUTPUT_ROOT / path.stem
    try:
        analyze_dataset(path, out_dir)
    except Exception as exc:
        log.error(f"Dataset {path.name} failed: {exc}")
    plt.close("all")
    gc.collect()

log_print("\nAll datasets processed.")
