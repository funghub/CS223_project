import matplotlib
matplotlib.use("Agg")

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt
import scanpy as sc
import harmonypy as hm

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "output" / "step1" / "annotation"
DATA_DIR = Path("data")
PROCESSED_DIR = Path("processed_data")

INPUT_FILENAMES = [
    "dataset_3.h5ad",
    "human_cell_landscape_at single_cell_level.h5ad",
    "Pancreas_Automatic_cell_type.h5ad",
]
INPUT_PATHS = [DATA_DIR / f for f in INPUT_FILENAMES]

# Per-dataset metadata keyed by filename stem
DATASET_META = {
    "dataset_3": {
        "patient_col": "Patient",
        "platform_col": None,
        "label_col": "Cell_type",
        "tumor": True,
        "sample_candidates": ["Patient"],
    },
    "Pancreas_Automatic_cell_type": {
        "patient_col": "donor_id",
        "platform_col": "assay",
        "label_col": "Curated_annotation",
        "tumor": False,
        "sample_candidates": ["donor_id"],
    },
    "human_cell_landscape_at single_cell_level": {
        "patient_col": "donor_id",
        "platform_col": "Batch",
        "label_col": "cell_type",
        "subset": ("tissue", ["pancreas"]),
        "tumor": False,
        "sample_candidates": ["donor_id", "Batch"],
    },
}

MARKERS = {
    "CD8 T": ["CD3D", "CD3E", "CD8A", "CD8B"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4"],
    "Fibroblast/CAF": ["COL1A1", "COL1A2", "DCN", "LUM", "FAP"],
    "Macrophage/TAM": ["CD68", "CD163", "C1QA", "C1QB", "CSF1R"],
    "Dendritic": ["CD1C", "FCER1A", "CLEC9A", "CLEC10A"],
}

def log(msg):
    print(msg, flush=True)


def make_var_names_symbols(adata):
    """Use gene symbols as var_names when available (needed for marker lookup)."""
    for col in ["SYMBOL", "feature_name"]:
        if col in adata.var.columns:
            sym = adata.var[col].astype(str).values
            adata.var["ensembl_or_orig_id"] = adata.var_names.values
            adata.var_names = pd.Index(sym)
            adata.var_names_make_unique()
            log(f"  Using var['{col}'] as gene names.")
            return
    adata.var_names_make_unique()


def score_markers_mean(adata, genes):
    """Mean log-normalized expression (from raw) of present genes per cell."""
    present = [g for g in genes if g in adata.raw.var_names]
    if not present:
        return np.zeros(adata.n_obs, dtype=np.float32), present
    X = adata.raw[:, present].X
    if sp.issparse(X):
        m = np.asarray(X.mean(axis=1)).ravel()
    else:
        m = np.asarray(X).mean(axis=1)
    return m.astype(np.float32), present


def analyze_dataset(input_path, output_dir):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    stem = input_path.stem
    meta = DATASET_META[stem]
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sc.settings.figdir = fig_dir
    sc.settings.autoshow = False

    log(f"\n===== Processing {stem} =====")

    # change for less memory load, backed read
    adata = sc.read_h5ad(input_path, backed='r')
    subset = meta.get('subset')
    if subset:
        col, vals = subset
        keep = adata.obs[col].astype(str).str.lower().isin([v.lower() for v in vals]).to_numpy()
        if keep.sum() == 0:
            raise ValueError(f'Subset {subset} matched no cells')
        log(f'  Subsetting to {subset}: {int(keep.sum())} of {adata.n_obs} cells')
        adata = adata[keep].to_memory()
    else:
        adata = adata.to_memory()    
    log(f"Loaded: {adata.n_obs} cells x {adata.n_vars} genes")

    # use raw counts if X has been transformed
    def is_counts(X):
        v = X[:1000]
        v = v.data if sp.issparse(v) else np.asarray(v)
        return v.min() >= 0 and np.allclose(v, np.round(v))

    if not is_counts(adata.X):
        if adata.raw is not None and is_counts(adata.raw.X):
            log("  Using counts from adata.raw")
            adata = adata.raw.to_adata()
        else:
            raise ValueError("No raw counts found in X or raw")

    # Ensure float32 sparse counts
    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    adata.X = adata.X.tocsr().astype(np.float32)
    # Drop heavy unneeded items
    adata.layers.clear() if len(adata.layers) else None
    if adata.raw is not None:
        adata.raw = None

    make_var_names_symbols(adata)

    # Preserve source labels
    label_col = meta["label_col"]
    if label_col in adata.obs.columns:
        adata.obs["cell_type_original"] = adata.obs[label_col].astype(str).values
    else:
        adata.obs["cell_type_original"] = "Unknown"

    # Resolve patient / platform columns
    patient_col = meta["patient_col"] if meta["patient_col"] in adata.obs.columns else None
    platform_col = meta["platform_col"] if meta["platform_col"] in adata.obs.columns else None
    if patient_col and platform_col and patient_col == platform_col:
        platform_col = None

    # ------------------------------------------------------------------
    # QC metrics (from raw counts)
    # ------------------------------------------------------------------
    log("Step: QC metrics")
    names = adata.var_names.astype(str)
    up = pd.Series(names).str.upper()
    adata.var["mt"] = up.str.startswith("MT-").values
    adata.var["ribo"] = up.str.match(r"^RP[SL]\d").values
    adata.var["hb"] = up.str.match(r"^HB[ABDEGMQZ]\d*$").values & ~up.str.startswith("HBEGF").values
    mt_available = bool(adata.var["mt"].sum() > 0)
    log(f"  MT genes: {int(adata.var['mt'].sum())}, ribo: {int(adata.var['ribo'].sum())}, hb: {int(adata.var['hb'].sum())}")
    qc_vars = [k for k in ["mt", "ribo", "hb"] if adata.var[k].sum() > 0]
    sc.pp.calculate_qc_metrics(adata, qc_vars=qc_vars, inplace=True, percent_top=None, log1p=False)

    # QC violin BEFORE filtering
    try:
        keys = ["n_genes_by_counts", "total_counts"]
        if mt_available:
            keys.append("pct_counts_mt")
        sc.pl.violin(adata, keys, jitter=0.2, multi_panel=True, show=False,
                     save=f"_{'qc_before_filtering'}.png")
        plt.close("all")
    except Exception as e:
        log(f"  WARNING: QC violin failed: {e}")

    # ------------------------------------------------------------------
    # Filtering
    # ------------------------------------------------------------------
    n0, g0 = adata.n_obs, adata.n_vars
    log(f"  Before filtering: {n0} cells, {g0} genes")
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    if mt_available:
        adata = adata[adata.obs["pct_counts_mt"] < 10].copy()
    else:
        log("  Mitochondrial genes not identifiable: skipping MT filter.")
    log(f"  After filtering: {adata.n_obs} cells, {adata.n_vars} genes")
    gc.collect()

    # ------------------------------------------------------------------
    # Doublet detection (scanpy Scrublet, per sample, raw counts)
    # ------------------------------------------------------------------
    log("Step: Scrublet doublet detection")

    #check if raw counts
    X = adata.X[:1000]
    vals = X.data if hasattr(X, "data") else np.asarray(X)
    log(f"  X min={vals.min()}, max={vals.max()}")
    if vals.min() < 0 or not np.allclose(vals, np.round(vals)):
        raise ValueError("adata.X does not look like raw counts")

    import skimage
    sample_col = next((c for c in meta["sample_candidates"] if c in adata.obs.columns), None)
    if sample_col is None:
        log("  WARNING: no sample column found, treating all cells as one sample")
        groups = {"all": np.arange(adata.n_obs)}
    else:
        codes = adata.obs[sample_col].astype(str).values
        groups = {s: np.where(codes == s)[0] for s in np.unique(codes)}

    scores = np.full(adata.n_obs, np.nan, dtype=np.float32)
    preds = np.array(["untested"] * adata.n_obs, dtype=object)
    failed = []
    for s, idx in groups.items():
        if len(idx) < 100:
            failed.append(s)
            continue
        try:
            sub = sc.AnnData(adata.X[idx].astype(np.float32))
            sc.pp.scrublet(
                sub,
                expected_doublet_rate=0.06,
                n_prin_comps=min(30, max(2, len(idx) // 10)),
                verbose=False,
            )
            scores[idx] = sub.obs["doublet_score"].values
            if "predicted_doublet" not in sub.obs or sub.obs["predicted_doublet"].isna().any():
                log(f"  WARNING: no doublet threshold found for sample {s}")
                failed.append(s)
                continue
            preds[idx] = np.where(sub.obs["predicted_doublet"].astype(bool), "True", "False")
            del sub
        except Exception as e:
            log(f"  WARNING: Scrublet failed for sample {s}: {e}")
            failed.append(s)
        gc.collect()

    if len(failed) == len(groups):
        raise RuntimeError("Doublet detection failed for every sample")

    adata.obs["doublet_score"] = scores
    adata.obs["predicted_doublet"] = pd.Categorical(preds)
    log(f"  Untested samples: {len(failed)}")

    valid = ~np.isnan(scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.hist(scores[valid], bins=50)
    ax.set_xlabel("Doublet score")
    ax.set_ylabel("Cells")
    ax.set_title("Scrublet doublet scores")
    fig.savefig(fig_dir / "scrublet_doublet_score_hist.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    is_doublet = preds == "True"
    log(f"  Removing {int(is_doublet.sum())} predicted doublets")
    adata = adata[~is_doublet].copy()
    gc.collect()

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    log("Step: normalization")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # ------------------------------------------------------------------
    # HVGs
    # ------------------------------------------------------------------
    log("Step: HVG selection")
    batch_key = patient_col
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat", batch_key=batch_key)
    except Exception as e:
        log(f"  WARNING: HVG with batch_key failed ({e}); retrying without batch_key")
        sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
    try:
        sc.pl.highly_variable_genes(adata, show=False, save="_hvg.png")
        plt.close("all")
    except Exception as e:
        log(f"  WARNING: HVG plot failed: {e}")

    all_genes = adata
    adata = all_genes[:, all_genes.var["highly_variable"]].copy()
    adata.raw = all_genes
    del all_genes
    gc.collect()

    # ------------------------------------------------------------------
    # Scale + PCA
    # ------------------------------------------------------------------
    log("Step: scaling and PCA")
    if not sp.issparse(adata.X):
        adata.X = sp.csr_matrix(adata.X)
    adata.X = adata.X.astype(np.float32)
    sc.pp.scale(adata, zero_center=False, max_value=10)
    if sp.issparse(adata.X):
        adata.X = adata.X.astype(np.float32)
    n_comps = min(50, adata.n_obs - 1, adata.n_vars - 1)
    sc.tl.pca(adata, n_comps=n_comps, zero_center=True, svd_solver="arpack")
    try:
        sc.pl.pca_variance_ratio(adata, n_pcs=n_comps, log=True, show=False, save="_pca_variance_ratio.png")
        plt.close("all")
    except Exception as e:
        log(f"  WARNING: PCA variance plot failed: {e}")

    # ------------------------------------------------------------------
    # Harmony integration
    # ------------------------------------------------------------------
    log("Step: Harmony integration")
    if patient_col and platform_col:
        adata.obs["harmony_key"] = (adata.obs[patient_col].astype(str) + "_" +
                                    adata.obs[platform_col].astype(str)).astype("category")
        hkey = "harmony_key"
    elif patient_col:
        hkey = patient_col
    elif platform_col:
        hkey = platform_col
    else:
        hkey = None

    n_pcs_use = min(30, n_comps)
    color_batch = [c for c in [patient_col, platform_col] if c]

    # UMAP before Harmony (uncorrected), when feasible
    try:
        sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs_use, use_rep="X_pca")
        sc.tl.umap(adata)
        if color_batch:
            sc.pl.umap(adata, color=color_batch, show=False, save="_before_harmony.png")
            plt.close("all")
    except Exception as e:
        log(f"  WARNING: pre-Harmony UMAP failed: {e}")

    use_rep = "X_pca"
    if hkey is not None and adata.obs[hkey].nunique() > 1:
        try:
            import harmonypy as hm
            ho = hm.run_harmony(adata.obsm["X_pca"], adata.obs, hkey)
            Z = np.asarray(ho.Z_corr)
            if Z.shape[0] != adata.n_obs:  # older harmonypy returns PCs x cells
                Z = Z.T
            adata.obsm["X_pca_harmony"] = Z
            use_rep = "X_pca_harmony"
            log(f"  Harmony applied using key: {hkey}")
        except Exception as e:
            log(f"  WARNING: Harmony failed ({e}); falling back to uncorrected PCA.")
    else:
        log("  No usable batch key; using uncorrected PCA.")

    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs_use, use_rep=use_rep)
    sc.tl.umap(adata)

    # ------------------------------------------------------------------
    # Leiden clustering
    # ------------------------------------------------------------------
    log("Step: Leiden clustering")
    sc.tl.leiden(adata, resolution=0.5, flavor="igraph", n_iterations=2,
                 directed=False, key_added="leiden")
    log(f"  {adata.obs['leiden'].nunique()} clusters")

    # ------------------------------------------------------------------
    # Marker ranking
    # ------------------------------------------------------------------
    log("Step: rank genes by cluster")
    try:
        sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", use_raw=True, key_added="rank_leiden")
        rg = sc.get.rank_genes_groups_df(adata, group=None, key="rank_leiden")
        top = rg.groupby("group", observed=True).head(10)
        top.to_csv(fig_dir / "cluster_markers.csv", index=False)
    except Exception as e:
        log(f"  WARNING: rank_genes_groups failed: {e}")

    # ------------------------------------------------------------------
    # Annotation
    # ------------------------------------------------------------------
    log("Step: annotation")
    # Keep Leiden clusters unchanged; annotate normal and tumor members separately.
    if meta["tumor"] and "CONDITION" in adata.obs.columns:
        conditions = adata.obs["CONDITION"].astype(str).str.strip().str.upper()
        adata.obs["annotation_group"] = adata.obs["leiden"].astype(str) + "_" + conditions
    else:
        conditions = pd.Series("N" if not meta["tumor"] else "Unknown", index=adata.obs_names)
        adata.obs["annotation_group"] = adata.obs["leiden"].astype(str)
        if meta["tumor"]:
            log("  WARNING: CONDITION missing; malignant/CAF/TAM labels disabled.")
    group_info = pd.DataFrame({
        "annotation_group": adata.obs["annotation_group"],
        "leiden": adata.obs["leiden"].astype(str),
        "CONDITION": conditions,
    }).drop_duplicates("annotation_group").set_index("annotation_group")

    # Marker scores per cell from raw
    for ct, genes in MARKERS.items():
        s, present = score_markers_mean(adata, genes)
        adata.obs[f"score_{ct.replace('/', '_')}"] = s
    score_cols = [f"score_{ct.replace('/', '_')}" for ct in MARKERS]
    mean_scores = adata.obs.groupby("annotation_group", observed=True)[score_cols].mean()
    mean_scores.to_csv(output_dir / "cluster_marker_scores.csv")

    props = pd.crosstab(adata.obs["annotation_group"], adata.obs["cell_type_original"], normalize="index")
    props.to_csv(output_dir / "cluster_original_proportions.csv")

    cluster_labels = {}
    for cl in props.index:
        is_tumor = meta["tumor"] and group_info.at[cl, "CONDITION"] == "T"
        row = props.loc[cl]
        dom = row.idxmax()
        frac = row.max()
        dom_l = str(dom).lower()
        sc_row = mean_scores.loc[cl]
        label = None

        if frac < 0.4:
            label = "Uncertain"
        else:
            label = str(dom)
            # dataset_3: malignant epithelial via Ductal cell type 2 enrichment
            if is_tumor:
                duct2 = row[[c for c in row.index if "ductal cell type 2" in str(c).lower()]].sum() \
                    if any("ductal cell type 2" in str(c).lower() for c in row.index) else 0.0
                if duct2 >= 0.5:
                    label = "Malignant epithelial"
                elif any(k in dom_l for k in ["fibroblast", "stellate", "caf"]):
                    label = "CAF" if sc_row["score_Fibroblast_CAF"] > 0 else "Uncertain"
                elif any(k in dom_l for k in ["macrophage", "monocyte", "myeloid"]):
                    if sc_row["score_Dendritic"] > sc_row["score_Macrophage_TAM"]:
                        label = "Dendritic cell"
                    else:
                        label = "TAM"
            else:
                if any(k in dom_l for k in ["macrophage", "monocyte", "myeloid", "dendritic"]):
                    label = "Dendritic cell" if sc_row["score_Dendritic"] > sc_row["score_Macrophage_TAM"] \
                        else "Macrophage"
            # Refine T cells (both tumor and normal)
            if dom_l.startswith(("t cell", "t-cell", "t ", "cd8", "cd4", "treg")):
                treg, cd8 = sc_row["score_Treg"], sc_row["score_CD8 T"]
                if treg > 0.5 * cd8 and treg > 0.3:
                    label = "Treg"
                elif cd8 > 0.3:
                    label = "CD8 T cell"
                else:
                    label = str(dom)
        cluster_labels[cl] = label

    ann = group_info.loc[list(cluster_labels)].reset_index()
    ann["cluster_cell_type"] = ann["annotation_group"].map(cluster_labels)
    ann["n_cells"] = ann["annotation_group"].map(adata.obs["annotation_group"].value_counts())
    ann.to_csv(output_dir / "cluster_annotation.csv", index=False)
    adata.obs["cluster_cell_type"] = adata.obs["annotation_group"].map(cluster_labels).astype("category")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    log("Step: figures")
    try:
        colors = ["leiden", "cell_type_original", "cluster_cell_type"] + color_batch
        if use_rep == "X_pca_harmony":
            sc.pl.umap(adata, color=colors, show=False, save="_after_harmony.png")
        else:
            sc.pl.umap(adata, color=colors, show=False, save="_after.png")
        plt.close("all")
    except Exception as e:
        log(f"  WARNING: UMAP plot failed: {e}")
    try:
        var_dict = {}
        for ct, genes in MARKERS.items():
            present = [g for g in genes if g in adata.raw.var_names]
            if present:
                var_dict[ct] = present
        if var_dict:
            sc.pl.dotplot(adata, var_dict, groupby="cluster_cell_type", use_raw=True,
                          show=False, save="_annotation_markers.png")
            plt.close("all")
    except Exception as e:
        log(f"  WARNING: dotplot failed: {e}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    log("Step: saving")

    for c in adata.obs.columns:
        if adata.obs[c].dtype == object:
            adata.obs[c] = adata.obs[c].astype(str)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_file = PROCESSED_DIR / f"{stem}_annotated.h5ad"
    adata.write_h5ad(out_file, compression="gzip")
    log(f"  Saved {out_file}")

    del adata
    gc.collect()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in INPUT_PATHS:
        out_dir = OUTPUT_DIR / Path(p).stem
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            analyze_dataset(p, out_dir)
        except Exception as e:
            log(f"ERROR processing {p}: {e}")
        gc.collect()
    log("All datasets processed.")


if __name__ == "__main__":
    main()
