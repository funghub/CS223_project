import h5py
import pandas as pd
from pathlib import Path

try:
    from anndata.io import read_elem            # anndata >= 0.11
except Exception:
    from anndata.experimental import read_elem  # older anndata

INPUT_FILES = [
    'processed_data/dataset_3_immune_celltypist.h5ad',
    'processed_data/human_cell_landscape_immune_celltypist.h5ad',
    'processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad',
]

CELLTYPE_CANDIDATES = ["Cell_type", "cell_type", "celltype", "cluster_cell_type"]
PATIENT_CANDIDATES  = ["Patient", "patient", "patient_id", "sample"]

GENES = [
    "S100P",
    "CLDN18",
    "CEACAM6",
    "TFF1",
    "MUC1"
    "CD274",
    "PDCD1",
    "TIGIT",
    "HAVCR2",
    "LGALS9",
    "NECTIN2",
    "FXYD3", "C19orf33", "MUC1", "GPC1", "TSPAN1", "LYZ", "C15orf48", "GPRC5A", "FXYD5", "LCN2",
    "S100P", "TMC5", "CRIP1", "NQO1", "CTSE", "TFF1", "CEACAM6", "GPX2", "TFF3", "TFF2", "CLDN18"
]
for data in INPUT_FILES:
    print("\n" + "=" * 80)
    print(data)
    if not Path(data).exists():
        print("  [MISSING FILE] check the path / spelling")
        continue

    with h5py.File(data, "r") as f:
        obs = read_elem(f["obs"])
        obsm_keys = list(f["obsm"].keys()) if "obsm" in f else []
        has_raw = "raw" in f and "X" in f["raw"]
        raw_names = None
        if has_raw:
            rv = read_elem(f["raw"]["var"])
            raw_names = set(rv.index.astype(str))

    print(f"  cells: {obs.shape[0]}   obs columns: {len(obs.columns)}")
    print(f"  obsm keys: {obsm_keys}")
    print(f"  has raw/X: {has_raw}")
    if raw_names is not None:
        print(f"  markers found in raw/var index: {[g for g in GENES if g in raw_names]}")
        print(f"  markers NOT found:              {[g for g in GENES if g not in raw_names]}")

    for label, cands in [("cell-type", CELLTYPE_CANDIDATES), ("patient", PATIENT_CANDIDATES)]:
        present = [c for c in cands if c in obs.columns]
        print(f"\n  {label} candidates present: {present}")
        for c in present:
            print(f"    - {c}: dtype={obs[c].dtype}, n_unique={obs[c].nunique()}, "
                  f"n_missing={obs[c].isna().sum()}")
            print("      top values:", obs[c].value_counts().head(8).to_dict())

    print("\n  all obs columns:", list(obs.columns))