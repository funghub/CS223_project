import h5py
import pandas as pd
from pathlib import Path
try:
    from anndata.io import read_elem            # anndata >= 0.11
except Exception:
    from anndata.experimental import read_elem  # older anndata

with h5py.File("processed_data/human_cell_landscape_at single_cell_level_annotated.h5ad", "r") as f:
    obs = read_elem(f["obs"])
for c in ["tissue", "Organ_cell_lineage", "donor_id"]:
    print(c, obs[c].nunique()); print(obs[c].value_counts().head(25), "\n")
pan = obs[obs["tissue"].astype(str).str.contains("pancrea", case=False)]
print(len(pan), pan["cell_type"].value_counts().head(20))

for p in ['processed_data/dataset_3_immune_celltypist.h5ad',
          'processed_data/human_cell_landscape_immune_celltypist.h5ad',
          'processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad']:
    with h5py.File(p, "r") as f:
        obs = read_elem(f["obs"])
    print(p)
    if "harmony_key" in obs: print("  harmony_key unique:", obs["harmony_key"].nunique())
    print("  doublet_score NaN:", obs["doublet_score"].isna().sum(),
          " predicted_doublet:", obs["predicted_doublet"].value_counts().to_dict())
    print(obs["cluster_cell_type"].value_counts().head(20))