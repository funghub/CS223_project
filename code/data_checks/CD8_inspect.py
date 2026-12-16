import h5py
import pandas as pd
from pathlib import Path
try:
    from anndata.io import read_elem            # anndata >= 0.11
except Exception:
    from anndata.experimental import read_elem  # older anndata

for p in ['processed_data/dataset_3_immune_celltypist.h5ad',
          'processed_data/human_cell_landscape_immune_celltypist.h5ad',
          'processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad',
          ]:
    with h5py.File(p, "r") as f:
        obs = read_elem(f["obs"])
    print(p); print(obs["cell_type_immune_refined"].value_counts(), "\n")