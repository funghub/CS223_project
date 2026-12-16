import scanpy as sc, numpy as np, scipy.sparse as sp

def detected(path, gene, mask_col=None, mask_val=None):
    a = sc.read_h5ad(path, backed='r')
    names = a.var['SYMBOL'] if 'SYMBOL' in a.var else (
            a.var['feature_name'] if 'feature_name' in a.var else a.var_names.to_series())
    hits = np.where(names.astype(str).to_numpy() == gene)[0]
    if len(hits) == 0:
        return f'{gene}: not in var at all'
    rows = (a.obs[mask_col].astype(str).str.lower() == mask_val).to_numpy() if mask_col else slice(None)
    x = a[rows, int(hits[0])].X
    x = x.toarray().ravel() if sp.issparse(x) else np.asarray(x).ravel()
    return f'{gene}: in var, detected in {int((x > 0).sum())} cells'

print(detected('processed_data/human_cell_landscape_immune_celltypist.h5ad', 'PDCD1'))
print(detected('processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad', 'FOXP3', 'tissue', 'pancreas'))
