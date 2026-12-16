import numpy as np, scanpy as sc, scipy.sparse as sp

GENES = ['MUC1','GPC1','EPCAM','KRT19','CD274','PDCD1','FOXP3','CD8A']
for p in ['processed_data/dataset_3_immune_celltypist.h5ad',
          'processed_data/human_cell_landscape_immune_celltypist.h5ad',
          'processed_data/Pancreas_Automatic_cell_type_immune_celltypist.h5ad',
          ]:
    a = sc.read_h5ad(p, backed='r')
    x = a.X[:2000]
    x = x.data if sp.issparse(x) else np.asarray(x).ravel()
    print(p)
    print('  X max', x.max(), '| integer-valued', bool(np.allclose(x, np.round(x))),
          '| has raw', a.raw is not None)
    names = a.var['SYMBOL'] if 'SYMBOL' in a.var else (
            a.var['feature_name'] if 'feature_name' in a.var else a.var_names.to_series())
    present = set(names.astype(str))
    print('  markers in var:', [g for g in GENES if g in present])
    print('  markers absent from var:', [g for g in GENES if g not in present])