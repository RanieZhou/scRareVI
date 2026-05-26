"""
Load baron_human_pancreas.h5ad for ScRareVI.

X is already raw integer counts (uns['X_name'] == 'counts').
We just attach X as layers['counts'] so the pipeline can find it by name.
"""

from __future__ import annotations
import numpy as np
import anndata as ad


def load_baron_pancreas(cfg) -> ad.AnnData:
    """
    Returns AnnData with:
      - .X                  : raw integer counts (float32, cells × genes)
      - .layers['counts']   : same matrix (name expected by scvi-tools)
      - .obs[label_col]     : cell type label
      - .obs[donor_col]     : donor ID (GSM22307{57-60})
    """
    print(f"Loading {cfg.data_file}...")
    adata = ad.read_h5ad(cfg.data_file)
    print(f"  Loaded: {adata.shape}  (cells × genes)")
    print(f"  Label distribution:")
    print(f"    {adata.obs[cfg.label_col].value_counts().to_dict()}")

    # X is float64 raw counts; cast to float32 for scVI
    import scipy.sparse as sp
    if sp.issparse(adata.X):
        X32 = adata.X.astype(np.float32)
    else:
        X32 = np.array(adata.X, dtype=np.float32)

    adata.X = X32
    adata.layers[cfg.counts_layer] = X32.copy() if not sp.issparse(X32) else X32.copy()

    print(f"  Layer '{cfg.counts_layer}' attached.")
    return adata
