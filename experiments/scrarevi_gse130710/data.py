"""
Reconstruct raw integer counts from the log-normalized GSE130710 matrix.

The reverse formula  raw = round(expm1(norm) * nCount_RNA / scale_factor)
recovers integer counts exactly on this dataset (residual error = 0 per the
audit report). scVI requires raw counts, so we reconstruct them in-memory
without modifying any data file on disk.
"""

from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import anndata as ad


def load_gse130710_as_counts(cfg) -> ad.AnnData:
    """
    Returns an AnnData with:
      - .X            : reconstructed integer counts (float32, n_cells × n_genes)
      - .layers['counts'] : same matrix (explicit name expected by scvi-tools)
      - .obs[label_col]   : per-cell cluster annotation (clustAnnot)
      - .obs[ncount_col]  : original library size from the metadata
    """
    print(f"Loading {cfg.normdata_file}...")
    norm = pd.read_csv(cfg.normdata_file, index_col=0)   # genes × cells
    print(f"  log-normalized matrix: {norm.shape} (genes × cells)")

    print(f"Loading {cfg.metadata_file}...")
    meta = pd.read_csv(cfg.metadata_file)
    cell_ids = norm.columns.tolist()
    meta_indexed = meta.set_index("cell_ID").reindex(cell_ids)
    if meta_indexed[cfg.label_col].isna().any():
        raise ValueError("Some cells in normdata are not present in metadata.")
    if meta_indexed[cfg.ncount_col].isna().any():
        raise ValueError(f"Metadata column '{cfg.ncount_col}' is missing for some cells.")

    # Reverse normalization: raw = round(expm1(norm) * nCount / scale_factor)
    nC = meta_indexed[cfg.ncount_col].values.astype(np.float64)
    norm_mat = norm.values.astype(np.float64)            # (genes, cells)
    raw = np.expm1(norm_mat) * nC[None, :] / cfg.scale_factor
    raw_int = np.rint(raw)

    # Sanity check: per-cell column sum should equal nCount_RNA up to rounding.
    col_sums = raw_int.sum(axis=0)
    max_err  = float(np.max(np.abs(col_sums - nC)))
    mean_err = float(np.mean(np.abs(col_sums - nC)))
    print(f"  reverse-normalization check: max |col_sum - nCount| = {max_err:.3f}, "
          f"mean = {mean_err:.6f}")
    if max_err > 5.0:
        warnings.warn(
            f"Reverse-normalization residual unexpectedly large ({max_err:.3f}); "
            f"counts may be incorrect.",
            RuntimeWarning,
        )

    X = raw_int.T.astype(np.float32)                     # cells × genes
    adata = ad.AnnData(
        X   = X,
        obs = pd.DataFrame({
            cfg.label_col : meta_indexed[cfg.label_col].astype(str).values,
            cfg.ncount_col: nC,
        }, index=cell_ids),
        var = pd.DataFrame(index=norm.index.tolist()),
    )
    adata.layers[cfg.counts_layer] = X.copy()
    adata.uns["reverse_norm_max_err"] = max_err
    adata.uns["reverse_norm_mean_err"] = mean_err

    print(f"  AnnData: {adata.shape}, layer '{cfg.counts_layer}' attached.")
    return adata
