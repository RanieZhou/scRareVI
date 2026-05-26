"""
Data loaders for the Baron→Segerstolpe cross-dataset experiment.

Both h5ad files already carry raw integer counts in .layers['counts'].
We cast to float32 (scVI requirement) without modifying any file on disk.

Segerstolpe quality filter: cells with single.cell.well.quality == 'not OK'
are excluded by default (128 out of 3514 cells).
"""

from __future__ import annotations
import numpy as np
import anndata as ad


def load_baron_ref(cfg) -> ad.AnnData:
    """
    Load Baron pancreas as reference.
    Returns AnnData with layers['counts'] (float32).
    """
    print(f"Loading reference: {cfg.ref_file}")
    adata = ad.read_h5ad(cfg.ref_file)

    # Cast to float32 in-place (scVI needs float, not int64)
    _cast_counts_to_float32(adata, cfg.counts_layer)

    n_eps = (adata.obs[cfg.ref_label_col] == cfg.target_label).sum()
    print(f"  Baron: {adata.shape}  |  '{cfg.target_label}': {n_eps} cells")
    return adata


def load_segerstolpe_query(cfg) -> ad.AnnData:
    """
    Load Segerstolpe pancreas as query.

    Applies quality filter: removes cells where quality_col is in quality_exclude.
    Returns AnnData with layers['counts'] (float32).

    The ground-truth rare label is cfg.query_target_label ('gamma cell').
    Callers convert this to a binary y_true array for metric computation.
    """
    print(f"Loading query: {cfg.query_file}")
    adata = ad.read_h5ad(cfg.query_file)

    # Quality filter
    before = adata.n_obs
    if cfg.quality_col in adata.obs.columns and cfg.quality_exclude:
        keep = ~adata.obs[cfg.quality_col].isin(cfg.quality_exclude)
        adata = adata[keep].copy()
    after = adata.n_obs
    print(f"  Quality filter: {before} → {after} cells "
          f"(removed {before - after} '{cfg.quality_exclude[0]}' cells)")

    _cast_counts_to_float32(adata, cfg.counts_layer)

    n_eps = (adata.obs[cfg.query_label_col] == cfg.query_target_label).sum()
    print(f"  Segerstolpe: {adata.shape}  |  '{cfg.query_target_label}': {n_eps} cells")
    return adata


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _cast_counts_to_float32(adata: ad.AnnData, layer: str) -> None:
    """Cast adata.X and layers[layer] to float32 in-place."""
    import scipy.sparse as sp

    def _to_f32(mat):
        if sp.issparse(mat):
            return mat.astype(np.float32)
        return np.array(mat, dtype=np.float32)

    adata.X = _to_f32(adata.X)
    if layer in adata.layers:
        adata.layers[layer] = _to_f32(adata.layers[layer])
