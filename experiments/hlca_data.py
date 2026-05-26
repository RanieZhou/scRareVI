"""
Shared data loading for HLCA (Human Lung Cell Atlas) experiments.

lung.h5ad integrates 14 datasets into one file:
  adata.X        : log-normalized float32  (for sc-SynO, scCAD)
  adata.raw.X    : raw integer counts as float32  (for scRareVI, scANVI)
  obs['dataset'] : dataset identifier (14 labs)
  obs['ann_finest_level']: finest cell-type annotation (contains 'Ionocyte')

All 14 datasets share the same 27,402-gene space — no gene alignment needed.

Reference  : Nawijn_2021        (70,402 cells, 138 ionocytes, 10x 3' v2, fresh)
Query      : Seibold_2020_10Xv3 (21,466 cells,  75 ionocytes, 10x 3' v3, frozen)
Domain gap : assay version (v2→v3) + preservation (fresh→frozen)

Pre-extracted files (must exist — run scripts/extract_hlca_subsets.py once):
    data/HLCA/nawijn_2021.h5ad
    data/HLCA/seibold_2020_10xv3.h5ad
"""

from __future__ import annotations
import os
import numpy as np
import scipy.sparse as sp
import anndata as ad

HLCA_FILE    = "data/HLCA/lung.h5ad"
LABEL_COL    = "ann_finest_level"
TARGET_LABEL = "Ionocyte"
DONOR_COL    = "donor_id"
DATASET_COL  = "dataset"

REF_DATASET   = "Nawijn_2021"
QUERY_DATASET = "Seibold_2020_10Xv3"

# Pre-extracted subset files (produced by scripts/extract_hlca_subsets.py).
# Keys must match the dataset names used in obs['dataset'].
_SUBSET_FILES: dict[str, str] = {
    "Nawijn_2021":        "data/HLCA/nawijn_2021.h5ad",
    "Seibold_2020_10Xv3": "data/HLCA/seibold_2020_10xv3.h5ad",
}


def load_hlca_subset(
    dataset_name: str,
    hlca_file: str = HLCA_FILE,       # kept for API compatibility, not used
    add_raw_counts_layer: bool = True,
    counts_layer_name: str = "counts",
) -> ad.AnnData:
    """
    Load one dataset from a pre-extracted h5ad file.

    Pre-extracted files must exist (run scripts/extract_hlca_subsets.py once).
    Raises FileNotFoundError if the file is missing.

    Returns AnnData with:
      .X                     : log-normalized expression (float32)
      .layers['counts']      : raw integer counts (float32) if add_raw_counts_layer
      .obs[LABEL_COL]        : finest cell-type label (e.g. 'Ionocyte')
      .obs[DONOR_COL]        : donor identifier
    All 27,402 genes retained (same space across datasets).
    """
    subset_path = _SUBSET_FILES.get(dataset_name)
    if subset_path is None:
        raise KeyError(
            f"No pre-extracted file registered for '{dataset_name}'. "
            f"Known datasets: {list(_SUBSET_FILES)}"
        )
    if not os.path.exists(subset_path):
        raise FileNotFoundError(
            f"Pre-extracted file not found: {subset_path}\n"
            f"Run `python scripts/extract_hlca_subsets.py` first."
        )

    print(f"Loading '{dataset_name}' from {subset_path} …")
    adata_sub = ad.read_h5ad(subset_path)

    if add_raw_counts_layer:
        if counts_layer_name not in adata_sub.layers:
            if "counts" in adata_sub.layers and counts_layer_name != "counts":
                # rename the default layer produced by the extraction script
                adata_sub.layers[counts_layer_name] = adata_sub.layers.pop("counts")
            else:
                # rebuild from raw as fallback
                _attach_raw_counts(adata_sub, counts_layer_name)

    _print_summary(adata_sub, dataset_name)
    return adata_sub


def _attach_raw_counts(adata_sub: ad.AnnData, layer_name: str) -> None:
    """Copy raw.X into adata_sub.layers[layer_name] as float32."""
    raw_X = adata_sub.raw.X
    if sp.issparse(raw_X):
        raw_X = raw_X.astype(np.float32)
    else:
        raw_X = np.asarray(raw_X, dtype=np.float32)
    adata_sub.layers[layer_name] = raw_X


def _print_summary(adata_sub: ad.AnnData, dataset_name: str) -> None:
    n_ion = (adata_sub.obs[LABEL_COL] == TARGET_LABEL).sum()
    n_tot = adata_sub.n_obs
    assay  = adata_sub.obs["assay"].value_counts().index[0]
    frozen = adata_sub.obs["fresh_or_frozen"].value_counts().index[0]
    donors = adata_sub.obs[DONOR_COL].nunique()
    print(f"  {dataset_name}: {n_tot:,} cells | {TARGET_LABEL}: {n_ion} "
          f"({n_ion/n_tot*100:.3f}%) | {assay} | {frozen} | {donors} donors")


def load_ref_and_query(
    hlca_file: str = HLCA_FILE,
    ref_dataset: str = REF_DATASET,
    query_dataset: str = QUERY_DATASET,
    counts_layer_name: str = "counts",
):
    """Convenience: load both ref and query in one call."""
    adata_ref   = load_hlca_subset(ref_dataset,   hlca_file,
                                   add_raw_counts_layer=True,
                                   counts_layer_name=counts_layer_name)
    adata_query = load_hlca_subset(query_dataset, hlca_file,
                                   add_raw_counts_layer=True,
                                   counts_layer_name=counts_layer_name)
    return adata_ref, adata_query
