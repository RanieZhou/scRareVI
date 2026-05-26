"""
One-time script: extract Nawijn_2021 and Seibold_2020_10Xv3 from lung.h5ad
and save as standalone h5ad files so downstream experiments load fast.

Usage (from project root):
    python scripts/extract_hlca_subsets.py

Output:
    data/HLCA/nawijn_2021.h5ad        (~70,402 cells)
    data/HLCA/seibold_2020_10xv3.h5ad (~21,466 cells)
"""

from __future__ import annotations
import os
import sys
import time

import anndata as ad
import numpy as np
import scipy.sparse as sp

HLCA_FILE    = "data/HLCA/lung.h5ad"
OUTPUT_DIR   = "data/HLCA"
DATASET_COL  = "dataset"

SUBSETS = {
    "Nawijn_2021":        "nawijn_2021.h5ad",
    "Seibold_2020_10Xv3": "seibold_2020_10xv3.h5ad",
}


def main():
    print(f"Opening {HLCA_FILE} in backed mode …")
    t0 = time.time()
    adata = ad.read_h5ad(HLCA_FILE, backed="r")
    print(f"  Opened in {time.time()-t0:.1f}s  |  total cells: {adata.n_obs:,}")

    for dataset_name, out_fname in SUBSETS.items():
        out_path = os.path.join(OUTPUT_DIR, out_fname)
        if os.path.exists(out_path):
            print(f"\n[SKIP] {out_path} already exists.")
            continue

        print(f"\nExtracting '{dataset_name}' …")
        t1 = time.time()
        mask = adata.obs[DATASET_COL] == dataset_name
        if not mask.any():
            print(f"  WARNING: '{dataset_name}' not found — skipping.")
            continue

        # Materialise subset into memory
        adata_sub = adata[mask].to_memory()
        n_cells = adata_sub.n_obs
        print(f"  {n_cells:,} cells loaded in {time.time()-t1:.1f}s")

        # Attach raw counts as a layer for convenience
        raw_X = adata_sub.raw.X
        if sp.issparse(raw_X):
            raw_X = raw_X.astype(np.float32)
        else:
            raw_X = np.asarray(raw_X, dtype=np.float32)
        adata_sub.layers["counts"] = raw_X

        print(f"  Writing → {out_path} …")
        t2 = time.time()
        adata_sub.write_h5ad(out_path, compression="gzip")
        print(f"  Done in {time.time()-t2:.1f}s  |  file size: "
              f"{os.path.getsize(out_path)/1e9:.2f} GB")

    adata.file.close()
    print(f"\nAll done. Total elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
