"""
Config for scANVI cross-dataset transfer on HLCA.
  Reference : Nawijn_2021        (70,402 cells, 138 ionocytes, 10x 3' v2, fresh)
  Query     : Seibold_2020_10Xv3 (21,466 cells,  75 ionocytes, 10x 3' v3, frozen)
  Target    : Ionocyte
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    hlca_file:     str = "data/HLCA/lung.h5ad"
    ref_dataset:   str = "Nawijn_2021"
    query_dataset: str = "Seibold_2020_10Xv3"
    counts_layer:  str = "counts"

    # ── Labels ─────────────────────────────────────────────────────────
    label_col:          str = "ann_finest_level"
    target_label:       str = "Ionocyte"
    unlabeled_category: str = "Unknown"
    label_col_name:     str = "_scanvi_label"

    # ── scVI / scANVI ─────────────────────────────────────────────────
    n_latent:      int = 20
    n_layers:      int = 2
    scvi_epochs:   int = 100
    scanvi_epochs: int = 20
    query_epochs:  int = 100
    accelerator:   str = "auto"
    random_state:  int = 42

    # ── Prediction ────────────────────────────────────────────────────
    prob_threshold: float = 0.5

    # ── Output ────────────────────────────────────────────────────────
    output_dir:       str = "outputs/results/scanvi_hlca_xdata"
    metrics_file:     str = "outputs/results/scanvi_hlca_xdata/metrics.csv"
    predictions_file: str = "outputs/results/scanvi_hlca_xdata/predictions.csv"
