"""
Config for ScRareVI cross-dataset transfer on HLCA (Human Lung Cell Atlas).
  Reference : Nawijn_2021        (70,402 cells, 138 ionocytes, 10x 3' v2, fresh)
  Query     : Seibold_2020_10Xv3 (21,466 cells,  75 ionocytes, 10x 3' v3, frozen)
  Target    : Ionocyte

Domain gap: sequencing chemistry (3' v2 → 3' v3) + preservation (fresh → frozen).
Both datasets share the same 27,402-gene space — no gene alignment needed.

Rejection gates (dist_quantile / density_quantile) are disabled for cross-dataset
transfer, consistent with the pancreas Baron→Segerstolpe experiment.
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
    label_col:    str = "ann_finest_level"
    target_label: str = "Ionocyte"

    # ── scVI ──────────────────────────────────────────────────────────
    n_latent:    int = 20
    n_layers:    int = 2
    max_epochs:  int = 100
    accelerator: str = "auto"

    # ── ScRareVI pipeline ─────────────────────────────────────────────
    oversampling:     str           = "loras"
    classifier:       str           = "lr"
    calibration:      Optional[str] = None
    cal_fraction:     float = 0.2
    prob_threshold:   float = 0.5
    dist_quantile:    Optional[float] = None   # disabled: cross-dataset domain shift
    density_quantile: Optional[float] = None
    random_state:     int = 42

    # ── Output ────────────────────────────────────────────────────────
    output_dir:       str = "outputs/results/scrarevi_hlca_xdata"
    metrics_file:     str = "outputs/results/scrarevi_hlca_xdata/metrics.csv"
    predictions_file: str = "outputs/results/scrarevi_hlca_xdata/predictions.csv"
