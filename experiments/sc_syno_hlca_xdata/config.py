"""
Config for sc-SynO cross-dataset transfer on HLCA.
  Reference : Nawijn_2021        (70,402 cells, 138 ionocytes, 10x 3' v2, fresh)
  Query     : Seibold_2020_10Xv3 (21,466 cells,  75 ionocytes, 10x 3' v3, frozen)
  Target    : Ionocyte  (0.196% in ref, 0.349% in query)
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple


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

    # ── Feature selection ──────────────────────────────────────────────
    n_features_list: Tuple[int, ...] = (20, 50)

    # ── LoRAS (n_min=138 > 100 → k=30) ───────────────────────────────
    shuffle_seed:     int   = 93
    loras_k:          int   = 30
    loras_shadow:     int   = 100
    loras_sigma:      float = 0.005
    loras_num_afcomb: int   = 50

    # ── Output ────────────────────────────────────────────────────────
    output_dir:   str = "outputs/results/sc_syno_hlca_xdata"
    results_file: str = "outputs/results/sc_syno_hlca_xdata/results.csv"
    metrics_file: str = "outputs/results/sc_syno_hlca_xdata/metrics.csv"
