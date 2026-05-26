"""
Config for sc-SynO cross-dataset transfer:
  Reference : Baron human pancreas  (baron_human_pancreas.h5ad)
  Query     : Segerstolpe human pancreas (segerstolpe_human_pancreas.h5ad)
  Target    : gamma cells

Baron:       255 gamma cells / 8314 other  (imbalance ~32.6:1)
Segerstolpe: 197 gamma cells / 3189 other  (after quality filter)

Gene overlap: 18,936 shared genes (sc-SynO operates on log-normalised counts,
not scVI latent space, so gene alignment is done explicitly here).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    ref_file:     str = "data/pancreas_benchmark/baron_human_pancreas.h5ad"
    query_file:   str = "data/pancreas_benchmark/segerstolpe_human_pancreas.h5ad"
    counts_layer: str = "counts"

    # ── Reference labels ───────────────────────────────────────────────
    ref_label_col: str = "label"
    target_label:  str = "gamma"          # label value in Baron

    # ── Query labels ───────────────────────────────────────────────────
    query_label_col:    str = "cell.type"
    query_target_label: str = "gamma cell"  # label value in Segerstolpe

    # ── Segerstolpe quality filter ─────────────────────────────────────
    quality_col:     str           = "single.cell.well.quality"
    quality_exclude: Tuple[str, ...] = ("not OK",)

    # ── Feature selection ──────────────────────────────────────────────
    # sc-SynO paper reports results for top-20 and top-50 HVGs.
    n_features_list: Tuple[int, ...] = (20, 50)

    # ── LoRAS params ───────────────────────────────────────────────────
    # n_min=255 > 100  →  k=30 (follows sc-SynO proCM notebook convention)
    shuffle_seed:     int   = 93     # from original sc-SynO notebooks
    loras_k:          int   = 30
    loras_shadow:     int   = 100
    loras_sigma:      float = 0.005
    loras_num_afcomb: int   = 50

    # ── Output ────────────────────────────────────────────────────────
    output_dir:   str = "outputs/results/sc_syno_pancreas_xdata"
    results_file: str = "outputs/results/sc_syno_pancreas_xdata/results.csv"
    metrics_file: str = "outputs/results/sc_syno_pancreas_xdata/metrics.csv"
