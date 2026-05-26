"""
Config for ScRareVI cross-dataset transfer:
  Reference : Baron human pancreas  (baron_human_pancreas.h5ad)
  Query     : Segerstolpe human pancreas (segerstolpe_human_pancreas.h5ad)
  Target    : gamma cells

Baron has 255 gamma cells (label='gamma').
Segerstolpe has 197 gamma cells (cell.type='gamma cell') after quality filtering.

Gene overlap: 18,936 / 20,125 Baron genes; pipeline aligns query genes automatically.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    ref_file:   str = "data/pancreas_benchmark/baron_human_pancreas.h5ad"
    query_file: str = "data/pancreas_benchmark/segerstolpe_human_pancreas.h5ad"
    counts_layer: str = "counts"

    # ── Reference labels ───────────────────────────────────────────────
    ref_label_col: str = "label"
    target_label:  str = "gamma"            # label value in Baron

    # ── Query labels ───────────────────────────────────────────────────
    query_label_col:    str = "cell.type"
    query_target_label: str = "gamma cell"    # label value in Segerstolpe

    # ── Segerstolpe quality filter ─────────────────────────────────────
    quality_col:     str            = "single.cell.well.quality"
    quality_exclude: Tuple[str,...] = ("not OK",)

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
    # Cross-dataset transfer has strong domain shift in the scVI latent space.
    # Reference-calibrated distance/density rejection gates are too strict here;
    # keep only the probability gate for this experiment.
    dist_quantile:    Optional[float] = None
    density_quantile: Optional[float] = None
    random_state:     int   = 42

    # ── Output ────────────────────────────────────────────────────────
    output_dir:       str = "outputs/results/scrarevi_pancreas_xdata"
    metrics_file:     str = "outputs/results/scrarevi_pancreas_xdata/metrics.csv"
    predictions_file: str = "outputs/results/scrarevi_pancreas_xdata/predictions.csv"
