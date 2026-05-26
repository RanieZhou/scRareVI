"""
Config for scANVI cross-dataset transfer:
  Reference : Baron human pancreas  (baron_human_pancreas.h5ad)
  Query     : Segerstolpe human pancreas (segerstolpe_human_pancreas.h5ad)
  Target    : gamma cells

Baron:       255 gamma cells / 8314 other  (imbalance ~32.6:1)
Segerstolpe: 197 gamma cells / 3189 other  (after quality filter)

Transfer protocol (scArches-style):
  1. Train scVI on Baron.
  2. Train scANVI from scVI model with Baron gamma/other labels.
  3. Fine-tune query model on Segerstolpe (unlabeled) with frozen classifier.
  4. Predict on Segerstolpe; evaluate against 'gamma cell' ground-truth.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    ref_file:     str = "data/pancreas_benchmark/baron_human_pancreas.h5ad"
    query_file:   str = "data/pancreas_benchmark/segerstolpe_human_pancreas.h5ad"
    counts_layer: str = "counts"

    # ── Reference labels ───────────────────────────────────────────────
    ref_label_col: str = "label"
    target_label:  str = "gamma"         # label value in Baron

    # ── Query labels ───────────────────────────────────────────────────
    query_label_col:    str = "cell.type"
    query_target_label: str = "gamma cell"  # label value in Segerstolpe

    # ── Segerstolpe quality filter ─────────────────────────────────────
    quality_col:     str            = "single.cell.well.quality"
    quality_exclude: Tuple[str,...] = ("not OK",)

    # ── scVI / scANVI ─────────────────────────────────────────────────
    n_latent:       int = 20
    n_layers:       int = 2
    scvi_epochs:    int = 100   # scVI pretraining epochs
    scanvi_epochs:  int = 20    # scANVI fine-tuning epochs on reference
    query_epochs:   int = 100   # query fine-tuning epochs (scArches style)
    accelerator:    str = "auto"
    random_state:   int = 42

    # ── scANVI label scheme ────────────────────────────────────────────
    # Baron cells get 'gamma' or 'other'; Segerstolpe cells get unlabeled_category
    unlabeled_category: str = "Unknown"
    label_col_name:     str = "_scanvi_label"   # added to adata.obs

    # ── Prediction threshold ───────────────────────────────────────────
    prob_threshold: float = 0.5

    # ── Output ────────────────────────────────────────────────────────
    output_dir:      str = "outputs/results/scanvi_pancreas_xdata"
    metrics_file:    str = "outputs/results/scanvi_pancreas_xdata/metrics.csv"
    predictions_file: str = "outputs/results/scanvi_pancreas_xdata/predictions.csv"
