"""
Config for scCAD on Seibold_2020_10Xv3 (query-only, unsupervised).

scCAD receives ONLY the query dataset.
Ionocyte ground-truth is used only for evaluation, never given to scCAD.

Ionocyte frequency in Seibold: 75/21466 = 0.349%
  rare_h=0.01 → h1 = max(int(0.01 * 21466), 30) = 214
  Ionocytes: 75 < 214 → in anomaly-scoring window (default params OK here).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # ── Data (query only) ─────────────────────────────────────────────
    hlca_file:     str = "data/HLCA/lung.h5ad"
    query_dataset: str = "Seibold_2020_10Xv3"
    counts_layer:  str = "counts"

    # ── Evaluation ground-truth (hidden from scCAD) ───────────────────
    label_col:    str = "ann_finest_level"
    target_label: str = "Ionocyte"

    # ── scCAD parameters ──────────────────────────────────────────────
    # ionocyte = 75/21466 = 0.35% → h1 = max(214, 30) = 214 > 75 (OK)
    seed:      int   = 2023
    merge_h:   float = 50.0
    overlap_h: float = 0.7
    rare_h:    float = 0.01   # default; h1=214 covers ionocytes (75 cells)

    # ── Output ────────────────────────────────────────────────────────
    output_dir:       str = "outputs/results/sccad_hlca_xdata"
    metrics_file:     str = "outputs/results/sccad_hlca_xdata/metrics.csv"
    predictions_file: str = "outputs/results/sccad_hlca_xdata/predictions.csv"
    scCAD_save_path:  str = "outputs/results/sccad_hlca_xdata/scCAD_raw/"
