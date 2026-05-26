"""
Config for ScRareVI on GSE84133 (Baron et al. 2016 human pancreas).

CV 协议：分层随机 k 折（默认 3 折），所有稀有类型统一使用同一协议以保证可比性。

Target counts in Baron:
  macrophage=55, mast=25, epsilon=18, schwann=13, t_cell=7

max_epochs=100: ablation on GSE130710 showed 100ep ≈ 200ep in quality.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    data_file:    str = "data/pancreas_benchmark/baron_human_pancreas.h5ad"
    counts_layer: str = "counts"

    # ── Labels ─────────────────────────────────────────────────────────
    label_col:    str = "label"
    target_label: str = "macrophage"

    # ── scVI ──────────────────────────────────────────────────────────
    n_latent:    int = 20
    n_layers:    int = 2
    max_epochs:  int = 100
    accelerator: str = "auto"

    # ── ScRareVI pipeline ─────────────────────────────────────────────
    oversampling:     str           = "loras"   # 'none'|'random'|'smote'|'loras'
    classifier:       str           = "lr"      # 'lr'|'knn'|'rf'
    calibration:      Optional[str] = None      # None|'isotonic'|'sigmoid'
    cal_fraction:     float = 0.2
    prob_threshold:   float = 0.5
    dist_quantile:    float = 0.95
    density_quantile: float = 0.05
    random_state:     int   = 42

    # ── Output ────────────────────────────────────────────────────────
    output_dir: str = "outputs/results/scrarevi_gse84133"
