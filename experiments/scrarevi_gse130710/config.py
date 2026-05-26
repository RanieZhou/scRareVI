"""
Config for ScRareVI on GSE130710 (Linscheid et al. 2019 cardiac cell atlas).

The 3-fold CV protocol matches the sc-SynO baseline (shuffle_seed=93,
Macrophages as minority) so the two methods can be compared directly on
`outputs/results/scrarevi_gse130710/` vs `outputs/results/sc_syno_gse130710_results.csv`.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    normdata_file: str = "data/GSE130710/GSE130710_normdata.csv.gz"
    metadata_file: str = "data/GSE130710/GSE130710_metadata.csv.gz"
    ncount_col:    str = "nCount_RNA"
    scale_factor:  float = 1e4

    # ── Labels ─────────────────────────────────────────────────────────
    label_col:    str = "clustAnnot"
    target_label: str = "Macrophages"

    # ── CV ─────────────────────────────────────────────────────────────
    n_folds:      int = 3
    shuffle_seed: int = 93

    # ── scVI ──────────────────────────────────────────────────────────
    n_latent:    int = 20
    n_layers:    int = 2
    max_epochs:  int = 200
    counts_layer: str = "counts"
    # 'auto' picks mps > cuda > cpu; pass 'cpu' to force CPU (e.g. for
    # debugging or reproducibility across machines).
    accelerator: str = "auto"

    # ── ScRareVI pipeline ─────────────────────────────────────────────
    oversampling:     str = "loras"      # 'none'|'random'|'smote'|'loras'|'posterior_loras'
    classifier:       str = "lr"         # 'lr'|'knn'|'rf'
    calibration:      Optional[str] = None  # None|'isotonic'|'sigmoid'
    cal_fraction:     float = 0.2
    prob_threshold:   float = 0.5
    dist_quantile:    float = 0.95
    density_quantile: float = 0.05

    # ── Output ────────────────────────────────────────────────────────
    output_dir:           str = "outputs/results/scrarevi_gse130710"
    metrics_file:         str = "outputs/results/scrarevi_gse130710/per_fold_metrics.csv"
    predictions_file:     str = "outputs/results/scrarevi_gse130710/per_cell_predictions.csv"
    counts_reconstruction_check_file: str = (
        "outputs/results/scrarevi_gse130710/reverse_normalization_check.txt"
    )
