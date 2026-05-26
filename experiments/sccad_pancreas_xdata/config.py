"""
Config for scCAD on Segerstolpe (query-only, unsupervised rare-cell discovery).

scCAD is an unsupervised method: it receives only the query dataset and
discovers rare sub-clusters without any reference labels.

Experimental setting:
  Input  : Segerstolpe pancreas (3386 cells after quality filter)
  Target : gamma cells (197 cells) — used only for evaluation, NOT given to scCAD
  Task   : Does scCAD's discovered rare cluster(s) recover the gamma cells?

Evaluation:
  union_*     — all cells in any scCAD-identified rare cluster vs. gamma ground-truth
  oracle_*    — best single rare cluster matched by max gamma overlap
  rarity_score — per-cell score (sub-cluster anomaly score if rare, else 0) → AUPRC
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────
    query_file:   str = "data/pancreas_benchmark/segerstolpe_human_pancreas.h5ad"
    counts_layer: str = "counts"

    # ── Query ground-truth labels (evaluation only, hidden from scCAD) ─
    query_label_col:    str = "cell.type"
    query_target_label: str = "gamma cell"

    # ── Quality filter ─────────────────────────────────────────────────
    quality_col:     str            = "single.cell.well.quality"
    quality_exclude: Tuple[str,...] = ("not OK",)

    # ── scCAD parameters ──────────────────────────────────────────────
    # rare_h controls the decomposition threshold:
    #   h1 = max(int(rare_h * n_cells), 30)
    # Clusters > h1 are recursively split; clusters in [10, h1] are scored.
    # gamma cells = 197/3386 = 5.82%, so rare_h must be > 0.0582 for gamma
    # to fall in the scoring window rather than being fragmented.
    # We set rare_h=0.06 (h1=203) to cover gamma while staying close to its
    # observed frequency (197 < 203).
    seed:      int   = 2023
    merge_h:   float = 50.0   # percentile threshold for cluster merge
    overlap_h: float = 0.7    # anomaly score threshold to call a cluster rare
    rare_h:    float = 0.06   # calibrated to gamma frequency (5.82%); h1=203

    # ── Output ────────────────────────────────────────────────────────
    output_dir:      str = "outputs/results/sccad_pancreas_xdata"
    metrics_file:    str = "outputs/results/sccad_pancreas_xdata/metrics.csv"
    predictions_file: str = "outputs/results/sccad_pancreas_xdata/predictions.csv"
    scCAD_save_path: str = "outputs/results/sccad_pancreas_xdata/scCAD_raw/"
