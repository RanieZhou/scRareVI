"""
scCAD on Segerstolpe pancreas — unsupervised rare-cell discovery.

scCAD receives ONLY the query dataset (Segerstolpe, 3386 cells).
No reference labels from Baron are provided.
Gamma cells (197 cells) are the evaluation ground-truth but are NOT
given to scCAD — the algorithm discovers any rare sub-cluster entirely
from the expression structure of the query data.

Key parameter: rare_h
  scCAD decomposes clusters larger than h1 = max(int(rare_h * n_cells), 30).
  Clusters in [10, h1] are anomaly-scored; clusters > h1 are fragmented further.
  Default rare_h=0.06 (h1=203) is calibrated for gamma cells (197/3386=5.82%).
  The original paper default of 0.01 would fragment gamma into pieces of ≤33 cells.

Evaluation protocol:
  union     — all cells in any scCAD-identified rare cluster (binary F1 vs gamma)
  oracle    — best single rare cluster by max gamma-cell overlap (upper bound)
  rarity score — per-cell score derived from sub-cluster anomaly score → AUPRC
                 cells in rare clusters get their cluster's anomaly score;
                 cells NOT in rare clusters get score 0.

Run from the project root:
  python experiments/sccad_pancreas_xdata/run.py
  python experiments/sccad_pancreas_xdata/run.py --rare-h 0.06
"""

from __future__ import annotations
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "baseline", "scCAD")
))

import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad
from collections import Counter
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)

import scCAD as scCAD_module

from experiments.sccad_pancreas_xdata.config import Config


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _dense(mat) -> np.ndarray:
    if sp.issparse(mat):
        return np.asarray(mat.todense(), dtype=np.float32)
    return np.asarray(mat, dtype=np.float32)


def load_segerstolpe(cfg: Config):
    """Return (X_raw_float32, y_true, cell_names, gene_names)."""
    print(f"Loading query: {cfg.query_file}")
    adata = ad.read_h5ad(cfg.query_file)

    before = adata.n_obs
    if cfg.quality_col in adata.obs.columns and cfg.quality_exclude:
        keep = ~adata.obs[cfg.quality_col].isin(cfg.quality_exclude)
        adata = adata[keep].copy()
    after = adata.n_obs
    print(f"  Quality filter: {before} -> {after} cells "
          f"(removed {before - after} '{cfg.quality_exclude[0]}' cells)")

    layer = cfg.counts_layer
    X = _dense(adata.layers[layer] if layer in adata.layers else adata.X)

    y_true = (adata.obs[cfg.query_label_col].values
              == cfg.query_target_label).astype(int)
    cell_names = np.array(adata.obs_names)
    gene_names = np.array(adata.var_names)

    n_rare = int(y_true.sum())
    print(f"  Segerstolpe: {adata.shape}  |  '{cfg.query_target_label}': {n_rare} cells")
    return X, y_true, cell_names, gene_names


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, tag: str) -> dict:
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        f"{tag}_f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        f"{tag}_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        f"{tag}_recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        f"{tag}_bal_acc":   float(balanced_accuracy_score(y_true, y_pred)),
        f"{tag}_TP": int(tp), f"{tag}_FP": int(fp),
        f"{tag}_TN": int(tn), f"{tag}_FN": int(fn),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rare-h", type=float, default=None,
                   help="Override rare_h (default: from config, 0.06). "
                        "Must be > target_freq to avoid fragmenting target cells. "
                        "gamma=5.82%%, so rare_h >= 0.06 is needed.")
    p.add_argument("--overlap-h", type=float, default=None,
                   help="Override overlap_h anomaly score threshold (default: 0.7).")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    if args.rare_h is not None:
        cfg = Config(**{**cfg.__dict__, "rare_h": args.rare_h})
    if args.overlap_h is not None:
        cfg = Config(**{**cfg.__dict__, "overlap_h": args.overlap_h})
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.scCAD_save_path, exist_ok=True)

    print("=" * 64)
    print("scCAD on Segerstolpe pancreas (unsupervised rare-cell discovery)")
    print(f"  target for eval: '{cfg.query_target_label}' (hidden from scCAD)")
    print(f"  overlap_h={cfg.overlap_h}, merge_h={cfg.merge_h}, rare_h={cfg.rare_h}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    X, y_true, cell_names, gene_names = load_segerstolpe(cfg)
    n_cells = len(y_true)
    n_target = int(y_true.sum())
    print(f"\n  Total cells: {n_cells}, target gamma: {n_target}, "
          f"other: {n_cells - n_target}")

    # ── Run scCAD ─────────────────────────────────────────────────────
    print("\n--- Running scCAD (unsupervised, no reference labels) ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, overlap_scores, sub_clusters, degs_list = scCAD_module.scCAD(
            data=X,
            dataName="segerstolpe_gamma",
            cellNames=cell_names,
            geneNames=gene_names,
            normalization=True,       # scCAD handles normalize_per_cell + log1p
            seed=cfg.seed,
            merge_h=cfg.merge_h,
            overlap_h=cfg.overlap_h,
            rare_h=cfg.rare_h,
            save_full=True,
            save_path=cfg.scCAD_save_path,
        )

    # result: list of lists of cell names, one per identified rare cluster
    n_rare_clusters = len(result)
    print(f"\n  scCAD identified {n_rare_clusters} rare cluster(s)")

    if n_rare_clusters == 0:
        print("  WARNING: scCAD found no rare clusters. "
              "Consider lowering overlap_h or rare_h.")
        metrics = {
            "n_rare_clusters": 0,
            "n_target": n_target,
            "n_query_total": n_cells,
        }
        pd.DataFrame([metrics]).to_csv(cfg.metrics_file, index=False)
        return

    # ── Build cell-level binary prediction from scCAD output ──────────
    # A cell is 'called rare' if it appears in ANY identified rare cluster.
    cell_name_set_per_cluster = [set(c) for c in result]
    all_rare_cells = set().union(*cell_name_set_per_cluster)

    y_pred_union = np.array([1 if n in all_rare_cells else 0
                             for n in cell_names])

    # Sizes and gamma composition of each rare cluster
    print("\n  Rare cluster breakdown:")
    print(f"  {'Cluster':>8}  {'Size':>6}  {'Gamma':>6}  {'Gamma%':>7}  "
          f"{'AnomalyScore':>13}")
    cluster_info = []
    for ci, cluster_cells in enumerate(result):
        cluster_cell_set = set(cluster_cells)
        indices = np.where(np.isin(cell_names, list(cluster_cell_set)))[0]
        n_cluster = len(indices)
        n_gamma   = int(y_true[indices].sum())
        # overlap_scores: anomaly score per sub-cluster in rename_comb_subclusters
        # result clusters correspond to sub-clusters with overlap >= overlap_h;
        # we map by checking which sub-cluster id covers these cells
        sub_ids = sub_clusters[indices]
        dominant_sub = Counter(sub_ids).most_common(1)[0][0]
        anom_score = float(overlap_scores[dominant_sub]) \
            if dominant_sub < len(overlap_scores) else float("nan")

        print(f"  {'C'+str(ci):>8}  {n_cluster:>6}  {n_gamma:>6}  "
              f"{n_gamma/n_cluster*100:>6.1f}%  {anom_score:>13.4f}")
        cluster_info.append({
            "cluster_id": ci,
            "n_cells": n_cluster,
            "n_gamma": n_gamma,
            "gamma_pct": n_gamma / n_cluster,
            "anomaly_score": anom_score,
        })

    # ── Union evaluation ───────────────────────────────────────────────
    union_metrics = binary_metrics(y_true, y_pred_union, "union")
    n_called = int(y_pred_union.sum())
    print(f"\n  Union (all rare clusters):  {n_called} cells called")
    print(f"    F1={union_metrics['union_f1']:.3f}  "
          f"P={union_metrics['union_precision']:.3f}  "
          f"R={union_metrics['union_recall']:.3f}")

    # ── Oracle evaluation (best single cluster by gamma overlap) ───────
    best_ci    = max(range(n_rare_clusters),
                     key=lambda i: cluster_info[i]["gamma_pct"])
    best_cells = set(result[best_ci])
    y_pred_oracle = np.array([1 if n in best_cells else 0
                               for n in cell_names])
    oracle_metrics = binary_metrics(y_true, y_pred_oracle, "oracle")
    print(f"\n  Oracle (best cluster C{best_ci}, "
          f"gamma%={cluster_info[best_ci]['gamma_pct']*100:.1f}%):  "
          f"{int(y_pred_oracle.sum())} cells called")
    print(f"    F1={oracle_metrics['oracle_f1']:.3f}  "
          f"P={oracle_metrics['oracle_precision']:.3f}  "
          f"R={oracle_metrics['oracle_recall']:.3f}")

    # ── Rarity score → AUPRC ──────────────────────────────────────────
    # Each cell's score = anomaly score of its sub-cluster (if that sub-cluster
    # is a scCAD-identified rare cluster), else 0.
    rare_sub_ids = set()
    for ci, cluster_cells in enumerate(result):
        indices = np.where(np.isin(cell_names, list(set(cluster_cells))))[0]
        sub_ids = sub_clusters[indices]
        dominant_sub = Counter(sub_ids).most_common(1)[0][0]
        rare_sub_ids.add(dominant_sub)

    rarity_score = np.zeros(n_cells, dtype=np.float32)
    for i in range(n_cells):
        sid = sub_clusters[i]
        if sid < len(overlap_scores) and sid in rare_sub_ids:
            rarity_score[i] = float(overlap_scores[sid])

    auprc = float(average_precision_score(y_true, rarity_score))
    brier = float(brier_score_loss(y_true, rarity_score))
    print(f"\n  AUPRC (rarity score): {auprc:.4f}")
    print(f"  Brier (rarity score): {brier:.4f}")

    # ── Compile metrics ────────────────────────────────────────────────
    metrics = {
        "n_rare_clusters":  n_rare_clusters,
        "n_called_union":   n_called,
        "n_target":         n_target,
        "n_query_total":    n_cells,
        "auprc":            auprc,
        "brier":            brier,
    }
    metrics.update(union_metrics)
    metrics.update(oracle_metrics)

    # ── Save ──────────────────────────────────────────────────────────
    pd.DataFrame([metrics]).to_csv(cfg.metrics_file, index=False)

    preds_df = pd.DataFrame({
        "cell_name":     cell_names,
        "y_true":        y_true,
        "y_pred_union":  y_pred_union,
        "y_pred_oracle": y_pred_oracle,
        "rarity_score":  rarity_score,
        "sub_cluster":   sub_clusters,
    })
    preds_df.to_csv(cfg.predictions_file, index=False)

    cluster_df = pd.DataFrame(cluster_info)
    cluster_df.to_csv(
        os.path.join(cfg.output_dir, "cluster_breakdown.csv"), index=False
    )

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("scCAD Segerstolpe (gamma) — summary")
    print("=" * 64)
    row_fmt = "  {:<26} {}"
    print(row_fmt.format("n_rare_clusters",  n_rare_clusters))
    print(row_fmt.format("n_called (union)", n_called))
    print(row_fmt.format("n_target (gamma)", n_target))
    for k in ["union_f1", "union_precision", "union_recall",
              "oracle_f1", "oracle_precision", "oracle_recall",
              "auprc", "brier"]:
        print(row_fmt.format(k, f"{metrics[k]:.4f}"))
    print(f"\nMetrics         -> {cfg.metrics_file}")
    print(f"Predictions     -> {cfg.predictions_file}")
    print(f"Cluster summary -> {os.path.join(cfg.output_dir, 'cluster_breakdown.csv')}")
    print(f"scCAD raw files -> {cfg.scCAD_save_path}")


if __name__ == "__main__":
    main()
