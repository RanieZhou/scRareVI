"""
scCAD on Seibold_2020_10Xv3 — unsupervised rare-cell discovery.

scCAD receives ONLY the query dataset (21,466 cells).
Ionocyte ground-truth (75 cells) is used only for evaluation.

Note: ionocytes = 0.349%, h1 = max(int(0.01*21466),30) = 214.
75 < 214, so default rare_h=0.01 already covers ionocytes (no re-calibration needed,
unlike the gamma/Segerstolpe case where gamma was 5.82% and got fragmented).

Run from the project root:
  python experiments/sccad_hlca_xdata/run.py
  python experiments/sccad_hlca_xdata/run.py --rare-h 0.01
"""

from __future__ import annotations
import argparse
import os
import sys
import warnings
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "baseline", "scCAD")
))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)

import scCAD as scCAD_module

from experiments.sccad_hlca_xdata.config import Config
from experiments.hlca_data import load_hlca_subset


def _dense(mat):
    if sp.issparse(mat):
        return np.asarray(mat.todense(), dtype=np.float32)
    return np.asarray(mat, dtype=np.float32)


def binary_metrics(y_true, y_pred, tag):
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--rare-h", type=float, default=None)
    p.add_argument("--overlap-h", type=float, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()
    if args.rare_h is not None:
        cfg = Config(**{**cfg.__dict__, "rare_h": args.rare_h})
    if args.overlap_h is not None:
        cfg = Config(**{**cfg.__dict__, "overlap_h": args.overlap_h})

    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(cfg.scCAD_save_path, exist_ok=True)

    n_cells = 21466   # Seibold
    h1 = max(int(cfg.rare_h * n_cells), 30)

    print("=" * 64)
    print("scCAD HLCA: Seibold_2020_10Xv3 (query-only)")
    print(f"  target='{cfg.target_label}' (hidden from scCAD, eval only)")
    print(f"  overlap_h={cfg.overlap_h}, merge_h={cfg.merge_h}, "
          f"rare_h={cfg.rare_h} → h1={h1}")
    print("=" * 64)

    # ── Load query data ───────────────────────────────────────────────
    adata_query = load_hlca_subset(
        cfg.query_dataset, hlca_file=cfg.hlca_file,
        add_raw_counts_layer=True, counts_layer_name=cfg.counts_layer,
    )
    X = _dense(adata_query.layers[cfg.counts_layer])   # raw counts for scCAD
    y_true     = (adata_query.obs[cfg.label_col].values == cfg.target_label).astype(int)
    cell_names = np.array(adata_query.obs_names)
    gene_names = np.array(adata_query.var_names)

    n_cells  = len(y_true)
    n_target = int(y_true.sum())
    print(f"\n  Total cells: {n_cells:,}, ionocyte: {n_target} "
          f"({n_target/n_cells*100:.3f}%), other: {n_cells-n_target}")

    # ── Run scCAD ─────────────────────────────────────────────────────
    print("\n--- Running scCAD (unsupervised, query-only) ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result, overlap_scores, sub_clusters, degs_list = scCAD_module.scCAD(
            data=X,
            dataName="hlca_seibold",
            cellNames=cell_names,
            geneNames=gene_names,
            normalization=True,
            seed=cfg.seed,
            merge_h=cfg.merge_h,
            overlap_h=cfg.overlap_h,
            rare_h=cfg.rare_h,
            save_full=True,
            save_path=cfg.scCAD_save_path,
        )

    n_rare_clusters = len(result)
    print(f"\n  scCAD identified {n_rare_clusters} rare cluster(s)")

    if n_rare_clusters == 0:
        print("  WARNING: no rare clusters found. Try lowering overlap_h.")
        pd.DataFrame([{"n_rare_clusters": 0, "n_target": n_target,
                       "n_query_total": n_cells}]).to_csv(cfg.metrics_file, index=False)
        return

    # ── Cell-level predictions ────────────────────────────────────────
    all_rare_cells = set().union(*[set(c) for c in result])
    y_pred_union   = np.array([1 if n in all_rare_cells else 0 for n in cell_names])

    print("\n  Rare cluster breakdown:")
    print(f"  {'Cluster':>8}  {'Size':>6}  {'Ionocyte':>9}  {'Ionocyte%':>10}  "
          f"{'AnomalyScore':>13}")
    cluster_info = []
    for ci, cluster_cells in enumerate(result):
        cs = set(cluster_cells)
        idx = np.where(np.isin(cell_names, list(cs)))[0]
        n_cl  = len(idx)
        n_ion = int(y_true[idx].sum())
        dom   = Counter(sub_clusters[idx]).most_common(1)[0][0]
        ascore = float(overlap_scores[dom]) if dom < len(overlap_scores) else float("nan")
        print(f"  {'C'+str(ci):>8}  {n_cl:>6}  {n_ion:>9}  "
              f"{n_ion/n_cl*100:>9.1f}%  {ascore:>13.4f}")
        cluster_info.append({"cluster_id": ci, "n_cells": n_cl,
                              "n_ionocyte": n_ion, "ionocyte_pct": n_ion/n_cl,
                              "anomaly_score": ascore})

    # Union & oracle
    union_metrics  = binary_metrics(y_true, y_pred_union, "union")
    best_ci        = max(range(n_rare_clusters),
                         key=lambda i: cluster_info[i]["ionocyte_pct"])
    y_pred_oracle  = np.array([1 if n in set(result[best_ci]) else 0
                                for n in cell_names])
    oracle_metrics = binary_metrics(y_true, y_pred_oracle, "oracle")

    print(f"\n  Union  — F1={union_metrics['union_f1']:.3f}  "
          f"P={union_metrics['union_precision']:.3f}  "
          f"R={union_metrics['union_recall']:.3f}")
    print(f"  Oracle — F1={oracle_metrics['oracle_f1']:.3f}  "
          f"P={oracle_metrics['oracle_precision']:.3f}  "
          f"R={oracle_metrics['oracle_recall']:.3f}")

    # Rarity score → AUPRC
    rare_sub_ids = set()
    for ci, cluster_cells in enumerate(result):
        idx = np.where(np.isin(cell_names, list(set(cluster_cells))))[0]
        dom = Counter(sub_clusters[idx]).most_common(1)[0][0]
        rare_sub_ids.add(dom)

    rarity_score = np.zeros(n_cells, dtype=np.float32)
    for i in range(n_cells):
        sid = sub_clusters[i]
        if sid < len(overlap_scores) and sid in rare_sub_ids:
            rarity_score[i] = float(overlap_scores[sid])

    auprc = float(average_precision_score(y_true, rarity_score))
    brier = float(brier_score_loss(y_true, rarity_score))
    print(f"  AUPRC (rarity score): {auprc:.4f}")

    # ── Save ──────────────────────────────────────────────────────────
    metrics = {"n_rare_clusters": n_rare_clusters,
               "n_called_union": int(y_pred_union.sum()),
               "n_target": n_target, "n_query_total": n_cells,
               "auprc": auprc, "brier": brier,
               "query_dataset": cfg.query_dataset}
    metrics.update(union_metrics)
    metrics.update(oracle_metrics)
    pd.DataFrame([metrics]).to_csv(cfg.metrics_file, index=False)

    pd.DataFrame({
        "cell_name": cell_names, "y_true": y_true,
        "y_pred_union": y_pred_union, "y_pred_oracle": y_pred_oracle,
        "rarity_score": rarity_score, "sub_cluster": sub_clusters,
    }).to_csv(cfg.predictions_file, index=False)

    pd.DataFrame(cluster_info).to_csv(
        os.path.join(cfg.output_dir, "cluster_breakdown.csv"), index=False)

    print(f"\nMetrics         → {cfg.metrics_file}")
    print(f"Cluster summary → {os.path.join(cfg.output_dir, 'cluster_breakdown.csv')}")


if __name__ == "__main__":
    main()
