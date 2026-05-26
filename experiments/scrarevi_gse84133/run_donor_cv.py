"""
ScRareVI on GSE84133 (Baron) — stratified random k-fold CV for macrophage.

统一使用分层随机 k 折以与其他稀有类型可比。
（原按供体留一 CV 已移除，所有稀有类型使用同一协议。）

Target counts in Baron:
  macrophage=55, mast=25, epsilon=18, schwann=13, t_cell=7

等价于：
  python experiments/scrarevi_gse84133/run_raretype_cv.py --target macrophage

Run from the project root:
  python experiments/scrarevi_gse84133/run_donor_cv.py
  python experiments/scrarevi_gse84133/run_donor_cv.py --n-folds 5
  python experiments/scrarevi_gse84133/run_donor_cv.py --quick
  python experiments/scrarevi_gse84133/run_donor_cv.py --max-epochs 200
"""

from __future__ import annotations
import argparse
import os
import sys
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd

from experiments.scrarevi_gse84133.config    import Config
from experiments.scrarevi_gse84133.data      import load_baron_pancreas
from experiments.scrarevi_gse84133.fold_utils import evaluate_fold, make_folds


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=str, default="macrophage",
                   help="Rare cell type (label value). Default: macrophage.")
    p.add_argument("--n-folds", type=int, default=3,
                   help="Number of stratified random folds. Default: 3.")
    p.add_argument("--quick", action="store_true",
                   help="evaluate fold 0 only, max_epochs=50 — smoke test.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override scVI max_epochs.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = replace(Config(), target_label=args.target)

    if args.quick:
        cfg = replace(cfg, max_epochs=args.max_epochs or 50)
        mode_tag = "quick"
    else:
        if args.max_epochs is not None:
            cfg = replace(cfg, max_epochs=args.max_epochs)
        mode_tag = "full"

    os.makedirs(cfg.output_dir, exist_ok=True)
    tag              = f"{args.target}_{mode_tag}"
    metrics_file     = os.path.join(cfg.output_dir, f"cv_{tag}_metrics.csv")
    predictions_file = os.path.join(cfg.output_dir, f"cv_{tag}_predictions.csv")

    print("=" * 64)
    print(f"ScRareVI on GSE84133 (Baron) — stratified {args.n_folds}-fold CV")
    print(f"  target='{cfg.target_label}', oversampling='{cfg.oversampling}', "
          f"classifier='{cfg.classifier}', calibration={cfg.calibration}")
    print(f"  gates: dist_q={cfg.dist_quantile}, density_q={cfg.density_quantile}")
    print(f"  mode={mode_tag}, max_epochs={cfg.max_epochs}")
    print("=" * 64)

    adata = load_baron_pancreas(cfg)

    rare_mask = adata.obs[cfg.label_col].values == cfg.target_label
    rare_idx  = np.where( rare_mask)[0]
    other_idx = np.where(~rare_mask)[0]
    n_rare = len(rare_idx)
    if n_rare == 0:
        raise ValueError(f"target '{cfg.target_label}' not found. "
                         f"Available: {sorted(adata.obs[cfg.label_col].unique())}")
    print(f"\n  rare ({cfg.target_label}): {n_rare}, other: {len(other_idx)}, "
          f"imbalance = {len(other_idx)/n_rare:.1f}:1")

    rare_per_fold = n_rare / args.n_folds
    rare_in_train = n_rare - rare_per_fold
    if rare_in_train < 4:
        print(f"  ⚠ WARNING: ~{rare_in_train:.1f} rare cells per training split "
              f"(< MIN_RARE_TOTAL=4). Consider fewer folds.")

    rare_folds, other_folds = make_folds(rare_idx, other_idx, args.n_folds, cfg.random_state)
    fold_ids = [0] if args.quick else list(range(args.n_folds))

    fold_records = []
    pred_records = []

    for fold_i in fold_ids:
        print(f"\n=== Fold {fold_i+1}/{args.n_folds} ===")
        test_idx  = np.concatenate([rare_folds[fold_i], other_folds[fold_i]])
        train_idx = np.concatenate(
            [rare_folds[j]  for j in range(args.n_folds) if j != fold_i] +
            [other_folds[j] for j in range(args.n_folds) if j != fold_i]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics, preds = evaluate_fold(adata, train_idx, test_idx, fold_i + 1, cfg)
        metrics["target"] = cfg.target_label
        fold_records.append(metrics)
        pred_records.append(preds)

    df = pd.DataFrame(fold_records)
    df.to_csv(metrics_file, index=False)

    preds_df = pd.concat(pred_records, ignore_index=True)
    preds_df.to_csv(predictions_file, index=False)

    metric_cols = ["f1", "precision", "recall", "bal_acc",
                   "auprc", "ece", "brier",
                   "gated_f1", "gated_precision", "gated_recall"]
    summary = df[metric_cols].agg(["mean", "std"])

    print("\n" + "=" * 64)
    print(f"ScRareVI '{cfg.target_label}' — mean ± std over {len(fold_records)} fold(s)")
    print("=" * 64)
    print(summary.to_string())
    print(f"\nMetrics     → {metrics_file}")
    print(f"Predictions → {predictions_file}")


if __name__ == "__main__":
    main()
