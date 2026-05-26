"""
ScRareVI ablation on GSE84133 — 2×2 grid:

    oversampling ∈ {none, loras}
    calibration  ∈ {none, isotonic}

with classifier=lr fixed. 分层随机 k 折 CV（默认 3 折）。

Quick mode (`--quick`): evaluate only fold 0, max_epochs=50 — smoke test only.

Outputs:
  outputs/results/scrarevi_gse84133/ablation_{full|quick}_metrics.csv
  outputs/results/scrarevi_gse84133/ablation_{full|quick}_summary.csv

Run from the project root:
  python experiments/scrarevi_gse84133/run_ablation.py             # full
  python experiments/scrarevi_gse84133/run_ablation.py --quick     # smoke
  python experiments/scrarevi_gse84133/run_ablation.py --n-folds 5
  python experiments/scrarevi_gse84133/run_ablation.py --max-epochs 200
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

from experiments.scrarevi_gse84133.config     import Config
from experiments.scrarevi_gse84133.data        import load_baron_pancreas
from experiments.scrarevi_gse84133.fold_utils  import evaluate_fold, make_folds


ABLATION_GRID = [
    {"oversampling": "none",  "calibration": None},        # scVI latent + LR
    {"oversampling": "loras", "calibration": None},        # + LoRAS
    {"oversampling": "none",  "calibration": "isotonic"},  # + calibration
    {"oversampling": "loras", "calibration": "isotonic"},  # full
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=str, default="macrophage",
                   help="Rare cell type. Default: macrophage.")
    p.add_argument("--n-folds", type=int, default=3,
                   help="Number of stratified random folds. Default: 3.")
    p.add_argument("--quick", action="store_true",
                   help="evaluate fold 0 only, max_epochs=50 — smoke test only.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override scVI max_epochs.")
    return p.parse_args()


def run_condition(adata, rare_folds, other_folds, base_cfg,
                  condition, mode_tag, n_folds, fold_ids):
    cfg  = replace(base_cfg, **condition)
    name = f"ovs={condition['oversampling']}|cal={condition['calibration']}"
    print("\n" + "─" * 64)
    print(f"Condition: {name}")
    print("─" * 64)

    fold_records = []
    for fold_i in fold_ids:
        print(f"\n=== Fold {fold_i+1}/{n_folds} ===")
        test_idx  = np.concatenate([rare_folds[fold_i],  other_folds[fold_i]])
        train_idx = np.concatenate(
            [rare_folds[j]  for j in range(n_folds) if j != fold_i] +
            [other_folds[j] for j in range(n_folds) if j != fold_i]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics, _preds = evaluate_fold(adata, train_idx, test_idx, fold_i + 1, cfg)
        metrics["oversampling"] = condition["oversampling"]
        metrics["calibration"]  = str(condition["calibration"])
        metrics["mode"]         = mode_tag
        fold_records.append(metrics)

    return fold_records


def main():
    args = parse_args()
    base = replace(Config(), target_label=args.target)

    if args.quick:
        base = replace(base, max_epochs=args.max_epochs or 50)
        mode_tag = "quick"
    else:
        if args.max_epochs is not None:
            base = replace(base, max_epochs=args.max_epochs)
        mode_tag = "full"

    os.makedirs(base.output_dir, exist_ok=True)
    metrics_path = os.path.join(base.output_dir, f"ablation_{mode_tag}_metrics.csv")
    summary_path = os.path.join(base.output_dir, f"ablation_{mode_tag}_summary.csv")

    adata = load_baron_pancreas(base)

    rare_mask = adata.obs[base.label_col].values == base.target_label
    rare_idx  = np.where( rare_mask)[0]
    other_idx = np.where(~rare_mask)[0]
    n_rare = len(rare_idx)
    if n_rare == 0:
        raise ValueError(f"target '{base.target_label}' not found. "
                         f"Available: {sorted(adata.obs[base.label_col].unique())}")

    print("=" * 64)
    print(f"ScRareVI ablation on GSE84133 — stratified {args.n_folds}-fold CV")
    print(f"  target='{base.target_label}': {n_rare} rare, {len(other_idx)} other")
    print(f"  mode={mode_tag}, max_epochs={base.max_epochs}, "
          f"conditions={len(ABLATION_GRID)}")
    print("=" * 64)

    # Build folds once; shared across all ablation conditions
    rare_folds, other_folds = make_folds(rare_idx, other_idx, args.n_folds, base.random_state)
    fold_ids = [0] if args.quick else list(range(args.n_folds))

    all_records = []
    for condition in ABLATION_GRID:
        all_records.extend(run_condition(
            adata, rare_folds, other_folds, base,
            condition, mode_tag, args.n_folds, fold_ids,
        ))

    df = pd.DataFrame(all_records)
    df.to_csv(metrics_path, index=False)

    metric_cols = ["f1", "precision", "recall", "auprc", "ece", "brier",
                   "gated_f1", "gated_precision", "gated_recall"]
    summary = (
        df.groupby(["oversampling", "calibration"])[metric_cols]
          .agg(["mean", "std"])
          .round(4)
    )
    summary.to_csv(summary_path)

    print("\n" + "=" * 64)
    print(f"Summary ({mode_tag} mode)")
    print("=" * 64)
    print(summary.to_string())
    print(f"\nRaw metrics  → {metrics_path}")
    print(f"Summary CSV  → {summary_path}")


if __name__ == "__main__":
    main()
