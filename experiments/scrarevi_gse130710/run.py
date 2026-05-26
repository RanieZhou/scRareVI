"""
ScRareVI on GSE130710 with 3-fold CV.

Protocol (matches sc-SynO baseline on this dataset):
  - shuffle seed 93
  - Macrophages (201 cells) as the rare class; all other clustAnnot values as majority
  - For each of 3 folds:
      * train ScRareVI on the train split (per-fold scVI training — no leakage)
      * predict on the test split (real cells only, never synthetic)
      * compute test-set metrics

Outputs (gitignored):
  - per_fold_metrics.csv     : F1, AUPRC, ECE, Brier, gated F1/precision/recall
  - per_cell_predictions.csv : rare_prob, prototype_dist, local_density,
                               is_rare_call, y_true, fold

Run from the project root:
  python experiments/scrarevi_gse130710/run.py
"""

import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from scRareVI import ScRareVI
from scRareVI.metrics import compute_all_metrics
from experiments.scrarevi_gse130710.config import Config
from experiments.scrarevi_gse130710.data   import load_gse130710_as_counts


# ---------------------------------------------------------------------------
# CV index construction (mirrors the sc-SynO 3-fold split exactly)
# ---------------------------------------------------------------------------

def three_fold_indices(n: int, seed: int):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    a = n // 3
    return [perm[0:a], perm[a:2 * a], perm[2 * a:]]


def make_folds(rare_idx: np.ndarray, other_idx: np.ndarray, seed: int):
    rare_chunks  = three_fold_indices(len(rare_idx),  seed)
    other_chunks = three_fold_indices(len(other_idx), seed)
    return ([rare_idx[c]  for c in rare_chunks],
            [other_idx[c] for c in other_chunks])


# ---------------------------------------------------------------------------
# Per-fold evaluation
# ---------------------------------------------------------------------------

def evaluate_fold(adata, train_idx, test_idx, fold_i, cfg):
    adata_train = adata[train_idx].copy()
    adata_test  = adata[test_idx].copy()

    n_train_rare = int((adata_train.obs[cfg.label_col] == cfg.target_label).sum())
    n_test_rare  = int((adata_test.obs[cfg.label_col]  == cfg.target_label).sum())
    print(f"  train: {adata_train.shape}, rare={n_train_rare}; "
          f"test: {adata_test.shape}, rare={n_test_rare}")

    pipe = ScRareVI(
        n_latent         = cfg.n_latent,
        n_layers         = cfg.n_layers,
        oversampling     = cfg.oversampling,
        classifier       = cfg.classifier,
        calibration      = cfg.calibration,
        cal_fraction     = cfg.cal_fraction,
        prob_threshold   = cfg.prob_threshold,
        dist_quantile    = cfg.dist_quantile,
        density_quantile = cfg.density_quantile,
        random_state     = cfg.shuffle_seed + fold_i,
        accelerator      = cfg.accelerator,
    )
    print(f"  scVI accelerator: {pipe._resolve_accelerator()}")

    t0 = time.time()
    pipe.fit(
        adata_train,
        rare_label_col = cfg.label_col,
        target_label   = cfg.target_label,
        max_epochs     = cfg.max_epochs,
        layer          = cfg.counts_layer,
    )
    fit_time = time.time() - t0

    preds = pipe.predict(adata_test)
    y_true = (adata_test.obs[cfg.label_col].values == cfg.target_label).astype(int)
    y_prob = preds["rare_prob"].values
    y_gate = preds["is_rare_call"].values.astype(int)

    metrics = compute_all_metrics(y_true, y_prob, threshold=cfg.prob_threshold)
    metrics["gated_f1"]        = float(f1_score(y_true, y_gate, zero_division=0))
    metrics["gated_precision"] = float(precision_score(y_true, y_gate, zero_division=0))
    metrics["gated_recall"]    = float(recall_score(y_true, y_gate, zero_division=0))
    metrics["fold"]         = fold_i + 1
    metrics["n_train_rare"] = n_train_rare
    metrics["n_test_rare"]  = n_test_rare
    metrics["fit_seconds"]  = round(fit_time, 1)

    preds = preds.assign(
        y_true = y_true,
        fold   = fold_i + 1,
    )

    print(f"  fold {fold_i+1}: F1={metrics['f1']:.3f}, "
          f"AUPRC={metrics['auprc']:.3f}, "
          f"gated_F1={metrics['gated_f1']:.3f}, "
          f"ECE={metrics['ece']:.3f}, "
          f"fit_time={fit_time:.0f}s")
    return metrics, preds


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 64)
    print(f"ScRareVI on GSE130710 — target='{cfg.target_label}', "
          f"oversampling='{cfg.oversampling}', classifier='{cfg.classifier}'")
    print("=" * 64)

    adata = load_gse130710_as_counts(cfg)
    label_counts = adata.obs[cfg.label_col].value_counts().to_dict()
    print(f"  label distribution: {label_counts}\n")

    # Persist reverse-normalization residuals for the audit trail
    with open(cfg.counts_reconstruction_check_file, "w") as f:
        f.write(f"max  |col_sum - nCount_RNA| = {adata.uns['reverse_norm_max_err']:.6f}\n")
        f.write(f"mean |col_sum - nCount_RNA| = {adata.uns['reverse_norm_mean_err']:.9f}\n")

    rare_mask = adata.obs[cfg.label_col].values == cfg.target_label
    rare_idx  = np.where( rare_mask)[0]
    other_idx = np.where(~rare_mask)[0]
    if len(rare_idx) == 0:
        raise ValueError(f"target_label '{cfg.target_label}' not present in metadata.")
    print(f"  rare ({cfg.target_label}): {len(rare_idx)}, "
          f"other: {len(other_idx)}, "
          f"imbalance = {len(other_idx)/max(1,len(rare_idx)):.1f}:1\n")

    rare_folds, other_folds = make_folds(rare_idx, other_idx, cfg.shuffle_seed)

    fold_records  = []
    pred_records  = []
    for fold_i in range(cfg.n_folds):
        print(f"\n=== Fold {fold_i+1}/{cfg.n_folds} ===")
        test_idx = np.concatenate([rare_folds[fold_i], other_folds[fold_i]])
        train_idx = np.concatenate(
            [rare_folds[j]  for j in range(cfg.n_folds) if j != fold_i] +
            [other_folds[j] for j in range(cfg.n_folds) if j != fold_i]
        )

        with warnings.catch_warnings():
            # Calibration warnings here would be noise — n_rare is large
            warnings.simplefilter("ignore", RuntimeWarning)
            metrics, preds = evaluate_fold(adata, train_idx, test_idx, fold_i, cfg)

        fold_records.append(metrics)
        pred_records.append(preds)

    # ── Save outputs ───────────────────────────────────────────────────
    df = pd.DataFrame(fold_records)
    df.to_csv(cfg.metrics_file, index=False)

    preds_df = pd.concat(pred_records, ignore_index=True)
    preds_df.to_csv(cfg.predictions_file, index=False)

    # ── Print summary ─────────────────────────────────────────────────
    metric_cols = ["f1", "precision", "recall", "bal_acc",
                   "auprc", "ece", "brier",
                   "gated_f1", "gated_precision", "gated_recall"]
    summary = df[metric_cols].agg(["mean", "std"])
    print("\n" + "=" * 64)
    print(f"ScRareVI mean ± std over {cfg.n_folds} folds")
    print("=" * 64)
    print(summary.to_string())

    print(f"\nMetrics    → {cfg.metrics_file}")
    print(f"Predictions → {cfg.predictions_file}")
    print(f"Compare against sc-SynO baseline: outputs/results/sc_syno_gse130710_results.csv")


if __name__ == "__main__":
    main()
