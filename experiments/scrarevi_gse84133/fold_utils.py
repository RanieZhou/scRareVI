"""
Shared utilities for stratified random k-fold CV on GSE84133 (Baron) experiments.

Used by: run_donor_cv.py, run_raretype_cv.py, run_ablation.py
"""

from __future__ import annotations
import time

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from scRareVI import ScRareVI
from scRareVI.metrics import compute_all_metrics


# ---------------------------------------------------------------------------
# Stratified random k-fold index construction
# ---------------------------------------------------------------------------

def kfold_indices(n: int, k: int, seed: int):
    """Split range(n) into k near-equal random chunks (interleaved permutation)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    return [perm[i::k] for i in range(k)]


def make_folds(rare_idx: np.ndarray, other_idx: np.ndarray, k: int, seed: int):
    """
    Stratified split: rare and other cells are folded independently
    so each fold has ~n_rare/k rare cells.
    Returns (rare_chunks, other_chunks), each a list of k index arrays.
    """
    rare_chunks  = kfold_indices(len(rare_idx),  k, seed)
    other_chunks = kfold_indices(len(other_idx), k, seed)
    return ([rare_idx[c]  for c in rare_chunks],
            [other_idx[c] for c in other_chunks])


# ---------------------------------------------------------------------------
# Fold evaluation
# ---------------------------------------------------------------------------

def evaluate_fold(adata, train_idx, test_idx, fold_tag, cfg):
    """
    Fit ScRareVI on adata[train_idx], predict on adata[test_idx].
    Returns (metrics dict, predictions DataFrame).
    """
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
        random_state     = cfg.random_state,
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

    preds  = pipe.predict(adata_test)
    y_true = (adata_test.obs[cfg.label_col].values == cfg.target_label).astype(int)
    y_prob = preds["rare_prob"].values
    y_gate = preds["is_rare_call"].values.astype(int)

    metrics = compute_all_metrics(y_true, y_prob, threshold=cfg.prob_threshold)
    metrics["gated_f1"]        = float(f1_score(y_true, y_gate, zero_division=0))
    metrics["gated_precision"] = float(precision_score(y_true, y_gate, zero_division=0))
    metrics["gated_recall"]    = float(recall_score(y_true, y_gate, zero_division=0))
    metrics["fold"]            = fold_tag
    metrics["n_train_rare"]    = n_train_rare
    metrics["n_test_rare"]     = n_test_rare
    metrics["fit_seconds"]     = round(fit_time, 1)

    preds = preds.assign(y_true=y_true, fold=fold_tag)

    print(f"  fold {fold_tag}: F1={metrics['f1']:.3f}, "
          f"AUPRC={metrics['auprc']:.3f}, "
          f"gated_F1={metrics['gated_f1']:.3f}, "
          f"ECE={metrics['ece']:.3f}, "
          f"fit_time={fit_time:.0f}s")
    return metrics, preds
