"""
sc-SynO reproduction on GSE130710 (Linscheid et al. 2019 cardiac cell atlas).

Minority class: Macrophages (201 cells, annotated in clustAnnot column).
Majority class: all remaining cell types (5,156 cells).

Pipeline faithfully follows the sc-SynO notebook logic:
  - 3-fold CV with shuffle seed 93
  - LoRAS oversampling applied to training split ONLY
  - Test folds use original (non-synthetic) cells exclusively
  - Classifiers: Logistic Regression, LinearSVC, k-NN

Run from the project root:
  python experiments/sc_syno_gse130710/run.py
"""

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             precision_score, recall_score, confusion_matrix)
from sklearn.preprocessing import scale

from experiments.sc_syno_gse130710.config import Config


# ---------------------------------------------------------------------------
# LoRAS inline implementation (transcribed from sc-SynO notebooks)
# ---------------------------------------------------------------------------

def _neb_grps(data, k):
    """Return k-NN neighbourhood index arrays for each point in data."""
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(data)
    _, indices = nbrs.kneighbors(data)
    return np.asarray([data[idx] for idx in indices])


def _loras_for_neighbourhood(neighbourhood, k, shadow, sigma, num_racos, num_afcomb):
    """Generate num_racos synthetic LoRAS points from one k-NN neighbourhood."""
    np.random.seed(42)
    shadow_pts = []
    for i in range(k):
        q = neighbourhood[i]
        for _ in range(shadow):
            shadow_pts.append(q + np.random.normal(0, sigma, size=q.shape))
    shadow_arr = np.array(shadow_pts)          # shape: (k*shadow, n_features)

    synthetic = []
    for _ in range(num_racos):
        idx = np.random.randint(k * shadow, size=num_afcomb)
        w = np.random.randint(1, 100, size=num_afcomb).astype(float)
        w /= w.sum()
        pts = shadow_arr[idx]                  # (num_afcomb, n_features)
        synthetic.append(w @ pts)
    return np.array(synthetic)


def loras_oversample(minority_train, majority_train, k, shadow, sigma, num_afcomb):
    """
    Oversample minority_train so its count matches majority_train.
    Returns (X_train_oversampled, y_train_oversampled).
    Oversampling occurs ONLY on the provided training data.
    """
    n_min = len(minority_train)
    n_maj = len(majority_train)
    num_racos = max(1, (n_maj - n_min) // n_min)

    neighbourhoods = _neb_grps(minority_train, k)
    synthetic_parts = []
    for neighbourhood in neighbourhoods:
        pts = _loras_for_neighbourhood(neighbourhood, k, shadow, sigma, num_racos, num_afcomb)
        synthetic_parts.append(pts)
    synthetic = np.concatenate(synthetic_parts, axis=0)   # (n_min * num_racos, n_features)

    X = np.concatenate([synthetic, minority_train, majority_train], axis=0)
    y = np.concatenate([
        np.ones(len(synthetic) + n_min),
        np.zeros(n_maj)
    ])
    return X, y


# ---------------------------------------------------------------------------
# Classifier wrappers (matching sc-SynO notebook signatures)
# ---------------------------------------------------------------------------

def run_lr(X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(C=1e5, solver='lbfgs',
                              class_weight={0: 1, 1: 1}, max_iter=500)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    return _metrics(y_te, y_pred, 'LR')


def run_svm(X_tr, y_tr, X_te, y_te):
    clf = LinearSVC(random_state=0, tol=1e-5, max_iter=2000)
    clf.fit(scale(X_tr), y_tr)
    y_pred = clf.predict(scale(X_te))
    return _metrics(y_te, y_pred, 'SVM')


def run_knn(X_tr, y_tr, X_te, y_te):
    clf = KNeighborsClassifier(n_neighbors=10)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    return _metrics(y_te, y_pred, 'KNN')


def _metrics(y_te, y_pred, name):
    cm = confusion_matrix(y_te, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        'classifier': name,
        'f1': f1_score(y_te, y_pred, zero_division=0),
        'bal_acc': balanced_accuracy_score(y_te, y_pred),
        'precision': precision_score(y_te, y_pred, zero_division=0),
        'recall': recall_score(y_te, y_pred, zero_division=0),
        'TP': int(tp), 'FP': int(fp), 'TN': int(tn), 'FN': int(fn),
    }


# ---------------------------------------------------------------------------
# Feature selection (top HVGs by normalized dispersion)
# ---------------------------------------------------------------------------

def select_hvgs(X, n_top):
    """Select top n_top genes by coefficient of variation (simple HVG proxy)."""
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    cv = np.divide(stds, means, where=means > 0, out=np.zeros_like(stds))
    top_idx = np.argsort(cv)[::-1][:n_top]
    return top_idx


# ---------------------------------------------------------------------------
# 3-fold CV with LoRAS (faithful to sc-SynO notebook structure)
# ---------------------------------------------------------------------------

def three_fold_cv(minority, majority, cfg):
    rng = np.random.RandomState(cfg.shuffle_seed)
    minority = minority[rng.permutation(len(minority))]
    majority = majority[rng.permutation(len(majority))]

    a = len(minority) // 3
    b = len(majority) // 3

    min_folds = [minority[0:a], minority[a:2*a], minority[2*a:]]
    maj_folds = [majority[0:b], majority[b:2*b], majority[2*b:]]

    records = []
    for fold_i in range(3):
        test_min = min_folds[fold_i]
        test_maj = maj_folds[fold_i]
        X_test = np.concatenate([test_min, test_maj])
        y_test = np.concatenate([np.ones(len(test_min)), np.zeros(len(test_maj))])

        train_min = np.concatenate([min_folds[j] for j in range(3) if j != fold_i])
        train_maj = np.concatenate([maj_folds[j] for j in range(3) if j != fold_i])

        # Feature selection: computed inside training fold only (no leakage)
        all_train = np.concatenate([train_min, train_maj])
        top_idx = select_hvgs(all_train, cfg.n_features)

        X_tr_raw = np.concatenate([train_min, train_maj])[:, top_idx]
        y_tr_raw = np.concatenate([np.ones(len(train_min)), np.zeros(len(train_maj))])
        X_te = X_test[:, top_idx]

        train_min_feat = train_min[:, top_idx]
        train_maj_feat = train_maj[:, top_idx]

        # --- Baseline (no oversampling) ---
        for clf_fn, name in [(run_lr, 'LR'), (run_svm, 'SVM'), (run_knn, 'KNN')]:
            r = clf_fn(X_tr_raw, y_tr_raw, X_te, y_test)
            r.update({'fold': fold_i + 1, 'method': 'no_oversampling'})
            records.append(r)

        # --- LoRAS oversampling (training split only) ---
        k = min(cfg.loras_k, len(train_min) - 1)
        X_tr_loras, y_tr_loras = loras_oversample(
            train_min_feat, train_maj_feat,
            k=k, shadow=cfg.loras_shadow,
            sigma=cfg.loras_sigma, num_afcomb=cfg.loras_num_afcomb
        )
        for clf_fn, name in [(run_lr, 'LR'), (run_svm, 'SVM'), (run_knn, 'KNN')]:
            r = clf_fn(X_tr_loras, y_tr_loras, X_te, y_test)
            r.update({'fold': fold_i + 1, 'method': 'LoRAS'})
            records.append(r)

        print(f"  Fold {fold_i+1}: train_min={len(train_min)}, train_maj={len(train_maj)}, "
              f"test_min={len(test_min)}, test_maj={len(test_maj)}, "
              f"LoRAS_synthetic={len(X_tr_loras)-len(train_min)-len(train_maj)}")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = Config()
    os.makedirs(os.path.dirname(cfg.output_file), exist_ok=True)

    print("Loading GSE130710 data...")
    meta = pd.read_csv(cfg.metadata_file)
    print(f"  metadata: {meta.shape}, cell types: {meta['clustAnnot'].value_counts().to_dict()}")

    # Load normdata (genes x cells) and transpose to (cells x genes)
    norm = pd.read_csv(cfg.normdata_file, index_col=0)
    print(f"  normdata: {norm.shape} (genes x cells)")

    # Align metadata to normdata columns
    cell_ids = norm.columns.tolist()
    meta_indexed = meta.set_index('cell_ID').reindex(cell_ids)
    assert meta_indexed['clustAnnot'].notna().all(), \
        "Metadata cell IDs do not fully match normdata columns."

    X = norm.values.T.astype(np.float32)       # (cells, genes)
    labels = meta_indexed['clustAnnot'].values

    minority_mask = labels == cfg.minority_class
    majority_mask = ~minority_mask

    minority = X[minority_mask]
    majority = X[majority_mask]

    print(f"\nMinority ({cfg.minority_class}): {len(minority)} cells")
    print(f"Majority (all others): {len(majority)} cells")
    print(f"Imbalance ratio: {len(majority)/len(minority):.1f}:1\n")

    print("Running 3-fold CV...")
    results = three_fold_cv(minority, majority, cfg)

    # Summarize
    summary = results.groupby(['method', 'classifier'])[['f1','bal_acc','precision','recall']].agg(['mean','std'])
    print("\n=== Results (mean ± std over 3 folds) ===")
    print(summary.to_string())

    results.to_csv(cfg.output_file, index=False)
    print(f"\nFull results saved to {cfg.output_file}")


if __name__ == '__main__':
    main()
