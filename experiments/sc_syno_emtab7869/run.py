"""
sc-SynO reproduction on E-MTAB-7869 (Vidal et al. 2019 aging heart dataset).

WARNING — NO BIOLOGICAL RARE-CELL ANNOTATIONS AVAILABLE:
  The E-MTAB-7869 files contain raw count matrices with no per-cell cluster IDs
  or cell-type labels. The SDRF metadata provides only sample-level information
  (age, sex, strain). This is explicitly stated in the audit report.

  This script uses automated Leiden clustering (scanpy) on O1.csv to assign
  cluster IDs. The SMALLEST Leiden cluster is used as the "rare" minority class.
  Classification results reflect INTERNAL CONSISTENCY ONLY and cannot be
  biologically validated without expert cluster annotation.

  Do NOT interpret these metrics as ground-truth rare-cell detection performance.

Strategy:
  - Load O1.csv (27,998 genes × 5,806 cells), the largest single sample.
  - Y3.csv is excluded because its gene count (10,891) differs from all other
    files (27,998), indicating a separate QC pipeline was applied upstream.
  - Log1p normalize → PCA → Leiden clustering → extract minority/majority.
  - Run 3-fold LoRAS CV (same protocol as GSE130710 script).

Run from the project root:
  python experiments/sc_syno_emtab7869/run.py
"""

import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (f1_score, balanced_accuracy_score,
                             precision_score, recall_score, confusion_matrix)
from sklearn.preprocessing import scale

from experiments.sc_syno_emtab7869.config import Config


# ---------------------------------------------------------------------------
# LoRAS inline (same implementation as GSE130710 script)
# ---------------------------------------------------------------------------

def _neb_grps(data, k):
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(data)
    _, indices = nbrs.kneighbors(data)
    return np.asarray([data[idx] for idx in indices])


def _loras_for_neighbourhood(neighbourhood, k, shadow, sigma, num_racos, num_afcomb):
    np.random.seed(42)
    shadow_pts = []
    for i in range(k):
        q = neighbourhood[i]
        for _ in range(shadow):
            shadow_pts.append(q + np.random.normal(0, sigma, size=q.shape))
    shadow_arr = np.array(shadow_pts)

    synthetic = []
    for _ in range(num_racos):
        idx = np.random.randint(k * shadow, size=num_afcomb)
        w = np.random.randint(1, 100, size=num_afcomb).astype(float)
        w /= w.sum()
        synthetic.append(w @ shadow_arr[idx])
    return np.array(synthetic)


def loras_oversample(minority_train, majority_train, k, shadow, sigma, num_afcomb):
    n_min = len(minority_train)
    n_maj = len(majority_train)
    num_racos = max(1, (n_maj - n_min) // n_min)
    neighbourhoods = _neb_grps(minority_train, k)
    synthetic_parts = [
        _loras_for_neighbourhood(nb, k, shadow, sigma, num_racos, num_afcomb)
        for nb in neighbourhoods
    ]
    synthetic = np.concatenate(synthetic_parts, axis=0)
    X = np.concatenate([synthetic, minority_train, majority_train], axis=0)
    y = np.concatenate([np.ones(len(synthetic) + n_min), np.zeros(n_maj)])
    return X, y


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

def run_lr(X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(C=1e5, solver='lbfgs',
                              class_weight={0: 1, 1: 1}, max_iter=500)
    clf.fit(X_tr, y_tr)
    return _metrics(y_te, clf.predict(X_te), 'LR')


def run_svm(X_tr, y_tr, X_te, y_te):
    clf = LinearSVC(random_state=0, tol=1e-5, max_iter=2000)
    clf.fit(scale(X_tr), y_tr)
    return _metrics(y_te, clf.predict(scale(X_te)), 'SVM')


def run_knn(X_tr, y_tr, X_te, y_te):
    clf = KNeighborsClassifier(n_neighbors=10)
    clf.fit(X_tr, y_tr)
    return _metrics(y_te, clf.predict(X_te), 'KNN')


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
# Feature selection
# ---------------------------------------------------------------------------

def select_hvgs(X, n_top):
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    cv = np.divide(stds, means, where=means > 0, out=np.zeros_like(stds))
    return np.argsort(cv)[::-1][:n_top]


# ---------------------------------------------------------------------------
# 3-fold CV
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

        all_train = np.concatenate([train_min, train_maj])
        top_idx = select_hvgs(all_train, cfg.n_features)

        X_tr_raw = all_train[:, top_idx]
        y_tr_raw = np.concatenate([np.ones(len(train_min)), np.zeros(len(train_maj))])
        X_te = X_test[:, top_idx]
        train_min_feat = train_min[:, top_idx]
        train_maj_feat = train_maj[:, top_idx]

        for clf_fn in [run_lr, run_svm, run_knn]:
            r = clf_fn(X_tr_raw, y_tr_raw, X_te, y_test)
            r.update({'fold': fold_i + 1, 'method': 'no_oversampling'})
            records.append(r)

        k = min(cfg.loras_k, len(train_min) - 1)
        if k < 2:
            print(f"  Fold {fold_i+1}: skipping LoRAS — too few minority training cells ({len(train_min)})")
        else:
            X_tr_loras, y_tr_loras = loras_oversample(
                train_min_feat, train_maj_feat,
                k=k, shadow=cfg.loras_shadow,
                sigma=cfg.loras_sigma, num_afcomb=cfg.loras_num_afcomb
            )
            for clf_fn in [run_lr, run_svm, run_knn]:
                r = clf_fn(X_tr_loras, y_tr_loras, X_te, y_test)
                r.update({'fold': fold_i + 1, 'method': 'LoRAS'})
                records.append(r)

        print(f"  Fold {fold_i+1}: train_min={len(train_min)}, train_maj={len(train_maj)}, "
              f"test_min={len(test_min)}, test_maj={len(test_maj)}")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Preprocessing with scanpy
# ---------------------------------------------------------------------------

def preprocess_and_cluster(cfg):
    """Load O1.csv, log-normalize, cluster with Leiden, return (X, cluster_ids, gene_names)."""
    print(f"Loading {cfg.count_file}...")
    counts = pd.read_csv(cfg.count_file, index_col=0)
    print(f"  Raw counts: {counts.shape} (genes × cells)")

    # Create AnnData: cells × genes
    adata = sc.AnnData(X=counts.T.values.astype(np.float32),
                       obs=pd.DataFrame(index=counts.columns),
                       var=pd.DataFrame(index=counts.index))
    adata.var_names_make_unique()

    # Basic QC filter (mirrors Seurat's subset call)
    sc.pp.filter_cells(adata, min_genes=cfg.min_genes)
    n_before = adata.n_obs
    adata = adata[adata.obs['n_genes'] < cfg.max_genes].copy()
    print(f"  After QC: {adata.n_obs} cells retained (removed {n_before - adata.n_obs})")

    # Log-normalize (equivalent to Seurat LogNormalize with scale.factor=10000)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # PCA → kNN → Leiden
    sc.pp.highly_variable_genes(adata, n_top_genes=3000)
    sc.pp.pca(adata, n_comps=cfg.n_pca, use_highly_variable=True,
              random_state=cfg.random_state)
    sc.pp.neighbors(adata, n_neighbors=cfg.n_neighbors, random_state=cfg.random_state)
    sc.tl.leiden(adata, resolution=cfg.leiden_resolution,
                 random_state=cfg.random_state)

    cluster_counts = adata.obs['leiden'].value_counts().sort_values()
    print(f"\nLeiden cluster sizes (resolution={cfg.leiden_resolution}):")
    for cl, cnt in cluster_counts.items():
        print(f"  cluster {cl}: {cnt} cells")

    return adata


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    cfg = Config()
    os.makedirs(os.path.dirname(cfg.output_file), exist_ok=True)

    print("=" * 60)
    print("WARNING: E-MTAB-7869 has NO per-cell biological annotations.")
    print("Leiden cluster labels are used as a surrogate minority class.")
    print("Results reflect internal classification consistency only.")
    print("=" * 60 + "\n")

    adata = preprocess_and_cluster(cfg)

    cluster_counts = adata.obs['leiden'].value_counts().sort_values()
    minority_cluster = cluster_counts.index[0]
    n_minority = cluster_counts.iloc[0]
    print(f"\nSelected minority cluster: {minority_cluster} ({n_minority} cells)")
    print("NOTE: This cluster has no biological label. Expert annotation required.\n")

    # Save cluster assignments for inspection
    cluster_df = adata.obs[['leiden']].copy()
    cluster_df.to_csv(cfg.cluster_annotation_file)
    print(f"Leiden cluster assignments saved to {cfg.cluster_annotation_file}")

    # Extract raw (log-normalized) expression matrix
    X_full = adata.X.copy()
    cluster_ids = adata.obs['leiden'].values

    minority = X_full[cluster_ids == minority_cluster]
    majority = X_full[cluster_ids != minority_cluster]

    print(f"\nMinority (cluster {minority_cluster}): {len(minority)} cells")
    print(f"Majority (all other clusters): {len(majority)} cells")
    print(f"Imbalance ratio: {len(majority)/len(minority):.1f}:1\n")

    if len(minority) < 9:
        print("ERROR: Fewer than 9 minority cells — cannot form 3 folds with k>=2. "
              "Try increasing leiden_resolution in config.py.")
        return

    print("Running 3-fold CV...")
    results = three_fold_cv(minority, majority, cfg)

    summary = results.groupby(['method', 'classifier'])[['f1','bal_acc','precision','recall']].agg(['mean','std'])
    print("\n=== Results (mean ± std over 3 folds) ===")
    print("NOTE: No biological ground truth — do not interpret as validated detection.")
    print(summary.to_string())

    results['minority_cluster'] = minority_cluster
    results['n_minority'] = n_minority
    results.to_csv(cfg.output_file, index=False)
    print(f"\nFull results saved to {cfg.output_file}")


if __name__ == '__main__':
    main()
