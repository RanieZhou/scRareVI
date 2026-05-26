"""
sc-SynO cross-dataset transfer on HLCA: Nawijn_2021 → Seibold_2020_10Xv3.

Run from the project root:
  python experiments/sc_syno_hlca_xdata/run.py
  python experiments/sc_syno_hlca_xdata/run.py --quick   # top-20 only
"""

from __future__ import annotations
import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import (
    f1_score, balanced_accuracy_score,
    precision_score, recall_score, confusion_matrix,
)
from sklearn.preprocessing import scale

from experiments.sc_syno_hlca_xdata.config import Config
from experiments.hlca_data import load_ref_and_query


# ---------------------------------------------------------------------------
# LoRAS (inline, same as other sc-SynO experiments)
# ---------------------------------------------------------------------------

def _neb_grps(data, k):
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="ball_tree").fit(data)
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
    n_min, n_maj = len(minority_train), len(majority_train)
    num_racos = max(1, (n_maj - n_min) // n_min)
    neighbourhoods = _neb_grps(minority_train, k)
    synthetic = np.concatenate([
        _loras_for_neighbourhood(nb, k, shadow, sigma, num_racos, num_afcomb)
        for nb in neighbourhoods
    ], axis=0)
    X = np.concatenate([synthetic, minority_train, majority_train])
    y = np.concatenate([np.ones(len(synthetic) + n_min), np.zeros(n_maj)])
    return X, y


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

def run_lr(X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(C=1e5, solver="lbfgs",
                             class_weight={0: 1, 1: 1}, max_iter=500)
    clf.fit(X_tr, y_tr)
    return _metrics(y_te, clf.predict(X_te), "LR")


def run_svm(X_tr, y_tr, X_te, y_te):
    clf = LinearSVC(random_state=0, tol=1e-5, max_iter=2000)
    clf.fit(scale(X_tr), y_tr)
    return _metrics(y_te, clf.predict(scale(X_te)), "SVM")


def run_knn(X_tr, y_tr, X_te, y_te):
    clf = KNeighborsClassifier(n_neighbors=10)
    clf.fit(X_tr, y_tr)
    return _metrics(y_te, clf.predict(X_te), "KNN")


def _metrics(y_te, y_pred, name):
    cm = confusion_matrix(y_te, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "classifier": name,
        "f1":        float(f1_score(y_te, y_pred, zero_division=0)),
        "bal_acc":   float(balanced_accuracy_score(y_te, y_pred)),
        "precision": float(precision_score(y_te, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_te, y_pred, zero_division=0)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

def select_hvgs(X, n_top):
    means = X.mean(axis=0)
    stds  = X.std(axis=0)
    cv    = np.divide(stds, means, where=means > 0, out=np.zeros_like(stds))
    return np.argsort(cv)[::-1][:n_top]


def _dense(mat):
    if sp.issparse(mat):
        return np.asarray(mat.todense(), dtype=np.float32)
    return np.asarray(mat, dtype=np.float32)


def _log_normalise(X, target_sum=1e4):
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    return np.log1p(X / row_sums * target_sum)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="Run top-20 features only.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    n_features_list = (20,) if args.quick else cfg.n_features_list

    print("=" * 64)
    print("sc-SynO HLCA: Nawijn_2021 → Seibold_2020_10Xv3")
    print(f"  target='{cfg.target_label}', n_features={n_features_list}, "
          f"loras_k={cfg.loras_k}")
    print("=" * 64)

    # ── Load data (raw counts) ────────────────────────────────────────
    adata_ref, adata_query = load_ref_and_query(
        hlca_file=cfg.hlca_file,
        ref_dataset=cfg.ref_dataset,
        query_dataset=cfg.query_dataset,
        counts_layer_name=cfg.counts_layer,
    )

    # Extract raw counts and log-normalize (sc-SynO protocol)
    X_ref   = _log_normalise(_dense(adata_ref.layers[cfg.counts_layer]))
    X_query = _log_normalise(_dense(adata_query.layers[cfg.counts_layer]))

    y_ref   = (adata_ref.obs[cfg.label_col].values   == cfg.target_label).astype(int)
    y_query = (adata_query.obs[cfg.label_col].values == cfg.target_label).astype(int)

    minority_ref = X_ref[y_ref == 1]
    majority_ref = X_ref[y_ref == 0]

    print(f"\n  Ref minority ({cfg.target_label}): {len(minority_ref)}")
    print(f"  Ref majority (other):              {len(majority_ref)}")
    print(f"  Imbalance ratio: {len(majority_ref)/len(minority_ref):.1f}:1")
    print(f"  Query: {len(X_query)} cells, ionocyte: {int(y_query.sum())}")
    print(f"  Genes: {X_ref.shape[1]} (shared, no alignment needed)")

    all_records = []

    for n_feat in n_features_list:
        print(f"\n--- n_features={n_feat} ---")

        # HVG selection from ref only
        top_idx = select_hvgs(X_ref, n_feat)

        ref_feat   = X_ref[:, top_idx]
        query_feat = X_query[:, top_idx]
        min_feat   = minority_ref[:, top_idx]
        maj_feat   = majority_ref[:, top_idx]

        # Baseline: no oversampling
        for clf_fn in [run_lr, run_svm, run_knn]:
            r = clf_fn(ref_feat, y_ref, query_feat, y_query)
            r.update({"n_features": n_feat, "method": "no_oversampling"})
            all_records.append(r)
            print(f"  [no_oversampling] {r['classifier']}: "
                  f"F1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}")

        # LoRAS oversampling
        k = min(cfg.loras_k, len(min_feat) - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_tr_loras, y_tr_loras = loras_oversample(
                min_feat, maj_feat, k=k,
                shadow=cfg.loras_shadow, sigma=cfg.loras_sigma,
                num_afcomb=cfg.loras_num_afcomb,
            )
        n_synthetic = len(X_tr_loras) - len(min_feat) - len(maj_feat)
        print(f"  LoRAS synthetic: {n_synthetic}")

        for clf_fn in [run_lr, run_svm, run_knn]:
            r = clf_fn(X_tr_loras, y_tr_loras, query_feat, y_query)
            r.update({"n_features": n_feat, "method": "LoRAS"})
            all_records.append(r)
            print(f"  [LoRAS          ] {r['classifier']}: "
                  f"F1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}")

    df = pd.DataFrame(all_records)
    df["ref_n_rare"]    = int(y_ref.sum())
    df["query_n_rare"]  = int(y_query.sum())
    df["query_n_total"] = len(y_query)
    df["ref_dataset"]   = cfg.ref_dataset
    df["query_dataset"] = cfg.query_dataset
    df.to_csv(cfg.results_file, index=False)

    summary = (df.groupby(["n_features", "method", "classifier"])
                 [["f1", "bal_acc", "precision", "recall"]].mean())
    summary.to_csv(cfg.metrics_file)

    print("\n" + "=" * 64)
    print("sc-SynO HLCA (Ionocyte) — summary")
    print("=" * 64)
    print(summary.to_string())
    print(f"\nResults → {cfg.results_file}")
    print(f"Metrics → {cfg.metrics_file}")


if __name__ == "__main__":
    main()
