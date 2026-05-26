"""
sc-SynO cross-dataset transfer: Baron (Ref) -> Segerstolpe (Query).

Protocol (faithful to sc-SynO notebook logic):
  1. Load Baron h5ad raw counts; log-normalise (normalize_total + log1p).
  2. Load Segerstolpe h5ad; apply quality filter; log-normalise.
  3. Align to shared gene set (18,936 genes).
  4. For each n_features in (20, 50):
       a. Select top-HVG features from Baron (training data only, no leakage).
       b. LoRAS oversample Baron gamma (minority) vs. rest (majority).
       c. Train classifiers: Logistic Regression, LinearSVC, k-NN.
       d. Predict on Segerstolpe; evaluate against 'gamma cell' ground-truth.
  5. Save per-classifier metrics and a summary CSV.

No CV here — this is a single train (Baron) / predict (Segerstolpe) run,
mirroring the cross-dataset transfer setting used for scRareVI.

Run from the project root:
  python experiments/sc_syno_pancreas_xdata/run.py
  python experiments/sc_syno_pancreas_xdata/run.py --quick   # top-20 only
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
import anndata as ad

from experiments.sc_syno_pancreas_xdata.config import Config


# ---------------------------------------------------------------------------
# LoRAS inline (transcribed from sc-SynO notebook)
# ---------------------------------------------------------------------------

def _neb_grps(data: np.ndarray, k: int) -> np.ndarray:
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="ball_tree").fit(data)
    _, indices = nbrs.kneighbors(data)
    return np.asarray([data[idx] for idx in indices])


def _loras_for_neighbourhood(
    neighbourhood: np.ndarray,
    k: int, shadow: int, sigma: float,
    num_racos: int, num_afcomb: int,
) -> np.ndarray:
    np.random.seed(42)
    shadow_pts = []
    for i in range(k):
        q = neighbourhood[i]
        for _ in range(shadow):
            shadow_pts.append(q + np.random.normal(0, sigma, size=q.shape))
    shadow_arr = np.array(shadow_pts)          # (k*shadow, n_features)

    synthetic = []
    for _ in range(num_racos):
        idx = np.random.randint(k * shadow, size=num_afcomb)
        w = np.random.randint(1, 100, size=num_afcomb).astype(float)
        w /= w.sum()
        synthetic.append(w @ shadow_arr[idx])
    return np.array(synthetic)


def loras_oversample(
    minority_train: np.ndarray, majority_train: np.ndarray,
    k: int, shadow: int, sigma: float, num_afcomb: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Oversample minority to balance with majority; returns (X, y)."""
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
    y = np.concatenate([
        np.ones(len(synthetic) + n_min),
        np.zeros(n_maj),
    ])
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


def _metrics(y_te, y_pred, name: str) -> dict:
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
# Feature selection (HVG by coefficient of variation, from sc-SynO notebooks)
# ---------------------------------------------------------------------------

def select_hvgs(X: np.ndarray, n_top: int) -> np.ndarray:
    means = X.mean(axis=0)
    stds  = X.std(axis=0)
    cv    = np.divide(stds, means, where=means > 0, out=np.zeros_like(stds))
    return np.argsort(cv)[::-1][:n_top]


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------

def _dense(mat) -> np.ndarray:
    if sp.issparse(mat):
        return np.asarray(mat.todense())
    return np.asarray(mat)


def _log_normalise(X: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Normalize each cell to target_sum then log1p (mirrors Seurat LogNormalize)."""
    row_sums = X.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)   # avoid div-by-zero
    return np.log1p(X / row_sums * target_sum)


def load_baron(cfg: Config):
    """Return (X_lognorm, y_binary, gene_names)."""
    print(f"Loading reference: {cfg.ref_file}")
    adata = ad.read_h5ad(cfg.ref_file)

    layer = cfg.counts_layer
    X_raw = _dense(adata.layers[layer] if layer in adata.layers else adata.X)
    X_log = _log_normalise(X_raw.astype(np.float32))

    y = (adata.obs[cfg.ref_label_col].values == cfg.target_label).astype(int)
    n_rare = int(y.sum())
    print(f"  Baron: {adata.shape}  |  '{cfg.target_label}': {n_rare} cells")
    return X_log, y, np.array(adata.var_names)


def load_segerstolpe(cfg: Config):
    """Return (X_lognorm, y_binary, gene_names) after quality filter."""
    print(f"Loading query: {cfg.query_file}")
    adata = ad.read_h5ad(cfg.query_file)

    # Quality filter
    before = adata.n_obs
    if cfg.quality_col in adata.obs.columns and cfg.quality_exclude:
        keep = ~adata.obs[cfg.quality_col].isin(cfg.quality_exclude)
        adata = adata[keep].copy()
    after = adata.n_obs
    print(f"  Quality filter: {before} -> {after} cells "
          f"(removed {before - after} '{cfg.quality_exclude[0]}' cells)")

    layer = cfg.counts_layer
    X_raw = _dense(adata.layers[layer] if layer in adata.layers else adata.X)
    X_log = _log_normalise(X_raw.astype(np.float32))

    y = (adata.obs[cfg.query_label_col].values == cfg.query_target_label).astype(int)
    n_rare = int(y.sum())
    print(f"  Segerstolpe: {adata.shape}  |  '{cfg.query_target_label}': {n_rare} cells")
    return X_log, y, np.array(adata.var_names)


def align_genes(
    X_ref: np.ndarray, genes_ref: np.ndarray,
    X_query: np.ndarray, genes_query: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project both matrices onto shared genes (intersection), same column order."""
    shared = sorted(set(genes_ref) & set(genes_query))
    print(f"  Gene alignment: ref={len(genes_ref)}, query={len(genes_query)}, "
          f"shared={len(shared)} ({len(shared)/len(genes_ref)*100:.1f}% of ref genes)")

    ref_idx   = {g: i for i, g in enumerate(genes_ref)}
    query_idx = {g: i for i, g in enumerate(genes_query)}

    ref_cols   = [ref_idx[g]   for g in shared]
    query_cols = [query_idx[g] for g in shared]

    return X_ref[:, ref_cols], X_query[:, query_cols]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="Run top-20 features only (faster smoke test).")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    n_features_list = (20,) if args.quick else cfg.n_features_list

    print("=" * 64)
    print("sc-SynO cross-dataset transfer: Baron -> Segerstolpe")
    print(f"  target: '{cfg.target_label}' (ref) / '{cfg.query_target_label}' (query)")
    print(f"  n_features: {n_features_list}, loras_k={cfg.loras_k}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    X_ref,   y_ref,   genes_ref   = load_baron(cfg)
    X_query, y_query, genes_query = load_segerstolpe(cfg)

    # ── Gene alignment ────────────────────────────────────────────────
    X_ref_aligned, X_query_aligned = align_genes(
        X_ref, genes_ref, X_query, genes_query
    )

    minority_ref = X_ref_aligned[y_ref == 1]   # Baron gamma cells
    majority_ref = X_ref_aligned[y_ref == 0]   # Baron non-gamma cells

    print(f"\n  Ref minority ({cfg.target_label}): {len(minority_ref)}")
    print(f"  Ref majority (other):              {len(majority_ref)}")
    print(f"  Imbalance ratio: {len(majority_ref)/len(minority_ref):.1f}:1")
    print(f"\n  Query cells: {len(X_query_aligned)}, "
          f"gamma cell: {int(y_query.sum())}")

    all_records = []

    for n_feat in n_features_list:
        print(f"\n--- n_features={n_feat} ---")

        # Feature selection: from Baron training data only (no query leakage)
        top_idx = select_hvgs(X_ref_aligned, n_feat)

        ref_feat   = X_ref_aligned[:, top_idx]
        query_feat = X_query_aligned[:, top_idx]

        min_feat = minority_ref[:, top_idx]
        maj_feat = majority_ref[:, top_idx]

        # ── Baseline: no oversampling ──────────────────────────────────
        for clf_fn in [run_lr, run_svm, run_knn]:
            r = clf_fn(ref_feat, y_ref, query_feat, y_query)
            r.update({"n_features": n_feat, "method": "no_oversampling"})
            all_records.append(r)
            print(f"  [{r['method']:>16s}] {r['classifier']}: "
                  f"F1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}")

        # ── LoRAS oversampling ─────────────────────────────────────────
        k = min(cfg.loras_k, len(min_feat) - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            X_tr_loras, y_tr_loras = loras_oversample(
                min_feat, maj_feat,
                k=k, shadow=cfg.loras_shadow,
                sigma=cfg.loras_sigma, num_afcomb=cfg.loras_num_afcomb,
            )
        n_synthetic = len(X_tr_loras) - len(min_feat) - len(maj_feat)
        print(f"  LoRAS synthetic cells: {n_synthetic}")

        for clf_fn in [run_lr, run_svm, run_knn]:
            r = clf_fn(X_tr_loras, y_tr_loras, query_feat, y_query)
            r.update({"n_features": n_feat, "method": "LoRAS"})
            all_records.append(r)
            print(f"  [{r['method']:>16s}] {r['classifier']}: "
                  f"F1={r['f1']:.3f}  P={r['precision']:.3f}  R={r['recall']:.3f}")

    # ── Save results ──────────────────────────────────────────────────
    df = pd.DataFrame(all_records)
    df["ref_n_rare"]    = int(y_ref.sum())
    df["query_n_rare"]  = int(y_query.sum())
    df["query_n_total"] = len(y_query)
    df.to_csv(cfg.results_file, index=False)

    summary = (df.groupby(["n_features", "method", "classifier"])
                 [["f1", "bal_acc", "precision", "recall"]]
                 .mean())
    summary.to_csv(cfg.metrics_file)

    print("\n" + "=" * 64)
    print("sc-SynO Baron -> Segerstolpe (gamma) — summary")
    print("=" * 64)
    print(summary.to_string())
    print(f"\nDetailed results -> {cfg.results_file}")
    print(f"Summary metrics  -> {cfg.metrics_file}")


if __name__ == "__main__":
    main()
