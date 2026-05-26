"""
scANVI cross-dataset transfer on HLCA: Nawijn_2021 → Seibold_2020_10Xv3.

Run from the project root:
  python experiments/scanvi_hlca_xdata/run.py
  python experiments/scanvi_hlca_xdata/run.py --no-query-finetune   # reference-only
  python experiments/scanvi_hlca_xdata/run.py --quick
"""

from __future__ import annotations
import argparse
import os
import sys
import time
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import numpy as np
import pandas as pd
import scvi
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)

from experiments.scanvi_hlca_xdata.config import Config
from experiments.hlca_data import load_ref_and_query


def resolve_accelerator(accelerator: str) -> str:
    if accelerator != "auto":
        return accelerator
    try:
        import torch
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def compute_metrics(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "bal_acc":   float(balanced_accuracy_score(y_true, y_pred)),
        "auprc":     float(average_precision_score(y_true, y_prob)),
        "brier":     float(brier_score_loss(y_true, y_prob)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="scVI=30, scANVI=10, query=30 epochs.")
    p.add_argument("--max-epochs", type=int, default=None)
    p.add_argument("--no-query-finetune", action="store_true",
                   help="Reference-only mode: predict without query fine-tuning.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()

    if args.quick:
        cfg = replace(cfg, scvi_epochs=30, scanvi_epochs=10, query_epochs=30)
        tag = "quick"
    elif args.max_epochs is not None:
        ratio = args.max_epochs / cfg.scvi_epochs
        cfg = replace(cfg,
                      scvi_epochs=args.max_epochs,
                      scanvi_epochs=max(10, int(cfg.scanvi_epochs * ratio)),
                      query_epochs=max(30, int(cfg.query_epochs * ratio)))
        tag = f"{args.max_epochs}ep"
    else:
        tag = "full"
    if args.no_query_finetune:
        tag += "_refonly"

    metrics_file     = os.path.join(cfg.output_dir, f"metrics_{tag}.csv")
    predictions_file = os.path.join(cfg.output_dir, f"predictions_{tag}.csv")
    os.makedirs(cfg.output_dir, exist_ok=True)

    scvi.settings.seed = cfg.random_state
    accelerator = resolve_accelerator(cfg.accelerator)

    print("=" * 64)
    print("scANVI HLCA: Nawijn_2021 → Seibold_2020_10Xv3")
    print(f"  target='{cfg.target_label}'")
    print(f"  scVI={cfg.scvi_epochs}ep, scANVI={cfg.scanvi_epochs}ep, "
          f"query={cfg.query_epochs}ep")
    print(f"  mode={'reference-only' if args.no_query_finetune else 'query-finetuned'}")
    print(f"  accelerator={accelerator}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    adata_ref, adata_query = load_ref_and_query(
        hlca_file=cfg.hlca_file,
        ref_dataset=cfg.ref_dataset,
        query_dataset=cfg.query_dataset,
        counts_layer_name=cfg.counts_layer,
    )

    # Attach scANVI labels
    adata_ref.obs[cfg.label_col_name] = adata_ref.obs[cfg.label_col].map(
        lambda x: cfg.target_label if x == cfg.target_label else "other"
    ).astype(str)
    adata_query.obs[cfg.label_col_name] = cfg.unlabeled_category

    # ── Step 1: scVI on Nawijn_2021 ───────────────────────────────────
    print(f"\n--- Step 1: scVI on {cfg.ref_dataset} ---")
    scvi.model.SCVI.setup_anndata(
        adata_ref,
        layer=cfg.counts_layer,
        labels_key=cfg.label_col_name,
    )
    scvi_model = scvi.model.SCVI(adata_ref, n_latent=cfg.n_latent, n_layers=cfg.n_layers)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi_model.train(max_epochs=cfg.scvi_epochs, accelerator=accelerator,
                         early_stopping=True)
    print(f"  done in {time.time()-t0:.0f}s")

    # ── Step 2: scANVI on Nawijn_2021 ────────────────────────────────
    print(f"\n--- Step 2: scANVI on {cfg.ref_dataset} ---")
    scanvi_model = scvi.model.SCANVI.from_scvi_model(
        scvi_model,
        unlabeled_category=cfg.unlabeled_category,
        labels_key=cfg.label_col_name,
    )
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scanvi_model.train(max_epochs=cfg.scanvi_epochs, accelerator=accelerator)
    print(f"  done in {time.time()-t0:.0f}s")

    # ── Step 3: Align query genes (no-op: same 27,402-gene space) ─────
    print(f"\n--- Step 3: Preparing query ({cfg.query_dataset}) ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi.model.SCANVI.prepare_query_anndata(adata_query, scanvi_model)
    print(f"  query vars: {adata_query.n_vars}")

    # ── Step 4: Optional query fine-tuning ────────────────────────────
    if args.no_query_finetune:
        print("\n--- Step 4: Skipped (reference-only mode) ---")
        pred_model = scanvi_model
    else:
        print(f"\n--- Step 4: Query fine-tuning on {cfg.query_dataset} ---")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            query_model = scvi.model.SCANVI.load_query_data(
                adata_query, scanvi_model, freeze_classifier=True
            )
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            query_model.train(max_epochs=cfg.query_epochs, accelerator=accelerator,
                              plan_kwargs={"weight_decay": 0.0})
        print(f"  done in {time.time()-t0:.0f}s")
        pred_model = query_model

    # ── Step 5: Predict ───────────────────────────────────────────────
    print("\n--- Step 5: Predicting ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        soft_preds = pred_model.predict(adata_query, soft=True)
        hard_preds = pred_model.predict(adata_query, soft=False)

    gamma_col = cfg.target_label
    if gamma_col not in soft_preds.columns:
        raise KeyError(f"'{gamma_col}' not in predictions. "
                       f"Available: {soft_preds.columns.tolist()}")

    y_prob      = soft_preds[gamma_col].values
    y_pred_hard = (hard_preds == cfg.target_label).astype(int)
    y_true      = (adata_query.obs[cfg.label_col].values
                   == cfg.target_label).astype(int)

    n_query_rare = int(y_true.sum())
    print(f"  Query: {adata_query.n_obs:,} cells, {n_query_rare} '{cfg.target_label}'")

    # ── Metrics ───────────────────────────────────────────────────────
    metrics = compute_metrics(y_true, y_prob, cfg.prob_threshold)
    metrics.update({
        "n_ref_rare":    int((adata_ref.obs[cfg.label_col] == cfg.target_label).sum()),
        "n_query_rare":  n_query_rare,
        "n_query_total": adata_query.n_obs,
        "scvi_epochs":   cfg.scvi_epochs,
        "scanvi_epochs": cfg.scanvi_epochs,
        "query_epochs":  0 if args.no_query_finetune else cfg.query_epochs,
        "mode":          "reference_only" if args.no_query_finetune else "query_finetuned",
        "ref_dataset":   cfg.ref_dataset,
        "query_dataset": cfg.query_dataset,
    })

    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)
    pd.DataFrame({
        "y_true": y_true, "y_pred_hard": y_pred_hard,
        "ionocyte_prob": y_prob, "hard_label": hard_preds,
    }).to_csv(predictions_file, index=False)

    print("\n" + "=" * 64)
    print("scANVI HLCA — results")
    print("=" * 64)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<22} {v:.4f}")
        else:
            print(f"  {k:<22} {v}")
    print(f"\nMetrics     → {metrics_file}")
    print(f"Predictions → {predictions_file}")


if __name__ == "__main__":
    main()
