"""
scANVI cross-dataset transfer: Baron (Ref) -> Segerstolpe (Query).

Transfer protocol (scArches-style):
  1. Train scVI on Baron reference (raw integer counts, layer='counts').
  2. Build scANVI from the scVI model with Baron gamma/other labels.
  3. Fine-tune scANVI on Baron (scanvi_epochs).
  4. prepare_query_anndata: align Segerstolpe genes to reference gene set.
  5. load_query_data: create query-specific model (classifier frozen by default).
  6. Fine-tune query model on Segerstolpe unlabeled cells (query_epochs).
  7. predict(soft=True) -> per-cell gamma probability.
  8. Evaluate against Segerstolpe 'gamma cell' ground-truth labels.

Metrics reported:
  f1, precision, recall, bal_acc  (hard threshold = prob_threshold)
  auprc, brier                    (from soft probabilities)

Run from the project root:
  python experiments/scanvi_pancreas_xdata/run.py
  python experiments/scanvi_pancreas_xdata/run.py --no-query-finetune
  python experiments/scanvi_pancreas_xdata/run.py --quick   # 50/10/30 epochs
  python experiments/scanvi_pancreas_xdata/run.py --max-epochs 200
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
import anndata as ad
import scvi

from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    balanced_accuracy_score, average_precision_score,
    brier_score_loss, confusion_matrix,
)

from experiments.scanvi_pancreas_xdata.config import Config


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------

def resolve_accelerator(accelerator: str) -> str:
    """Resolve 'auto' to the same mps > cuda > cpu policy used by ScRareVI."""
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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_baron(cfg: Config) -> ad.AnnData:
    """Load Baron h5ad and attach binary scANVI label column."""
    print(f"Loading reference: {cfg.ref_file}")
    adata = ad.read_h5ad(cfg.ref_file)

    # scANVI label: 'gamma' or 'other'
    adata.obs[cfg.label_col_name] = adata.obs[cfg.ref_label_col].map(
        lambda x: cfg.target_label if x == cfg.target_label else "other"
    ).astype(str)

    n_rare = (adata.obs[cfg.label_col_name] == cfg.target_label).sum()
    print(f"  Baron: {adata.shape}  |  '{cfg.target_label}': {n_rare} cells")
    return adata


def load_segerstolpe(cfg: Config) -> ad.AnnData:
    """Load Segerstolpe h5ad with quality filter; label column set to unlabeled_category."""
    print(f"Loading query: {cfg.query_file}")
    adata = ad.read_h5ad(cfg.query_file)

    before = adata.n_obs
    if cfg.quality_col in adata.obs.columns and cfg.quality_exclude:
        keep = ~adata.obs[cfg.quality_col].isin(cfg.quality_exclude)
        adata = adata[keep].copy()
    after = adata.n_obs
    print(f"  Quality filter: {before} -> {after} cells "
          f"(removed {before - after} '{cfg.quality_exclude[0]}' cells)")

    # All query cells are 'Unknown' for scANVI (unlabeled)
    adata.obs[cfg.label_col_name] = cfg.unlabeled_category

    n_rare = (adata.obs[cfg.query_label_col] == cfg.query_target_label).sum()
    print(f"  Segerstolpe: {adata.shape}  |  '{cfg.query_target_label}': {n_rare} cells")
    return adata


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                    threshold: float) -> dict:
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="scVI=50, scANVI=10, query=30 epochs — smoke test.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override scVI max_epochs (scANVI and query scale proportionally).")
    p.add_argument("--no-query-finetune", action="store_true",
                   help="Reference-only mode: align query genes, then predict with the "
                        "Baron-trained scANVI model without updating on query cells.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()

    if args.quick:
        cfg = replace(cfg, scvi_epochs=50, scanvi_epochs=10, query_epochs=30)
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
        tag = f"{tag}_refonly"

    metrics_file     = os.path.join(cfg.output_dir, f"metrics_{tag}.csv")
    predictions_file = os.path.join(cfg.output_dir, f"predictions_{tag}.csv")
    os.makedirs(cfg.output_dir, exist_ok=True)

    scvi.settings.seed = cfg.random_state
    accelerator = resolve_accelerator(cfg.accelerator)

    print("=" * 64)
    print("scANVI cross-dataset transfer: Baron -> Segerstolpe")
    print(f"  target: '{cfg.target_label}' (ref) / '{cfg.query_target_label}' (query)")
    print(f"  scVI={cfg.scvi_epochs}ep, scANVI={cfg.scanvi_epochs}ep, "
          f"query={cfg.query_epochs}ep")
    print(f"  mode={'reference-only' if args.no_query_finetune else 'query-finetuned'}")
    print(f"  accelerator={accelerator}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    adata_ref   = load_baron(cfg)
    adata_query = load_segerstolpe(cfg)

    # ── Step 1: scVI on Baron ─────────────────────────────────────────
    print("\n--- Step 1: scVI pretraining on Baron ---")
    scvi.model.SCVI.setup_anndata(
        adata_ref,
        layer=cfg.counts_layer,
        labels_key=cfg.label_col_name,
    )
    scvi_model = scvi.model.SCVI(
        adata_ref,
        n_latent=cfg.n_latent,
        n_layers=cfg.n_layers,
    )
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi_model.train(
            max_epochs=cfg.scvi_epochs,
            accelerator=accelerator,
            early_stopping=True,
        )
    print(f"  scVI done in {time.time()-t0:.0f}s")

    # ── Step 2: scANVI fine-tuning on Baron ───────────────────────────
    print("\n--- Step 2: scANVI fine-tuning on Baron ---")
    scanvi_model = scvi.model.SCANVI.from_scvi_model(
        scvi_model,
        unlabeled_category=cfg.unlabeled_category,
        labels_key=cfg.label_col_name,
    )
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scanvi_model.train(
            max_epochs=cfg.scanvi_epochs,
            accelerator=accelerator,
        )
    print(f"  scANVI done in {time.time()-t0:.0f}s")

    # ── Step 3: prepare query (gene alignment) ────────────────────────
    print("\n--- Step 3: Aligning Segerstolpe genes to Baron reference ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi.model.SCANVI.prepare_query_anndata(adata_query, scanvi_model)

    n_ref_genes   = adata_ref.n_vars
    n_query_genes = adata_query.n_vars   # after alignment = same as ref
    print(f"  Query vars after alignment: {n_query_genes} "
          f"(ref: {n_ref_genes})")

    # ── Step 4: optional query fine-tuning (scArches) ─────────────────
    if args.no_query_finetune:
        print("\n--- Step 4: Skipping query fine-tuning (reference-only mode) ---")
        pred_model = scanvi_model
    else:
        print("\n--- Step 4: Query fine-tuning on Segerstolpe (classifier frozen) ---")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            query_model = scvi.model.SCANVI.load_query_data(
                adata_query,
                scanvi_model,
                freeze_classifier=True,   # keep reference classifier fixed
            )
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            query_model.train(
                max_epochs=cfg.query_epochs,
                accelerator=accelerator,
                plan_kwargs={"weight_decay": 0.0},
            )
        print(f"  Query fine-tuning done in {time.time()-t0:.0f}s")
        pred_model = query_model

    # ── Step 5: predict on Segerstolpe ────────────────────────────────
    print("\n--- Step 5: Predicting on Segerstolpe ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # soft=True returns DataFrame: rows=cells, cols=class labels
        soft_preds = pred_model.predict(adata_query, soft=True)
        hard_preds = pred_model.predict(adata_query, soft=False)

    # Extract gamma probability column
    gamma_col = cfg.target_label   # column name in soft_preds DataFrame
    if gamma_col not in soft_preds.columns:
        raise KeyError(
            f"Class '{gamma_col}' not found in predictions. "
            f"Available: {soft_preds.columns.tolist()}"
        )
    y_prob = soft_preds[gamma_col].values
    y_pred_hard = (hard_preds == cfg.target_label).astype(int)

    # Ground-truth
    y_true = (adata_query.obs[cfg.query_label_col].values
              == cfg.query_target_label).astype(int)

    n_query_rare = int(y_true.sum())
    print(f"  Query: {adata_query.n_obs} cells, {n_query_rare} '{cfg.query_target_label}'")

    # ── Metrics ───────────────────────────────────────────────────────
    metrics = compute_metrics(y_true, y_prob, cfg.prob_threshold)
    metrics["n_ref_rare"]    = int((adata_ref.obs[cfg.label_col_name]
                                    == cfg.target_label).sum())
    metrics["n_query_rare"]  = n_query_rare
    metrics["n_query_total"] = adata_query.n_obs
    metrics["scvi_epochs"]   = cfg.scvi_epochs
    metrics["scanvi_epochs"] = cfg.scanvi_epochs
    metrics["query_epochs"]  = 0 if args.no_query_finetune else cfg.query_epochs
    metrics["mode"]          = "reference_only" if args.no_query_finetune else "query_finetuned"

    # ── Save ──────────────────────────────────────────────────────────
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)

    preds_df = pd.DataFrame({
        "y_true":      y_true,
        "y_pred_hard": y_pred_hard,
        "gamma_prob":  y_prob,
        "hard_label":  hard_preds,
    })
    preds_df.to_csv(predictions_file, index=False)

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("scANVI Baron -> Segerstolpe (gamma) — results")
    print("=" * 64)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<22} {v:.4f}")
        else:
            print(f"  {k:<22} {v}")
    print(f"\nMetrics     -> {metrics_file}")
    print(f"Predictions -> {predictions_file}")


if __name__ == "__main__":
    main()
