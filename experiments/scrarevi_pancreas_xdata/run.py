"""
ScRareVI cross-dataset transfer: Baron (Ref) → Segerstolpe (Query).

Protocol:
  - Fit ScRareVI on the FULL Baron dataset (8569 cells, 255 gamma).
  - Predict on Segerstolpe (3386 cells after quality filter, 197 gamma).
  - Gene mismatch (20125 vs 26179 genes) handled by pipeline._align_query_genes:
    query is projected onto the 18936 shared genes; missing ref genes are zero-padded.
  - Ground-truth: Segerstolpe cell.type == 'gamma cell'.

No CV — this is a single train/predict run (full cross-dataset transfer).

Run from the project root:
  python experiments/scrarevi_pancreas_xdata/run.py
  python experiments/scrarevi_pancreas_xdata/run.py --quick    # max_epochs=50
  python experiments/scrarevi_pancreas_xdata/run.py --max-epochs 200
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
from sklearn.metrics import f1_score, precision_score, recall_score

from scRareVI import ScRareVI
from scRareVI.metrics import compute_all_metrics
from experiments.scrarevi_pancreas_xdata.config import Config
from experiments.scrarevi_pancreas_xdata.data   import load_baron_ref, load_segerstolpe_query


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="max_epochs=50 — smoke test.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override scVI max_epochs.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()
    default_epochs = cfg.max_epochs

    if args.quick:
        cfg = replace(cfg, max_epochs=args.max_epochs or 50)
    elif args.max_epochs is not None:
        cfg = replace(cfg, max_epochs=args.max_epochs)

    if args.quick:
        metrics_file = os.path.join(cfg.output_dir, "metrics_quick.csv")
        predictions_file = os.path.join(cfg.output_dir, "predictions_quick.csv")
    elif args.max_epochs is not None and cfg.max_epochs != default_epochs:
        metrics_file = os.path.join(cfg.output_dir, f"metrics_{cfg.max_epochs}ep.csv")
        predictions_file = os.path.join(cfg.output_dir, f"predictions_{cfg.max_epochs}ep.csv")
    else:
        metrics_file = cfg.metrics_file
        predictions_file = cfg.predictions_file

    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 64)
    print("ScRareVI cross-dataset transfer: Baron → Segerstolpe")
    print(f"  target     : '{cfg.target_label}' (ref) / '{cfg.query_target_label}' (query)")
    print(f"  oversampling={cfg.oversampling}, classifier={cfg.classifier}, "
          f"calibration={cfg.calibration}")
    print(f"  max_epochs={cfg.max_epochs}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    adata_ref   = load_baron_ref(cfg)
    adata_query = load_segerstolpe_query(cfg)

    n_ref_genes   = adata_ref.n_vars
    n_query_genes = adata_query.n_vars
    common = len(set(adata_ref.var_names) & set(adata_query.var_names))
    print(f"\n  Gene overlap: ref={n_ref_genes}, query={n_query_genes}, "
          f"shared={common} ({common/n_ref_genes*100:.1f}% of ref genes)")

    # ── Fit on Baron ──────────────────────────────────────────────────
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
    print(f"\n  scVI accelerator: {pipe._resolve_accelerator()}")

    print("\n--- Fitting on Baron (reference) ---")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pipe.fit(
            adata_ref,
            rare_label_col = cfg.ref_label_col,
            target_label   = cfg.target_label,
            max_epochs     = cfg.max_epochs,
            layer          = cfg.counts_layer,
        )
    fit_time = time.time() - t0
    print(f"  fit done in {fit_time:.0f}s")

    # ── Predict on Segerstolpe ────────────────────────────────────────
    print("\n--- Predicting on Segerstolpe (query) ---")
    with warnings.catch_warnings():
        # _align_query_genes emits RuntimeWarning for missing genes; expected here
        warnings.simplefilter("always", RuntimeWarning)
        preds = pipe.predict(adata_query)

    # Ground-truth: gamma cell in Segerstolpe
    y_true = (adata_query.obs[cfg.query_label_col].values
              == cfg.query_target_label).astype(int)
    y_prob = preds["rare_prob"].values
    y_gate = preds["is_rare_call"].values.astype(int)

    n_query_rare = int(y_true.sum())
    print(f"  Query: {adata_query.n_obs} cells, {n_query_rare} '{cfg.query_target_label}'")

    # ── Metrics ───────────────────────────────────────────────────────
    metrics = compute_all_metrics(y_true, y_prob, threshold=cfg.prob_threshold)
    metrics["gated_f1"]        = float(f1_score(y_true, y_gate, zero_division=0))
    metrics["gated_precision"] = float(precision_score(y_true, y_gate, zero_division=0))
    metrics["gated_recall"]    = float(recall_score(y_true, y_gate, zero_division=0))
    metrics["n_ref_rare"]      = int((adata_ref.obs[cfg.ref_label_col]
                                      == cfg.target_label).sum())
    metrics["n_query_rare"]    = n_query_rare
    metrics["n_query_total"]   = adata_query.n_obs
    metrics["fit_seconds"]     = round(fit_time, 1)

    # ── Save ──────────────────────────────────────────────────────────
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)

    preds = preds.assign(y_true=y_true)
    preds.to_csv(predictions_file, index=False)

    # ── Print summary ─────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("Results: Baron → Segerstolpe (gamma)")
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
