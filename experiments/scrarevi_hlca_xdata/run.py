"""
ScRareVI cross-dataset transfer on HLCA: Nawijn_2021 → Seibold_2020_10Xv3.

Protocol:
  - Fit ScRareVI on Nawijn_2021 (70,402 cells, 138 ionocytes).
  - Predict on Seibold_2020_10Xv3 (21,466 cells, 75 ionocytes).
  - Both datasets share 27,402 genes — no gene alignment.
  - Raw counts from adata.raw.X stored in layers['counts'].

Run from the project root:
  python experiments/scrarevi_hlca_xdata/run.py
  python experiments/scrarevi_hlca_xdata/run.py --quick
  python experiments/scrarevi_hlca_xdata/run.py --max-epochs 200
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
from experiments.scrarevi_hlca_xdata.config import Config
from experiments.hlca_data import load_ref_and_query


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="max_epochs=30 — smoke test.")
    p.add_argument("--max-epochs", type=int, default=None,
                   help="Override scVI max_epochs.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = Config()

    if args.quick:
        cfg = replace(cfg, max_epochs=args.max_epochs or 30)
        tag = "quick"
    elif args.max_epochs is not None:
        cfg = replace(cfg, max_epochs=args.max_epochs)
        tag = f"{cfg.max_epochs}ep"
    else:
        tag = "full"

    metrics_file     = os.path.join(cfg.output_dir, f"metrics_{tag}.csv")
    predictions_file = os.path.join(cfg.output_dir, f"predictions_{tag}.csv")
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("=" * 64)
    print("ScRareVI HLCA: Nawijn_2021 → Seibold_2020_10Xv3")
    print(f"  target='{cfg.target_label}', oversampling='{cfg.oversampling}', "
          f"classifier='{cfg.classifier}'")
    print(f"  max_epochs={cfg.max_epochs}, mode={tag}")
    print("=" * 64)

    # ── Load data ─────────────────────────────────────────────────────
    adata_ref, adata_query = load_ref_and_query(
        hlca_file=cfg.hlca_file,
        ref_dataset=cfg.ref_dataset,
        query_dataset=cfg.query_dataset,
        counts_layer_name=cfg.counts_layer,
    )

    # ── Fit on Nawijn_2021 ────────────────────────────────────────────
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

    print(f"\n--- Fitting on {cfg.ref_dataset} ---")
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pipe.fit(
            adata_ref,
            rare_label_col = cfg.label_col,
            target_label   = cfg.target_label,
            max_epochs     = cfg.max_epochs,
            layer          = cfg.counts_layer,
        )
    fit_time = time.time() - t0
    print(f"  fit done in {fit_time:.0f}s")

    # ── Predict on Seibold_2020_10Xv3 ────────────────────────────────
    print(f"\n--- Predicting on {cfg.query_dataset} ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        preds = pipe.predict(adata_query)

    y_true = (adata_query.obs[cfg.label_col].values
              == cfg.target_label).astype(int)
    y_prob = preds["rare_prob"].values
    y_gate = preds["is_rare_call"].values.astype(int)

    n_query_rare = int(y_true.sum())
    print(f"  Query: {adata_query.n_obs:,} cells, "
          f"{n_query_rare} '{cfg.target_label}'")

    # ── Metrics ───────────────────────────────────────────────────────
    metrics = compute_all_metrics(y_true, y_prob, threshold=cfg.prob_threshold)
    metrics["gated_f1"]        = float(f1_score(y_true, y_gate, zero_division=0))
    metrics["gated_precision"] = float(precision_score(y_true, y_gate, zero_division=0))
    metrics["gated_recall"]    = float(recall_score(y_true, y_gate, zero_division=0))
    metrics["n_ref_rare"]      = int((adata_ref.obs[cfg.label_col]
                                      == cfg.target_label).sum())
    metrics["n_query_rare"]    = n_query_rare
    metrics["n_query_total"]   = adata_query.n_obs
    metrics["fit_seconds"]     = round(fit_time, 1)
    metrics["ref_dataset"]     = cfg.ref_dataset
    metrics["query_dataset"]   = cfg.query_dataset

    # ── Save ──────────────────────────────────────────────────────────
    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)
    preds.assign(y_true=y_true).to_csv(predictions_file, index=False)

    # ── Summary ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print(f"ScRareVI HLCA '{cfg.target_label}' — results")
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
