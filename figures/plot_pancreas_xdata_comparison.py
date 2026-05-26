from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"


def _read_first(path: str) -> dict:
    return pd.read_csv(ROOT / path).iloc[0].to_dict()


def main() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E5E1DA",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })

    syno = pd.read_csv(ROOT / "outputs/results/sc_syno_pancreas_xdata/metrics.csv")
    syno_best = syno.loc[syno["f1"].idxmax()].to_dict()
    scanvi_ref = _read_first("outputs/results/scanvi_pancreas_xdata/metrics_full_refonly.csv")
    scanvi_ft = _read_first("outputs/results/scanvi_pancreas_xdata/metrics_full.csv")
    scrarevi = _read_first("outputs/results/scrarevi_pancreas_xdata/metrics.csv")
    sccad_raw = _read_first("outputs/results/sccad_pancreas_xdata/metrics.csv")
    sccad_target = {
        "f1": sccad_raw["oracle_f1"],
        "precision": sccad_raw["oracle_precision"],
        "recall": sccad_raw["oracle_recall"],
    }

    ref_rows = [
        ("sc-SynO\nbest", syno_best),
        ("scCAD\ntarget-match*", sccad_target),
        ("scANVI\nref-only", scanvi_ref),
        ("ScRareVI", scrarevi),
    ]
    metrics = ["f1", "precision", "recall"]
    metric_labels = ["F1", "Precision", "Recall"]
    colors = {
        "sc-SynO\nbest": "#B7A99A",
        "scCAD\ntarget-match*": "#A9B87E",
        "scANVI\nref-only": "#8A9199",
        "ScRareVI": "#4F7F6B",
        "scANVI\nquery-ft": "#C08A77",
    }

    fig, axes = plt.subplots(
        1, 2, figsize=(9.0, 3.15), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Panel A: fair reference-only comparison.
    ax = axes[0]
    x = np.arange(len(metric_labels))
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    for offset, (name, row) in zip(offsets, ref_rows):
        vals = [float(row[m]) for m in metrics]
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=name.replace("\n", " "),
            color=colors[name],
            edgecolor="white",
            linewidth=0.7,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=0,
            )

    ax.set_title("A. Reference-only transfer")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.58),
        borderaxespad=0.0,
        ncol=1,
    )
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.text(
        0.01,
        -0.30,
        "* scCAD rare cluster selected using target information; raw union F1=0.35.",
        transform=ax.transAxes,
        fontsize=7,
        color="#555555",
    )

    # Panel B: probability metrics and the transductive scANVI upper reference.
    ax = axes[1]
    prob_rows = [
        ("scANVI\nref-only", scanvi_ref),
        ("ScRareVI", scrarevi),
        ("scANVI\nquery-ft", scanvi_ft),
    ]
    prob_metrics = ["f1", "auprc"]
    prob_labels = ["F1", "AUPRC"]
    x = np.arange(len(prob_labels))
    width = 0.23
    offsets = [-width, 0, width]
    for offset, (name, row) in zip(offsets, prob_rows):
        vals = [float(row[m]) for m in prob_metrics]
        hatch = "//" if name == "scANVI\nquery-ft" else None
        alpha = 0.72 if name == "scANVI\nquery-ft" else 1.0
        bars = ax.bar(
            x + offset,
            vals,
            width=width,
            label=name.replace("\n", " "),
            color=colors[name],
            edgecolor="white",
            linewidth=0.7,
            hatch=hatch,
            alpha=alpha,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.018,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_title("B. Probabilistic metrics")
    ax.set_xticks(x)
    ax.set_xticklabels(prob_labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.legend(
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.70),
        borderaxespad=0.0,
    )
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.text(
        0.02,
        -0.28,
        "Hatched: scANVI uses unlabeled query cells for adaptation.",
        transform=ax.transAxes,
        fontsize=7,
        color="#555555",
    )

    fig.suptitle(
        "Baron -> Segerstolpe pancreas gamma-cell transfer",
        y=1.02,
        fontsize=11,
    )
    fig.tight_layout(w_pad=4.2)

    for ext in ("png", "pdf", "svg"):
        path = OUT / f"pancreas_xdata_method_comparison.{ext}"
        fig.savefig(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
