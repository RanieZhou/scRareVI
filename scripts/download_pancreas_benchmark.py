#!/usr/bin/env python3
"""
Download and export Baron human pancreas and Segerstolpe human pancreas datasets.

This script:
1. Uses R/Bioconductor scRNAseq through Rscript.
2. Downloads:
   - BaronPancreasData(which="human")
   - SegerstolpePancreasData()
3. Exports each dataset as:
   - counts.mtx
   - obs.csv
   - var.csv
   - assay_names.txt
   - summary.txt
4. Optionally converts them to AnnData .h5ad for Python/scVI.

Requirements:
- R installed
- Python packages: pandas scipy anndata
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


R_CODE = r'''
args <- commandArgs(trailingOnly = TRUE)
outdir <- args[1]

if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager", repos = "https://cloud.r-project.org")
}

packages <- c(
    "scRNAseq",
    "SingleCellExperiment",
    "SummarizedExperiment",
    "Matrix"
)

for (pkg in packages) {
    if (!requireNamespace(pkg, quietly = TRUE)) {
        BiocManager::install(pkg, ask = FALSE, update = FALSE)
    }
}

suppressPackageStartupMessages({
    library(scRNAseq)
    library(SingleCellExperiment)
    library(SummarizedExperiment)
    library(Matrix)
})

dir.create(outdir, recursive = TRUE, showWarnings = FALSE)

export_sce <- function(sce, name, outdir) {
    dataset_dir <- file.path(outdir, name)
    dir.create(dataset_dir, recursive = TRUE, showWarnings = FALSE)

    assay_names <- assayNames(sce)

    if ("counts" %in% assay_names) {
        mat <- counts(sce)
        selected_assay <- "counts"
    } else {
        mat <- assay(sce, assay_names[1])
        selected_assay <- assay_names[1]
    }

    Matrix::writeMM(mat, file.path(dataset_dir, "counts.mtx"))

    obs <- as.data.frame(colData(sce))
    obs$cell_id <- colnames(sce)
    write.csv(obs, file.path(dataset_dir, "obs.csv"), row.names = FALSE, quote = TRUE)

    var <- as.data.frame(rowData(sce))
    var$gene_id <- rownames(sce)
    write.csv(var, file.path(dataset_dir, "var.csv"), row.names = FALSE, quote = TRUE)

    writeLines(assay_names, file.path(dataset_dir, "assay_names.txt"))

    summary_lines <- c(
        paste0("dataset=", name),
        paste0("n_genes=", nrow(sce)),
        paste0("n_cells=", ncol(sce)),
        paste0("selected_assay=", selected_assay),
        paste0("available_assays=", paste(assay_names, collapse = ","))
    )
    writeLines(summary_lines, file.path(dataset_dir, "summary.txt"))

    message("Exported: ", name)
    message("  genes: ", nrow(sce))
    message("  cells: ", ncol(sce))
    message("  selected assay: ", selected_assay)
}

message("Downloading Baron human pancreas...")
sce_baron <- BaronPancreasData(which = "human")
export_sce(sce_baron, "baron_human_pancreas", outdir)

message("Downloading Segerstolpe human pancreas...")
sce_seger <- SegerstolpePancreasData()
export_sce(sce_seger, "segerstolpe_human_pancreas", outdir)

message("Done.")
'''


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def write_r_script(path: Path) -> None:
    path.write_text(R_CODE, encoding="utf-8")


def make_h5ad(dataset_dir: Path) -> None:
    try:
        import anndata as ad
        import pandas as pd
        from scipy.io import mmread
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python packages. Install with:\n"
            "pip install pandas scipy anndata"
        ) from exc

    counts_path = dataset_dir / "counts.mtx"
    obs_path = dataset_dir / "obs.csv"
    var_path = dataset_dir / "var.csv"

    if not counts_path.exists():
        raise FileNotFoundError(counts_path)
    if not obs_path.exists():
        raise FileNotFoundError(obs_path)
    if not var_path.exists():
        raise FileNotFoundError(var_path)

    # R exports matrix as genes × cells.
    # AnnData expects cells × genes.
    X = mmread(counts_path).T.tocsr()

    obs = pd.read_csv(obs_path)
    var = pd.read_csv(var_path)

    # ---- obs index ----
    if "cell_id" in obs.columns:
        obs_names = obs["cell_id"].astype(str).values
        obs["cell_id_original"] = obs["cell_id"].astype(str)
    else:
        obs_names = [f"cell_{i}" for i in range(obs.shape[0])]
        obs["cell_id_original"] = obs_names

    obs.index = obs_names
    obs.index.name = None

    # Avoid index/column name conflict
    if "cell_id" in obs.columns:
        obs = obs.drop(columns=["cell_id"])

    # ---- var index ----
    if "gene_id" in var.columns:
        var_names = var["gene_id"].astype(str).values
        var["gene_id_original"] = var["gene_id"].astype(str)
    else:
        var_names = [f"gene_{i}" for i in range(var.shape[0])]
        var["gene_id_original"] = var_names

    var.index = var_names
    var.index.name = None

    # Avoid index/column name conflict
    if "gene_id" in var.columns:
        var = var.drop(columns=["gene_id"])

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.layers["counts"] = adata.X.copy()

    # Some gene names are duplicated in Segerstolpe.
    # This makes var_names unique while preserving original names in var["gene_id_original"].
    adata.var_names_make_unique()

    out_h5ad = dataset_dir.with_suffix(".h5ad")
    adata.write_h5ad(out_h5ad)
    print(f"Wrote {out_h5ad}")
    
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="data/pancreas_benchmark",
        help="Output directory.",
    )
    parser.add_argument(
        "--make-h5ad",
        action="store_true",
        help="Convert exported mtx/obs/var into h5ad files.",
    )
    args = parser.parse_args()

    if shutil.which("Rscript") is None:
        print("ERROR: Rscript not found. Install R first.", file=sys.stderr)
        sys.exit(1)

    outdir = Path(args.out).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    r_script = outdir / "_download_pancreas_benchmark.R"
    write_r_script(r_script)

    run(["Rscript", str(r_script), str(outdir)])

    if args.make_h5ad:
        for name in ["baron_human_pancreas", "segerstolpe_human_pancreas"]:
            make_h5ad(outdir / name)

    print("\nFinished.")
    print(f"Output directory: {outdir}")


if __name__ == "__main__":
    main()