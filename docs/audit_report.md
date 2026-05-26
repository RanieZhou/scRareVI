# sc-SynO Reproduction Audit Report

**Date**: 2026-05-25  
**Scope**: Data and source-code audit for reproducing sc-SynO on E-MTAB-7869 and GSE130710  
**Constraint**: No data deleted/moved/overwritten; no large downloads; oversampling only inside training splits

---

## 1. Dataset Audit

### 1.1 E-MTAB-7869 (Vidal et al. 2019 — "Transcriptional heterogeneity of fibroblasts is a hallmark of the aging heart")

| File | Genes | Cells | Sample | Age |
|------|-------|-------|--------|-----|
| Y1.csv | 27,998 | 3,822 | Young1 | 12 weeks |
| Y2.csv | 27,998 | 5,526 | Young2 | 12 weeks |
| Y3.csv | **10,891** | 5,479 | Young3 | 12 weeks |
| O1.csv | 27,998 | 5,806 | Old1 | 18 months |
| O2.csv | 27,998 | 4,305 | Old2 | 18 months |
| O3.csv | 27,998 | 2,870 | Old3 | 18 months |

**Format**: genes × cells raw count matrices (rows = genes, cols = cell barcodes), no header gene column.

**CRITICAL FINDING — NO PER-CELL ANNOTATIONS**:  
The SDRF file contains only sample-level metadata (age, sex, strain, organism part). There are **no cluster IDs, cell-type labels, or rare-cell annotations** anywhere in the local data. Y3.csv also has a different gene count (10,891 vs 27,998), indicating it was filtered separately.

**Consequence**: sc-SynO cannot be run on E-MTAB-7869 in a biologically validated manner without first performing clustering (e.g., Seurat or scanpy Leiden) and expert annotation of rare clusters. The minimal script (`experiments/sc_syno_emtab7869/run.py`) performs automated Leiden clustering on O1.csv and uses the **smallest cluster as a surrogate rare class**. Results report internal classification consistency only — no biological ground-truth label is available to validate the "rare" cluster identity.

**Gene count mismatch**: Y3.csv has 10,891 genes vs 27,998 in all other files. Combining all six samples requires computing the gene intersection. The minimal script uses O1.csv alone to avoid this complexity.

---

### 1.2 GSE130710 (Linscheid et al. 2019 — cardiac cell atlas)

| File | Content |
|------|---------|
| GSE130710_normdata.csv.gz | 27,998 genes × 5,357 cells, normalized counts |
| GSE130710_metadata.csv.gz | 5,357 cells × 10 columns, includes `clustAnnot` |

**Cell type distribution (`clustAnnot`)**:

| Cell type | Count | Minority candidate |
|-----------|-------|--------------------|
| Epicardial cells | 745 | |
| Fibroblasts I | 707 | |
| Sinus node myocytes | 668 | |
| Adipocytes III | 629 | |
| Vascular endothelial cells | 561 | |
| Adipocytes II | 416 | |
| Adipocytes I | 328 | |
| Epithelial cells | 316 | |
| Neurons | 306 | |
| Endocardial cells | 249 | |
| Fibroblasts II | 231 | |
| **Macrophages** | **201** | ← rarest; used as minority class |

**Status**: Ground-truth annotations present. sc-SynO can be reproduced directly. Macrophages (201 cells) are the rarest annotated cell type and are used as the minority class.

**Metadata columns**: `cell_ID, nCount_RNA, nFeature_RNA, percent.mito, percent.ribo, sample_ID, pANN, pANNPredictions, clust.res.0.8, clustAnnot`

---

## 2. Source Code Audit

### 2.1 LoRAS Package (`baseline/LoRAS/loras/loras.py`)

- **API**: `fit_resample(maj_class_points, min_class_points, k, ...)`
- Uses `concurrent.futures.ProcessPoolExecutor` — may be slow or cause pickling issues on macOS due to fork limitations.
- Default k: `5 if len(min_class_points)<100 else 30`
- This package is **not used by the sc-SynO notebooks**; the notebooks implement LoRAS inline.

### 2.2 sc-SynO Notebooks (`baseline/sc-SynO/`)

**Two use cases**:
| Notebook | Dataset | Minority class | n_min | n_maj | n_features |
|----------|---------|----------------|-------|-------|------------|
| Glial_cells/CV_glial_20.ipynb | E-MTAB (cardiac glial) | Glial cells (cluster 7) | 17 | 8,618 | 20 |
| Proliferative_cardiomyocytes/CV_cluster11_20.ipynb | Integrated FztDU+BL6 | proCM (cluster 11) | 625 | 16,383 | 23 |

**Inputs required**: pre-processed `preprocessed_minority.csv` and `preprocessed_majority.csv` — these come from the Seurat R pipeline (not included in the Python notebooks). The R script (`R_scripts/R script for scSynO.R`) generates them.

**LoRAS inline implementation** (used in notebooks, differs from pip package):
```python
def Neb_grps(data, near_neb):       # k-NN neighbourhood indices
def LoRAS(data, num_samples, shadow, sigma, num_RACOS, num_afcomb):  # per-neighbourhood
def LoRAS_gen(num_samples, shadow, sigma, num_RACOS, num_afcomb):    # whole minority set
```

**LoRAS hyperparameters per notebook**:
- Glial (n_min=17): `num_samples=3, shadow=100, sigma=0.005, num_afcomb=50`
- proCM (n_min=625): `num_samples=30, shadow=100, sigma=0.005, num_afcomb=50`
- `num_RACOS = (n_maj_train - n_min_train) // n_min_train`  ← balances minority to match majority count

**Classifiers**: Logistic Regression (`C=1e5, lbfgs, multinomial`), LinearSVC, KNN (k=10).

**3-fold CV implementation**:
1. Shuffle minority and majority arrays with `RandomState(seed=93)`.
2. Partition: `a = n_min//3, b = n_maj//3`.
3. Three folds — each fold uses 2/3 for training, 1/3 for test.
4. **LoRAS applied only to training minority cells** — test folds are never oversampled. ✓

**BUG FOUND in original notebooks** (both `CV_glial_20.ipynb` and `CV_cluster11_20.ipynb`):  
In cell creating `lab_2_tst` and `lab_3_tst`, the label array sizes use `len(fold_1_min)` and `len(fold_1_maj)` instead of the corresponding fold sizes. This causes incorrect label assignment for folds 2 and 3 when fold sizes are unequal (which they are when `n % 3 != 0`). The minimal scripts correct this bug.

### 2.3 R Script (`baseline/sc-SynO/R_scripts/R script for scSynO.R`)

Full Seurat pipeline: load raw FASTQ outputs (kallisto/bustools or CellRanger), QC filter, normalize, PCA, Harmony batch correction, UMAP, Leiden clustering, `FindAllMarkers`, export top-N marker gene count matrices as CSVs. This upstream step is **required before the Python notebooks can run**. We reproduce it in Python using scanpy for E-MTAB-7869.

---

## 3. Reproduction Strategy

### GSE130710 — Full reproduction possible

**File**: `experiments/sc_syno_gse130710/run.py`

1. Load `GSE130710_normdata.csv.gz` and `GSE130710_metadata.csv.gz`.
2. Minority = Macrophages (201 cells); Majority = all other 5,156 cells.
3. Feature selection: top 20 highly variable genes by normalized dispersion (scanpy-style, applied to full training data within each fold to prevent data leakage).
4. 3-fold CV with LoRAS oversampling on training split only.
5. Report F1, balanced accuracy, precision, recall for LR, SVM, KNN.

### E-MTAB-7869 — Partial reproduction (no ground-truth annotations)

**File**: `experiments/sc_syno_emtab7869/run.py`

**WARNING: No biological rare-cell annotation available. Labels are automated Leiden cluster IDs.**

1. Load O1.csv (27,998 genes × 5,806 cells).
2. Log1p normalize (Seurat-equivalent: `log1p(counts / colSum * 10000)`).
3. Scanpy: PCA (50 components) → k-NN graph (k=15) → Leiden clustering (resolution=0.5).
4. Select smallest cluster as minority (with count printed for inspection).
5. Feature selection: top 20 HVGs within training split.
6. 3-fold CV with LoRAS.
7. Results reported as internal consistency only — no biological validation possible.

---

## 4. Key Constraints Verified

| Constraint | Status |
|------------|--------|
| No original data deleted/moved/overwritten | ✓ Scripts read-only on data/ |
| No large data downloads | ✓ Only local files used |
| Oversampling inside training split only | ✓ LoRAS called on train folds, test folds untouched |
| Synthetic samples not used for calibration/test | ✓ Test metrics computed on original cells |
| No fabricated rare-cell labels | ✓ E-MTAB-7869 uses Leiden clusters, clearly disclosed |

---

## 5. Dependencies

```
numpy >= 1.24
pandas >= 1.5
scikit-learn >= 1.2
scipy >= 1.10
scanpy >= 1.9      # for E-MTAB-7869 preprocessing
```

All confirmed available in the current environment.

---

## 6. Output Structure

```
outputs/
└── results/
    ├── sc_syno_gse130710_results.csv   # 3-fold metrics per classifier/method
    └── sc_syno_emtab7869_results.csv
```
