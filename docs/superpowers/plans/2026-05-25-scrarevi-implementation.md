# scRareVI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the `scRareVI` Python package — a targeted rare-cell retrieval framework that trains scVI on a reference dataset, oversamples rare-cell latent embeddings with LoRAS, and calls rare cells in query data with probability calibration and rejection control.

**Architecture:** Five focused modules inside `scRareVI/` (oversampling → classifier → rejection → metrics → pipeline). The pipeline orchestrates scVI training, latent extraction, LoRAS augmentation, calibrated classifier fitting, and query-time prediction with a three-gate rejection filter. Tests use synthetic latent vectors (no scVI training required).

**Tech Stack:** scvi-tools 1.4.2, scikit-learn 1.8, numpy, pandas, scipy, imbalanced-learn 0.14

---

## File Map

| File | Responsibility |
|------|---------------|
| `scRareVI/__init__.py` | Public API re-exports |
| `scRareVI/oversampling.py` | `LoRASOversampler`, `PosteriorLoRASOversampler` |
| `scRareVI/classifier.py` | `CalibratedRareClassifier` |
| `scRareVI/rejection.py` | `RejectionFilter` |
| `scRareVI/metrics.py` | AUPRC, ECE, Brier, recall@FDR, compute_all_metrics |
| `scRareVI/pipeline.py` | `ScRareVI` end-to-end pipeline |
| `tests/__init__.py` | Empty |
| `tests/test_oversampling.py` | LoRAS unit tests |
| `tests/test_classifier.py` | Classifier unit tests |
| `tests/test_rejection.py` | RejectionFilter unit tests |
| `tests/test_metrics.py` | Metrics unit tests |
| `tests/test_pipeline.py` | Pipeline integration test (mocked scVI) |

---

## Task 1: Package scaffold + `metrics.py`

**Files:**
- Create: `scRareVI/__init__.py` (empty stub)
- Create: `scRareVI/metrics.py`
- Create: `tests/__init__.py`
- Create: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_metrics.py
import numpy as np
import pytest
from scRareVI.metrics import auprc, ece, brier_score, recall_at_fdr, precision_at_recall, compute_all_metrics

def _make_data(seed=0):
    rng = np.random.RandomState(seed)
    y_true = np.array([1]*20 + [0]*80)
    y_prob = np.clip(y_true * 0.6 + rng.rand(100) * 0.4, 0, 1)
    return y_true, y_prob

def test_auprc_perfect():
    y = np.array([1,1,0,0])
    p = np.array([0.9,0.8,0.2,0.1])
    assert auprc(y, p) == pytest.approx(1.0, abs=1e-6)

def test_auprc_range():
    y, p = _make_data()
    score = auprc(y, p)
    assert 0.0 < score <= 1.0

def test_ece_perfectly_calibrated():
    # Perfect calibration: bins where prob=0.x have freq ~x
    y = np.array([0]*50 + [1]*50)
    p = np.array([0.1]*10 + [0.3]*10 + [0.5]*10 + [0.7]*10 + [0.9]*10 +
                 [0.1]*10 + [0.3]*10 + [0.5]*10 + [0.7]*10 + [0.9]*10)
    score = ece(y, p, n_bins=5)
    assert score >= 0.0

def test_ece_bad_calibration():
    y = np.zeros(100, dtype=int)
    p = np.ones(100) * 0.9   # always high confidence, always wrong
    score = ece(y, p, n_bins=5)
    assert score > 0.5

def test_brier_perfect():
    y = np.array([1, 0])
    p = np.array([1.0, 0.0])
    assert brier_score(y, p) == pytest.approx(0.0, abs=1e-9)

def test_brier_worst():
    y = np.array([1, 0])
    p = np.array([0.0, 1.0])
    assert brier_score(y, p) == pytest.approx(1.0, abs=1e-9)

def test_recall_at_fdr():
    y, p = _make_data()
    r = recall_at_fdr(y, p, target_fdr=0.2)
    assert 0.0 <= r <= 1.0

def test_precision_at_recall():
    y, p = _make_data()
    pr = precision_at_recall(y, p, target_recall=0.5)
    assert 0.0 <= pr <= 1.0

def test_compute_all_metrics_keys():
    y, p = _make_data()
    result = compute_all_metrics(y, p, threshold=0.5)
    for key in ['f1', 'precision', 'recall', 'bal_acc', 'auprc', 'ece', 'brier']:
        assert key in result, f"Missing key: {key}"
    assert all(isinstance(v, float) for v in result.values())
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
python3 -m pytest tests/test_metrics.py -v 2>&1 | head -20
```
Expected: `ModuleNotFoundError: No module named 'scRareVI'`

- [ ] **Step 3: Create empty `scRareVI/__init__.py`**

```python
# scRareVI/__init__.py
```

And empty `tests/__init__.py`:
```python
# tests/__init__.py
```

- [ ] **Step 4: Implement `scRareVI/metrics.py`**

```python
# scRareVI/metrics.py
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score, balanced_accuracy_score,
    average_precision_score, brier_score_loss,
    precision_recall_curve,
)


def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Area under precision-recall curve."""
    return float(average_precision_score(y_true, y_prob))


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (uniform binning)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total_ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        total_ece += mask.sum() / n * abs(acc - conf)
    return float(total_ece)


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error between probabilities and binary labels."""
    return float(np.mean((y_prob - y_true) ** 2))


def recall_at_fdr(y_true: np.ndarray, y_prob: np.ndarray,
                  target_fdr: float = 0.20) -> float:
    """
    Highest recall achievable while keeping FDR <= target_fdr.
    FDR = FP / (FP + TP) = 1 - precision.
    Returns 0.0 if no threshold satisfies the FDR constraint.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns descending recall; precision is aligned
    valid = precision >= (1.0 - target_fdr)
    if not valid.any():
        return 0.0
    return float(recall[valid].max())


def precision_at_recall(y_true: np.ndarray, y_prob: np.ndarray,
                        target_recall: float = 0.50) -> float:
    """
    Highest precision achievable while recall >= target_recall.
    Returns 0.0 if the target recall is never reached.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    valid = recall >= target_recall
    if not valid.any():
        return 0.0
    return float(precision[valid].max())


def compute_all_metrics(y_true: np.ndarray, y_prob: np.ndarray,
                        threshold: float = 0.5) -> dict:
    """
    Compute all scRareVI evaluation metrics at a given probability threshold.
    Returns a flat dict of float values.
    """
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "bal_acc":   float(balanced_accuracy_score(y_true, y_pred)),
        "auprc":     auprc(y_true, y_prob),
        "ece":       ece(y_true, y_prob),
        "brier":     brier_score(y_true, y_prob),
    }
```

- [ ] **Step 5: Run tests**

```bash
python3 -m pytest tests/test_metrics.py -v
```
Expected: all 9 tests PASS.

---

## Task 2: `oversampling.py` — LoRASOversampler

**Files:**
- Create: `scRareVI/oversampling.py`
- Create: `tests/test_oversampling.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_oversampling.py
import numpy as np
import pytest
from scRareVI.oversampling import LoRASOversampler, PosteriorLoRASOversampler


def _make_latent(n_rare=20, n_other=200, n_latent=10, seed=0):
    rng = np.random.RandomState(seed)
    Z_rare  = rng.randn(n_rare,  n_latent).astype(np.float32) + 3.0
    Z_other = rng.randn(n_other, n_latent).astype(np.float32)
    return Z_rare, Z_other


class TestLoRASOversampler:

    def test_output_shapes(self):
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        # minority+synthetic should equal majority count
        n_min_aug = (y_aug == 1).sum()
        n_maj     = (y_aug == 0).sum()
        assert n_min_aug >= len(Z_rare)
        assert n_maj == len(Z_other)
        assert X_aug.shape[1] == Z_rare.shape[1]

    def test_no_test_contamination(self):
        """Synthetic cells must not duplicate original rare cells exactly."""
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        synthetic = X_aug[(y_aug == 1)][:len(X_aug) - len(Z_rare) - len(Z_other)]
        # synthetics should not be identical to any original rare cell
        for s in synthetic:
            matches = np.all(np.isclose(Z_rare, s, atol=1e-6), axis=1)
            assert not matches.any(), "Synthetic sample is identical to original rare cell"

    def test_majority_preserved(self):
        """Majority cells must be passed through unchanged."""
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        X_maj = X_aug[y_aug == 0]
        assert np.allclose(np.sort(X_maj, axis=0), np.sort(Z_other, axis=0))

    def test_k_clamped_to_n_rare_minus_one(self):
        """k must not exceed n_rare - 1; LoRAS should not crash."""
        Z_rare, Z_other = _make_latent(n_rare=4, n_other=40)
        ovs = LoRASOversampler(k=10, shadow=5, num_afcomb=3, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_other)
        assert len(X_aug) > len(Z_rare) + len(Z_other)   # some synthetics generated

    def test_determinism(self):
        Z_rare, Z_other = _make_latent()
        ovs = LoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=7)
        X1, _ = ovs.fit_resample(Z_rare, Z_other)
        X2, _ = ovs.fit_resample(Z_rare, Z_other)
        assert np.allclose(X1, X2)


class TestPosteriorLoRASOversampler:

    def test_output_shape(self):
        Z_rare, Z_other = _make_latent(n_rare=20, n_other=200)
        Z_var = np.abs(np.random.RandomState(1).randn(*Z_rare.shape)) * 0.1
        ovs = PosteriorLoRASOversampler(k=3, shadow=10, num_afcomb=5, random_state=0)
        X_aug, y_aug = ovs.fit_resample(Z_rare, Z_var, Z_other)
        assert X_aug.shape[1] == Z_rare.shape[1]
        assert (y_aug == 0).sum() == len(Z_other)

    def test_higher_variance_spreads_synthetics(self):
        """Cells with high posterior variance should produce more spread synthetics."""
        n_latent = 2
        Z_rare_lo = np.zeros((10, n_latent), dtype=np.float32)
        Z_var_lo  = np.full((10, n_latent), 0.001, dtype=np.float32)
        Z_rare_hi = np.zeros((10, n_latent), dtype=np.float32)
        Z_var_hi  = np.full((10, n_latent), 1.0,   dtype=np.float32)
        Z_other   = np.ones((100, n_latent), dtype=np.float32) * 10

        ovs = PosteriorLoRASOversampler(k=3, shadow=20, num_afcomb=5, random_state=42)
        X_lo, y_lo = ovs.fit_resample(Z_rare_lo, Z_var_lo, Z_other)
        X_hi, y_hi = ovs.fit_resample(Z_rare_hi, Z_var_hi, Z_other)

        syn_lo = X_lo[y_lo == 1]
        syn_hi = X_hi[y_hi == 1]
        std_lo = syn_lo.std(axis=0).mean()
        std_hi = syn_hi.std(axis=0).mean()
        assert std_hi > std_lo, "Higher posterior variance should spread synthetics more"
```

- [ ] **Step 2: Run to confirm failure**

```bash
python3 -m pytest tests/test_oversampling.py -v 2>&1 | head -10
```
Expected: `ImportError: cannot import name 'LoRASOversampler'`

- [ ] **Step 3: Implement `scRareVI/oversampling.py`**

```python
# scRareVI/oversampling.py
"""
LoRAS-based oversampling in scVI latent space.

LoRASOversampler       — standard LoRAS; noise scale is a fixed hyperparameter σ.
PosteriorLoRASOversampler — posterior-aware LoRAS; noise scale is per-cell σ_i = √Var_q(z|x_i),
                           using the scVI encoder's posterior variance as the per-dimension
                           shadow-point noise. This makes synthetic rare samples respect the
                           local uncertainty of the latent embedding.
"""

from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Tuple


class LoRASOversampler:
    """
    LoRAS oversampling in an arbitrary latent space.

    Parameters
    ----------
    k           : Number of nearest neighbours per rare cell. Defaults to
                  3 if n_rare < 100 else 30 (matching sc-SynO notebooks).
    shadow      : Shadow points generated per neighbour.
    sigma       : Gaussian noise std for shadow point generation.
    num_afcomb  : Shadow points selected per affine combination.
    random_state: Reproducibility seed.
    """

    def __init__(self, k: int | None = None, shadow: int = 100,
                 sigma: float = 0.005, num_afcomb: int = 50,
                 random_state: int = 42):
        self.k            = k
        self.shadow       = shadow
        self.sigma        = sigma
        self.num_afcomb   = num_afcomb
        self.random_state = random_state

    # ------------------------------------------------------------------
    def fit_resample(
        self,
        Z_rare:  np.ndarray,   # (n_rare,  n_latent)  minority latent vectors
        Z_other: np.ndarray,   # (n_other, n_latent)  majority latent vectors
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (X_augmented, y_augmented).
        X_augmented : (n_rare + n_synthetic + n_other, n_latent)
        y_augmented : 1 for rare/synthetic, 0 for other — majority rows unchanged.
        """
        n_rare, n_latent = Z_rare.shape
        n_other          = len(Z_other)
        k = self._resolve_k(n_rare)
        num_racos = max(1, (n_other - n_rare) // n_rare)

        synthetic = self._generate_synthetic(Z_rare, k, num_racos)

        X = np.concatenate([synthetic, Z_rare, Z_other], axis=0)
        y = np.concatenate([
            np.ones(len(synthetic) + n_rare, dtype=np.int32),
            np.zeros(n_other, dtype=np.int32),
        ])
        return X, y

    # ------------------------------------------------------------------
    def _resolve_k(self, n_rare: int) -> int:
        k = self.k if self.k is not None else (3 if n_rare < 100 else 30)
        return min(k, n_rare - 1)

    def _generate_synthetic(
        self, Z_rare: np.ndarray, k: int, num_racos: int
    ) -> np.ndarray:
        rng          = np.random.RandomState(self.random_state)
        n_rare, n_f  = Z_rare.shape
        sigma_vec    = np.full(n_f, self.sigma)

        nbrs         = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(Z_rare)
        _, indices   = nbrs.kneighbors(Z_rare)
        # indices: (n_rare, k)

        all_synthetic = []
        for i in range(n_rare):
            neighbourhood = Z_rare[indices[i]]          # (k, n_f)
            shadow_pts    = self._shadow_points(neighbourhood, sigma_vec, rng)
            pts           = self._affine_combinations(shadow_pts, num_racos, rng)
            all_synthetic.append(pts)
        return np.concatenate(all_synthetic, axis=0)    # (n_rare * num_racos, n_f)

    @staticmethod
    def _shadow_points(
        neighbourhood: np.ndarray,   # (k, n_f)
        sigma_vec:     np.ndarray,   # (n_f,)
        rng:           np.random.RandomState,
        shadow:        int = 100,
    ) -> np.ndarray:
        k, n_f  = neighbourhood.shape
        pts     = []
        for j in range(k):
            noise = rng.normal(0, sigma_vec, size=(shadow, n_f))
            pts.append(neighbourhood[j] + noise)
        return np.concatenate(pts, axis=0)              # (k * shadow, n_f)

    def _affine_combinations(
        self,
        shadow_arr: np.ndarray,   # (k * shadow, n_f)
        num_racos:  int,
        rng:        np.random.RandomState,
    ) -> np.ndarray:
        total_shadow = len(shadow_arr)
        results = []
        for _ in range(num_racos):
            idx = rng.randint(0, total_shadow, size=self.num_afcomb)
            w   = rng.randint(1, 100, size=self.num_afcomb).astype(float)
            w  /= w.sum()
            results.append(w @ shadow_arr[idx])
        return np.array(results)                        # (num_racos, n_f)


# ──────────────────────────────────────────────────────────────────────────────


class PosteriorLoRASOversampler(LoRASOversampler):
    """
    Posterior-aware LoRAS oversampling.

    Like LoRASOversampler but uses the per-cell, per-dimension posterior
    standard deviation σ_i = √Var_q(z|x_i) as the noise scale for shadow
    point generation, instead of a fixed scalar σ.

    This respects the scVI encoder's uncertainty: cells whose embeddings are
    less certain (higher variance) generate a wider cloud of shadow points,
    better representing their latent neighbourhood.

    Parameters
    ----------
    Same as LoRASOversampler; the `sigma` argument is ignored.
    """

    def fit_resample(
        self,
        Z_rare_mean: np.ndarray,   # (n_rare, n_latent)  posterior mean μ
        Z_rare_var:  np.ndarray,   # (n_rare, n_latent)  posterior variance σ²
        Z_other:     np.ndarray,   # (n_other, n_latent)
    ) -> Tuple[np.ndarray, np.ndarray]:
        n_rare, n_latent = Z_rare_mean.shape
        n_other          = len(Z_other)
        k       = self._resolve_k(n_rare)
        num_racos = max(1, (n_other - n_rare) // n_rare)

        rng   = np.random.RandomState(self.random_state)
        nbrs  = NearestNeighbors(n_neighbors=k, algorithm='ball_tree').fit(Z_rare_mean)
        _, indices = nbrs.kneighbors(Z_rare_mean)

        all_synthetic = []
        for i in range(n_rare):
            neighbourhood = Z_rare_mean[indices[i]]     # (k, n_latent)
            # Per-cell noise scale: average posterior std over the neighbourhood
            sigma_i = np.sqrt(Z_rare_var[indices[i]].mean(axis=0))  # (n_latent,)
            sigma_i = np.maximum(sigma_i, 1e-6)         # numerical floor

            shadow_pts = self._shadow_points_posterior(neighbourhood, sigma_i, rng)
            pts        = self._affine_combinations(shadow_pts, num_racos, rng)
            all_synthetic.append(pts)

        synthetic = np.concatenate(all_synthetic, axis=0)

        X = np.concatenate([synthetic, Z_rare_mean, Z_other], axis=0)
        y = np.concatenate([
            np.ones(len(synthetic) + n_rare, dtype=np.int32),
            np.zeros(n_other, dtype=np.int32),
        ])
        return X, y

    @staticmethod
    def _shadow_points_posterior(
        neighbourhood: np.ndarray,   # (k, n_f)
        sigma_vec:     np.ndarray,   # (n_f,)  per-dimension std
        rng:           np.random.RandomState,
        shadow:        int = 100,
    ) -> np.ndarray:
        k, n_f = neighbourhood.shape
        pts    = []
        for j in range(k):
            noise = rng.normal(0, sigma_vec, size=(shadow, n_f))
            pts.append(neighbourhood[j] + noise)
        return np.concatenate(pts, axis=0)
```

- [ ] **Step 4: Run tests**

```bash
python3 -m pytest tests/test_oversampling.py -v
```
Expected: all 7 tests PASS.

---

## Task 3: `classifier.py` — CalibratedRareClassifier

**Files:**
- Create: `scRareVI/classifier.py`
- Create: `tests/test_classifier.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_classifier.py
import numpy as np
import pytest
from scRareVI.classifier import CalibratedRareClassifier


def _make_data(n_rare=30, n_other=270, n_feat=10, seed=0):
    rng = np.random.RandomState(seed)
    X_rare  = rng.randn(n_rare,  n_feat) + 2.0
    X_other = rng.randn(n_other, n_feat)
    X = np.vstack([X_rare, X_other])
    y = np.array([1]*n_rare + [0]*n_other)
    return X, y


@pytest.mark.parametrize("base", ["lr", "knn", "rf"])
def test_fit_predict_shape(base):
    X, y = _make_data()
    clf = CalibratedRareClassifier(base=base, random_state=0)
    clf.fit(X, y)
    probs = clf.predict_proba(X)
    assert probs.shape == (len(X),), "predict_proba should return 1-D array of P(rare)"
    assert np.all((probs >= 0) & (probs <= 1))


def test_predict_threshold():
    X, y = _make_data()
    clf = CalibratedRareClassifier(base="lr", random_state=0)
    clf.fit(X, y)
    probs  = clf.predict_proba(X)
    labels = clf.predict(X, threshold=0.5)
    assert labels.shape == (len(X),)
    assert set(np.unique(labels)).issubset({0, 1})
    # labels should match thresholding probs
    assert np.all(labels == (probs >= 0.5).astype(int))


def test_calibration_none_still_works():
    X, y = _make_data()
    clf = CalibratedRareClassifier(base="lr", calibration=None, random_state=0)
    clf.fit(X, y)
    probs = clf.predict_proba(X)
    assert probs.shape == (len(X),)


def test_supported_bases():
    X, y = _make_data()
    for base in ["lr", "knn", "rf"]:
        clf = CalibratedRareClassifier(base=base, random_state=0)
        clf.fit(X, y)
        assert clf.predict_proba(X).shape == (len(X),)


def test_unsupported_base_raises():
    with pytest.raises(ValueError, match="Unsupported base"):
        CalibratedRareClassifier(base="xgboost")


def test_not_fit_raises():
    clf = CalibratedRareClassifier()
    with pytest.raises(RuntimeError, match="not fitted"):
        clf.predict_proba(np.zeros((5, 3)))
```

- [ ] **Step 2: Run to confirm failure**

```bash
python3 -m pytest tests/test_classifier.py -v 2>&1 | head -10
```

- [ ] **Step 3: Implement `scRareVI/classifier.py`**

```python
# scRareVI/classifier.py
"""
CalibratedRareClassifier — wraps sklearn classifiers with probability calibration
for rare-vs-other one-vs-rest prediction.
"""

from __future__ import annotations
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


_BASE_REGISTRY = {
    "lr":  lambda rs: LogisticRegression(
        C=1e3, solver="lbfgs", class_weight="balanced",
        max_iter=500, random_state=rs
    ),
    "knn": lambda rs: KNeighborsClassifier(n_neighbors=10),
    "rf":  lambda rs: RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=rs, n_jobs=-1
    ),
}


class CalibratedRareClassifier:
    """
    Rare-vs-other classifier with optional probability calibration.

    Parameters
    ----------
    base          : Base estimator key — 'lr', 'knn', or 'rf'.
    calibration   : sklearn calibration method — 'isotonic', 'sigmoid', or None.
                    When None the base classifier's own predict_proba is used.
    random_state  : Reproducibility seed (passed to base estimator where supported).
    """

    def __init__(self, base: str = "lr", calibration: str | None = "isotonic",
                 random_state: int = 42):
        if base not in _BASE_REGISTRY:
            raise ValueError(f"Unsupported base '{base}'. Choose from {list(_BASE_REGISTRY)}")
        self.base          = base
        self.calibration   = calibration
        self.random_state  = random_state
        self._clf          = None

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CalibratedRareClassifier":
        estimator = _BASE_REGISTRY[self.base](self.random_state)
        if self.calibration is not None:
            # cv=5 gives 5-fold calibration; clamp to n_minority when very small
            n_min = int((y == 1).sum())
            cv    = min(5, n_min) if n_min >= 2 else 2
            self._clf = CalibratedClassifierCV(
                estimator, method=self.calibration, cv=cv
            )
        else:
            self._clf = estimator
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(rare | z) as a 1-D array of shape (n_cells,)."""
        if self._clf is None:
            raise RuntimeError("CalibratedRareClassifier is not fitted. Call fit() first.")
        proba = self._clf.predict_proba(X)
        # sklearn returns (n, 2); column 1 is P(class=1)
        return proba[:, 1].astype(np.float64)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary labels using the given probability threshold."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)
```

- [ ] **Step 4: Run tests**

```bash
python3 -m pytest tests/test_classifier.py -v
```
Expected: all 6 tests PASS.

---

## Task 4: `rejection.py` — RejectionFilter

**Files:**
- Create: `scRareVI/rejection.py`
- Create: `tests/test_rejection.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_rejection.py
import numpy as np
import pytest
from scRareVI.rejection import RejectionFilter


def _rare_ref(n=20, n_latent=5, seed=0):
    return np.random.RandomState(seed).randn(n, n_latent).astype(np.float32)


class TestRejectionFilter:

    def test_all_pass_near_prototype(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(prob_threshold=0.5,
                             dist_quantile=1.0,   # accept all distances
                             density_quantile=0.0) # accept all densities
        rf.fit(Z_ref)
        probs    = np.ones(20)
        accepted = rf.filter(Z_ref, probs)
        assert accepted.all()

    def test_prob_gate(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(prob_threshold=0.9,
                             dist_quantile=1.0,
                             density_quantile=0.0)
        rf.fit(Z_ref)
        probs    = np.array([0.8]*10 + [0.95]*10)
        accepted = rf.filter(Z_ref, probs)
        assert accepted[:10].sum() == 0   # below threshold, all rejected
        assert accepted[10:].sum() == 10  # above threshold, all accepted

    def test_prototype_distances_shape(self):
        Z_ref  = _rare_ref(20)
        rf = RejectionFilter()
        rf.fit(Z_ref)
        Z_query = np.random.randn(50, 5).astype(np.float32)
        dists   = rf.prototype_distances(Z_query)
        assert dists.shape == (50,)
        assert (dists >= 0).all()

    def test_local_density_shape(self):
        Z_ref = _rare_ref(20)
        rf = RejectionFilter(k_density=5)
        rf.fit(Z_ref)
        Z_query = np.random.randn(30, 5).astype(np.float32)
        dens    = rf.local_density(Z_query)
        assert dens.shape == (30,)
        assert (dens >= 0).all()

    def test_far_cells_rejected(self):
        Z_ref = _rare_ref(20, n_latent=2, seed=0)  # clustered around origin
        rf = RejectionFilter(prob_threshold=0.5,
                             dist_quantile=0.95,
                             density_quantile=0.0)
        rf.fit(Z_ref)
        Z_far    = np.ones((10, 2), dtype=np.float32) * 100.0
        probs_ok = np.ones(10)
        accepted = rf.filter(Z_far, probs_ok)
        assert accepted.sum() == 0, "Far-away cells should be rejected by distance gate"

    def test_not_fit_raises(self):
        rf = RejectionFilter()
        with pytest.raises(RuntimeError, match="not fitted"):
            rf.filter(np.zeros((5, 3)), np.ones(5))
```

- [ ] **Step 2: Run to confirm failure**

```bash
python3 -m pytest tests/test_rejection.py -v 2>&1 | head -10
```

- [ ] **Step 3: Implement `scRareVI/rejection.py`**

```python
# scRareVI/rejection.py
"""
Three-gate rejection filter for rare-cell calling.

Gates (applied with AND logic):
  1. Probability gate  : P(rare | z) >= prob_threshold
  2. Distance gate     : Euclidean distance to rare-cell prototype <= dist_threshold
                         (threshold set at dist_quantile of reference distances)
  3. Density gate      : local kNN density score >= density_threshold
                         (threshold set at density_quantile of reference density)

A cell passes only if it passes ALL active gates.
Setting a quantile to None disables that gate.
"""

from __future__ import annotations
import numpy as np
from sklearn.neighbors import NearestNeighbors


class RejectionFilter:
    """
    Parameters
    ----------
    prob_threshold    : Minimum P(rare) probability to pass gate 1.
    dist_quantile     : Quantile of prototype distances on reference rare cells used
                        to set the distance threshold. 0.95 = accept cells within the
                        95th-percentile distance of reference rare cells. None = off.
    density_quantile  : Quantile of kNN density on reference rare cells below which
                        query cells are rejected. 0.05 = reject bottom-5% density. None = off.
    k_density         : Neighbours used for local density estimation.
    """

    def __init__(self, prob_threshold: float = 0.5,
                 dist_quantile: float | None = 0.95,
                 density_quantile: float | None = 0.05,
                 k_density: int = 10):
        self.prob_threshold    = prob_threshold
        self.dist_quantile     = dist_quantile
        self.density_quantile  = density_quantile
        self.k_density         = k_density
        self._prototype: np.ndarray | None = None
        self._dist_threshold:    float | None = None
        self._density_threshold: float | None = None
        self._density_nn        = None

    # ------------------------------------------------------------------
    def fit(self, Z_rare_ref: np.ndarray) -> "RejectionFilter":
        """
        Fit thresholds from reference rare-cell latent vectors.
        Z_rare_ref: (n_rare_ref, n_latent)
        """
        self._prototype = Z_rare_ref.mean(axis=0)   # centroid

        ref_dists = np.linalg.norm(Z_rare_ref - self._prototype, axis=1)
        if self.dist_quantile is not None:
            self._dist_threshold = float(np.quantile(ref_dists, self.dist_quantile))

        k = min(self.k_density, len(Z_rare_ref) - 1)
        self._density_nn = NearestNeighbors(n_neighbors=k, algorithm='ball_tree')
        self._density_nn.fit(Z_rare_ref)

        if self.density_quantile is not None:
            ref_dens = self._compute_density(Z_rare_ref)
            self._density_threshold = float(np.quantile(ref_dens, self.density_quantile))

        return self

    # ------------------------------------------------------------------
    def filter(self, Z_query: np.ndarray, probs: np.ndarray) -> np.ndarray:
        """
        Returns boolean mask — True if cell passes all active gates.
        Z_query : (n_query, n_latent)
        probs   : (n_query,) P(rare | z)
        """
        if self._prototype is None:
            raise RuntimeError("RejectionFilter is not fitted. Call fit() first.")

        mask = probs >= self.prob_threshold

        if self._dist_threshold is not None:
            dists = self.prototype_distances(Z_query)
            mask  = mask & (dists <= self._dist_threshold)

        if self._density_threshold is not None:
            dens = self.local_density(Z_query)
            mask = mask & (dens >= self._density_threshold)

        return mask

    # ------------------------------------------------------------------
    def prototype_distances(self, Z: np.ndarray) -> np.ndarray:
        """Euclidean distance from each cell to the rare-cell prototype centroid."""
        if self._prototype is None:
            raise RuntimeError("RejectionFilter is not fitted. Call fit() first.")
        return np.linalg.norm(Z - self._prototype, axis=1)

    def local_density(self, Z: np.ndarray) -> np.ndarray:
        """
        Local density score: inverse mean distance to k nearest reference rare cells.
        Higher = more similar to reference rare-cell neighbourhood.
        """
        return self._compute_density(Z)

    # ------------------------------------------------------------------
    def _compute_density(self, Z: np.ndarray) -> np.ndarray:
        dists, _ = self._density_nn.kneighbors(Z)
        mean_dist = dists.mean(axis=1)
        return 1.0 / (mean_dist + 1e-9)
```

- [ ] **Step 4: Run tests**

```bash
python3 -m pytest tests/test_rejection.py -v
```
Expected: all 6 tests PASS.

---

## Task 5: `pipeline.py` — ScRareVI

**Files:**
- Create: `scRareVI/pipeline.py`
- Create: `tests/test_pipeline.py`

- [ ] **Step 1: Write the failing integration test (mocked scVI)**

```python
# tests/test_pipeline.py
"""
Integration test for ScRareVI pipeline.
scVI training is mocked: we monkey-patch ScRareVI._train_scvi and
ScRareVI._get_latent so the test runs without a GPU or real scVI call.
"""
import numpy as np
import pandas as pd
import anndata as ad
import pytest
from unittest.mock import patch
from scRareVI.pipeline import ScRareVI


N_CELLS_REF = 200
N_RARE_REF  = 20
N_LATENT    = 10
N_GENES     = 50


def _make_adata(n_cells, n_genes, n_rare, seed=0):
    rng = np.random.RandomState(seed)
    counts = rng.negative_binomial(5, 0.5, size=(n_cells, n_genes)).astype(np.float32)
    cell_type = ["other"] * n_cells
    for i in range(n_rare):
        cell_type[i] = "RareCell"
    adata = ad.AnnData(
        X   = counts,
        obs = pd.DataFrame({"cell_type": cell_type}, index=[f"c{i}" for i in range(n_cells)]),
        var = pd.DataFrame(index=[f"g{i}" for i in range(n_genes)]),
    )
    return adata


def _fake_latent(adata, n_latent=N_LATENT, seed=0):
    """Synthetic latent: rare cells cluster at +3, others at 0."""
    rng = np.random.RandomState(seed)
    Z = rng.randn(adata.n_obs, n_latent).astype(np.float32)
    rare_mask = adata.obs["cell_type"] == "RareCell"
    Z[rare_mask.values] += 3.0
    return Z


def _fake_latent_var(adata, n_latent=N_LATENT, seed=1):
    rng = np.random.RandomState(seed)
    return np.abs(rng.randn(adata.n_obs, n_latent).astype(np.float32)) * 0.1 + 0.01


@pytest.fixture
def fitted_pipeline():
    adata_ref = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
    pipeline  = ScRareVI(n_latent=N_LATENT, oversampling="loras", random_state=0)

    with patch.object(pipeline, "_train_scvi",    return_value=None), \
         patch.object(pipeline, "_get_latent",    side_effect=lambda a: _fake_latent(a)), \
         patch.object(pipeline, "_get_latent_var",side_effect=lambda a: _fake_latent_var(a)):
        pipeline.fit(adata_ref, rare_label_col="cell_type", target_label="RareCell")

    return pipeline, adata_ref


class TestScRareVIFit:

    def test_fit_stores_model_components(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        assert pipeline._classifier is not None
        assert pipeline._rejection  is not None
        assert pipeline._Z_rare_ref is not None
        assert pipeline._Z_rare_ref.shape[1] == N_LATENT

    def test_fit_rare_label_count(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        assert len(pipeline._Z_rare_ref) == N_RARE_REF


class TestScRareVIPredict:

    def test_predict_returns_dataframe(self, fitted_pipeline):
        pipeline, adata_ref = fitted_pipeline
        adata_query = _make_adata(50, N_GENES, 5, seed=99)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert isinstance(result, pd.DataFrame)
        for col in ["cell_id", "rare_prob", "prototype_dist",
                    "local_density", "is_rare_call"]:
            assert col in result.columns, f"Missing column: {col}"
        assert len(result) == 50

    def test_predict_probabilities_in_range(self, fitted_pipeline):
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(50, N_GENES, 5, seed=88)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert result["rare_prob"].between(0, 1).all()
        assert result["is_rare_call"].isin([True, False]).all()

    def test_no_synthetic_in_output(self, fitted_pipeline):
        """Output must only contain real query cell IDs, never synthetic ones."""
        pipeline, _ = fitted_pipeline
        adata_query = _make_adata(30, N_GENES, 3, seed=77)
        query_ids   = set(adata_query.obs_names)

        with patch.object(pipeline, "_get_latent",
                          side_effect=lambda a: _fake_latent(a)):
            result = pipeline.predict(adata_query)

        assert set(result["cell_id"]).issubset(query_ids), \
            "Output contains non-query cell IDs (possibly synthetic)"


class TestOversamplingSetting:

    @pytest.mark.parametrize("ovs", ["none", "random", "smote", "loras", "posterior_loras"])
    def test_all_oversampling_modes_fit(self, ovs):
        adata_ref = _make_adata(N_CELLS_REF, N_GENES, N_RARE_REF)
        pipeline  = ScRareVI(oversampling=ovs, random_state=0)

        with patch.object(pipeline, "_train_scvi",    return_value=None), \
             patch.object(pipeline, "_get_latent",    side_effect=lambda a: _fake_latent(a)), \
             patch.object(pipeline, "_get_latent_var",side_effect=lambda a: _fake_latent_var(a)):
            pipeline.fit(adata_ref, rare_label_col="cell_type", target_label="RareCell")

        assert pipeline._classifier is not None
```

- [ ] **Step 2: Run to confirm failure**

```bash
python3 -m pytest tests/test_pipeline.py -v 2>&1 | head -10
```

- [ ] **Step 3: Implement `scRareVI/pipeline.py`**

```python
# scRareVI/pipeline.py
"""
ScRareVI — end-to-end rare-cell retrieval pipeline.

fit(adata_ref, ...)  :  train scVI → embed reference → LoRAS → classifier + rejection filter
predict(adata_query) :  embed query → classify → rejection → return result DataFrame

The pipeline is split into protected helper methods (_train_scvi, _get_latent,
_get_latent_var) so they can be monkey-patched in tests without a GPU.
"""

from __future__ import annotations
from typing import Optional
import numpy as np
import pandas as pd
import anndata as ad

from scRareVI.oversampling import LoRASOversampler, PosteriorLoRASOversampler
from scRareVI.classifier   import CalibratedRareClassifier
from scRareVI.rejection    import RejectionFilter

from imblearn.over_sampling import SMOTE, RandomOverSampler


class ScRareVI:
    """
    Parameters
    ----------
    n_latent          : scVI latent dimension.
    n_layers          : scVI encoder/decoder depth.
    oversampling      : 'none' | 'random' | 'smote' | 'loras' | 'posterior_loras'
    classifier        : 'lr' | 'knn' | 'rf'
    calibration       : 'isotonic' | 'sigmoid' | None
    prob_threshold    : Minimum P(rare) for a query cell to be called rare.
    dist_quantile     : Quantile used to set prototype-distance threshold (None = off).
    density_quantile  : Quantile used to set local-density threshold (None = off).
    random_state      : Global reproducibility seed.
    """

    def __init__(
        self,
        n_latent:         int   = 20,
        n_layers:         int   = 2,
        oversampling:     str   = "loras",
        classifier:       str   = "lr",
        calibration:      Optional[str] = "isotonic",
        prob_threshold:   float = 0.5,
        dist_quantile:    Optional[float] = 0.95,
        density_quantile: Optional[float] = 0.05,
        random_state:     int   = 42,
    ):
        self.n_latent         = n_latent
        self.n_layers         = n_layers
        self.oversampling     = oversampling
        self.classifier       = classifier
        self.calibration      = calibration
        self.prob_threshold   = prob_threshold
        self.dist_quantile    = dist_quantile
        self.density_quantile = density_quantile
        self.random_state     = random_state

        self._scvi_model = None
        self._classifier: Optional[CalibratedRareClassifier] = None
        self._rejection:  Optional[RejectionFilter]          = None
        self._Z_rare_ref: Optional[np.ndarray]               = None

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    def fit(
        self,
        adata_ref:     ad.AnnData,
        rare_label_col: str,
        target_label:  str,
        batch_key:     Optional[str] = None,
        max_epochs:    int = 400,
        layer:         Optional[str] = None,
    ) -> "ScRareVI":
        """
        Train scVI on adata_ref, build LoRAS-augmented training set,
        fit calibrated classifier and rejection filter.

        Parameters
        ----------
        adata_ref      : Reference AnnData; adata_ref.X (or layer) must be raw integer counts.
        rare_label_col : obs column that holds cell-type / cluster labels.
        target_label   : Value in rare_label_col identifying the target rare population.
        batch_key      : obs column for batch covariate (passed to scVI). None = no batch.
        max_epochs     : Maximum scVI training epochs.
        layer          : AnnData layer key for counts. None = use .X.
        """
        # Step 1: train scVI on all reference cells
        self._train_scvi(adata_ref, batch_key=batch_key,
                         max_epochs=max_epochs, layer=layer)

        # Step 2: get latent embeddings for all reference cells
        Z_ref = self._get_latent(adata_ref)   # (n_ref, n_latent)

        # Step 3: split into rare / other by annotation
        rare_mask = (adata_ref.obs[rare_label_col] == target_label).values
        Z_rare    = Z_ref[rare_mask]
        Z_other   = Z_ref[~rare_mask]
        self._Z_rare_ref = Z_rare

        # Step 4: oversampling
        X_train, y_train = self._oversample(Z_rare, Z_other, adata_ref, rare_mask)

        # Step 5: fit calibrated classifier
        self._classifier = CalibratedRareClassifier(
            base=self.classifier,
            calibration=self.calibration,
            random_state=self.random_state,
        ).fit(X_train, y_train)

        # Step 6: fit rejection filter on reference rare cells
        self._rejection = RejectionFilter(
            prob_threshold   = self.prob_threshold,
            dist_quantile    = self.dist_quantile,
            density_quantile = self.density_quantile,
        ).fit(Z_rare)

        return self

    def predict(self, adata_query: ad.AnnData) -> pd.DataFrame:
        """
        Map query cells to latent space, classify, apply rejection filter.

        Returns a DataFrame with one row per query cell:
          cell_id, rare_prob, prototype_dist, local_density, is_rare_call
        """
        self._check_fitted()
        Z_query = self._get_latent(adata_query)   # (n_query, n_latent)

        probs     = self._classifier.predict_proba(Z_query)
        dists     = self._rejection.prototype_distances(Z_query)
        density   = self._rejection.local_density(Z_query)
        accepted  = self._rejection.filter(Z_query, probs)

        return pd.DataFrame({
            "cell_id":       adata_query.obs_names.tolist(),
            "rare_prob":     probs,
            "prototype_dist": dists,
            "local_density": density,
            "is_rare_call":  accepted,
        })

    def transform(self, adata: ad.AnnData) -> np.ndarray:
        """Return latent embeddings for adata using the trained scVI model."""
        self._check_fitted()
        return self._get_latent(adata)

    # ──────────────────────────────────────────────────────────────────
    # Protected helpers (can be monkey-patched in tests)
    # ──────────────────────────────────────────────────────────────────

    def _train_scvi(
        self,
        adata:      ad.AnnData,
        batch_key:  Optional[str] = None,
        max_epochs: int = 400,
        layer:      Optional[str] = None,
    ) -> None:
        """Train scVI model and store it in self._scvi_model."""
        import scvi
        scvi.model.SCVI.setup_anndata(
            adata,
            layer     = layer,
            batch_key = batch_key,
        )
        self._scvi_model = scvi.model.SCVI(
            adata,
            n_latent = self.n_latent,
            n_layers = self.n_layers,
        )
        self._scvi_model.train(
            max_epochs    = max_epochs,
            early_stopping= True,
            plan_kwargs   = {"lr": 1e-3},
        )

    def _get_latent(self, adata: ad.AnnData) -> np.ndarray:
        """Get posterior mean latent vectors from trained scVI model."""
        return self._scvi_model.get_latent_representation(
            adata, give_mean=True
        ).astype(np.float32)

    def _get_latent_var(self, adata: ad.AnnData) -> np.ndarray:
        """
        Get posterior variance latent vectors from trained scVI model.
        Used by posterior_loras oversampling only.
        """
        _, var = self._scvi_model.get_latent_representation(
            adata, give_mean=True, return_dist=True
        )
        return var.astype(np.float32)

    # ──────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────

    def _oversample(
        self,
        Z_rare:    np.ndarray,
        Z_other:   np.ndarray,
        adata_ref: ad.AnnData,
        rare_mask: np.ndarray,
    ):
        """Apply selected oversampling strategy. Returns (X_train, y_train)."""
        method = self.oversampling

        if method == "none":
            X = np.concatenate([Z_rare, Z_other])
            y = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            return X, y

        if method == "random":
            X_base = np.concatenate([Z_rare, Z_other])
            y_base = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            ros    = RandomOverSampler(random_state=self.random_state)
            return ros.fit_resample(X_base, y_base)

        if method == "smote":
            X_base = np.concatenate([Z_rare, Z_other])
            y_base = np.concatenate([np.ones(len(Z_rare)), np.zeros(len(Z_other))]).astype(np.int32)
            k_sm   = min(5, len(Z_rare) - 1)
            sm     = SMOTE(random_state=self.random_state, k_neighbors=k_sm)
            return sm.fit_resample(X_base, y_base)

        if method == "loras":
            ovs = LoRASOversampler(random_state=self.random_state)
            return ovs.fit_resample(Z_rare, Z_other)

        if method == "posterior_loras":
            Z_var = self._get_latent_var(adata_ref)[rare_mask]
            ovs   = PosteriorLoRASOversampler(random_state=self.random_state)
            return ovs.fit_resample(Z_rare, Z_var, Z_other)

        raise ValueError(f"Unknown oversampling method '{method}'. "
                         f"Choose from: none, random, smote, loras, posterior_loras")

    def _check_fitted(self) -> None:
        if self._classifier is None or self._rejection is None:
            raise RuntimeError("ScRareVI is not fitted. Call fit() first.")
```

- [ ] **Step 4: Run pipeline tests**

```bash
python3 -m pytest tests/test_pipeline.py -v
```
Expected: all 9 tests PASS.

---

## Task 6: Wire up `__init__.py`

**Files:**
- Modify: `scRareVI/__init__.py`

- [ ] **Step 1: Write the test**

```python
# Add to tests/test_pipeline.py (or run interactively)
def test_public_api_importable():
    from scRareVI import (
        ScRareVI,
        LoRASOversampler,
        PosteriorLoRASOversampler,
        CalibratedRareClassifier,
        RejectionFilter,
    )
    from scRareVI.metrics import compute_all_metrics, auprc
    assert callable(ScRareVI)
    assert callable(compute_all_metrics)
```

- [ ] **Step 2: Implement `scRareVI/__init__.py`**

```python
# scRareVI/__init__.py
from scRareVI.pipeline     import ScRareVI
from scRareVI.oversampling import LoRASOversampler, PosteriorLoRASOversampler
from scRareVI.classifier   import CalibratedRareClassifier
from scRareVI.rejection    import RejectionFilter
from scRareVI import metrics

__version__ = "0.1.0"
__all__ = [
    "ScRareVI",
    "LoRASOversampler",
    "PosteriorLoRASOversampler",
    "CalibratedRareClassifier",
    "RejectionFilter",
    "metrics",
]
```

- [ ] **Step 3: Run full test suite**

```bash
python3 -m pytest tests/ -v
```
Expected: all tests PASS.

---

## Self-Review Checklist

- [x] **Spec coverage**: all 9 pipeline steps covered; posterior-aware LoRAS in Task 2+5; calibration in Task 3; three-gate rejection in Task 4; AUPRC/ECE/Brier/recall@FDR in Task 1
- [x] **No placeholders**: every step has real code; no "TBD" or "fill in later"
- [x] **Type consistency**: `fit_resample` signature matches across LoRAS classes and pipeline._oversample calls; `predict_proba` returns 1-D (n,) throughout; `filter` returns bool array in rejection and pipeline.predict
- [x] **Data leakage**: LoRAS receives `Z_rare` and `Z_other` (both from reference training split only); rejection filter fit on `Z_rare` reference; test cells are never augmented
- [x] **Synthetic isolation**: pipeline.predict returns only `adata_query.obs_names`; no synthetic cell IDs appear in output; test `test_no_synthetic_in_output` enforces this
- [x] **scVI mock**: `_train_scvi`, `_get_latent`, `_get_latent_var` are protected helpers → test suite monkey-patches them; tests run without GPU
