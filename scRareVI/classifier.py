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

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover - compatibility with older sklearn
    FrozenEstimator = None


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
        self.base         = base
        self.calibration  = calibration
        self.random_state = random_state
        self._clf         = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_cal: np.ndarray | None = None,
            y_cal: np.ndarray | None = None) -> "CalibratedRareClassifier":
        """
        Fit the classifier and (optionally) the probability calibrator.

        Parameters
        ----------
        X, y       : Training data. May include synthetic samples.
        X_cal, y_cal : Held-out **real** cells for probability calibration.
                       When provided AND `self.calibration` is not None, the base
                       estimator is fit on (X, y), then a prefit calibrator is
                       fit on (X_cal, y_cal). This is the design-correct path:
                       calibration must never see synthetic samples.
                       When not provided, falls back to internal k-fold CV
                       calibration on (X, y) — only safe when (X, y) contains
                       no synthetic samples.
        """
        estimator = _BASE_REGISTRY[self.base](self.random_state)

        if self.calibration is None:
            self._clf = estimator
            self._clf.fit(X, y)
            return self

        if X_cal is not None and y_cal is not None:
            # Prefit pattern: train base on (possibly augmented) training set,
            # calibrate on real held-out cells.
            estimator.fit(X, y)
            if FrozenEstimator is not None:
                cal_idx = np.arange(len(y_cal))
                self._clf = CalibratedClassifierCV(
                    FrozenEstimator(estimator),
                    method=self.calibration,
                    cv=[(cal_idx, cal_idx)],
                    ensemble=True,
                )
            else:
                self._clf = CalibratedClassifierCV(
                    estimator, method=self.calibration, cv="prefit"
                )
            self._clf.fit(X_cal, y_cal)
            return self

        # Fallback: internal k-fold CV calibration. Caller is responsible for
        # ensuring (X, y) contains only real cells.
        n_min = int((y == 1).sum())
        cv    = min(5, n_min) if n_min >= 2 else 2
        self._clf = CalibratedClassifierCV(
            estimator, method=self.calibration, cv=cv
        )
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(rare | z) as a 1-D array of shape (n_cells,)."""
        if self._clf is None:
            raise RuntimeError("CalibratedRareClassifier is not fitted. Call fit() first.")
        proba = self._clf.predict_proba(X)
        return proba[:, 1].astype(np.float64)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return binary labels using the given probability threshold."""
        return (self.predict_proba(X) >= threshold).astype(np.int32)
