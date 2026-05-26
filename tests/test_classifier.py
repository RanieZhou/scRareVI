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
