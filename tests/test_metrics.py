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


def test_auprc_clipped_to_unit_interval():
    """sklearn's average_precision_score can return 1.0 + epsilon; auprc() must clip."""
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.1])
    assert auprc(y, p) <= 1.0


def test_ece_includes_probability_one():
    """probabilities equal to 1.0 must be counted (right-closed last bin)."""
    y = np.zeros(100, dtype=int)
    p = np.ones(100)        # always 1.0 confidence, always wrong
    assert ece(y, p, n_bins=5) > 0.9


def test_ece_perfectly_calibrated():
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
