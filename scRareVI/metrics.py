import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score, balanced_accuracy_score,
    average_precision_score, precision_recall_curve,
)


def auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Area under precision-recall curve. Clipped to [0, 1] for numerical safety."""
    return float(np.clip(average_precision_score(y_true, y_prob), 0.0, 1.0))


def ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error (uniform binning). Right-most bin is closed on the right
    so probabilities equal to 1.0 are counted."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total_ece = 0.0
    n = len(y_true)
    last = len(bins) - 2
    for i, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
        if i == last:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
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
