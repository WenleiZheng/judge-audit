"""Agreement with human labels, clustered intervals and judge-assisted prevalence estimates."""

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_curve


def best_threshold(y, score) -> float:
    """Threshold with the highest F1. Call it on calibration data only."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.argmax(f1))])


def classification(y, pred) -> dict:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp = int((y & pred).sum())
    return {
        "precision": tp / max(int(pred.sum()), 1),
        "recall": tp / max(int(y.sum()), 1),
        "f1": f1_score(y, pred, zero_division=0),
        "kappa": cohen_kappa_score(y, pred),
    }


def cluster_bootstrap(clusters, statistic, n: int = 2000, seed: int = 0):
    """95% interval of statistic(row_indices), resampling whole clusters."""
    rng = np.random.default_rng(seed)
    _, inverse = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(inverse == i) for i in range(inverse.max() + 1)]
    draws = []
    for _ in range(n):
        picked = rng.integers(0, len(members), len(members))
        draws.append(statistic(np.concatenate([members[i] for i in picked])))
    low, high = np.nanpercentile(np.asarray(draws, float), [2.5, 97.5], axis=0)
    return low, high


def ppi_mean(y_labelled, score_labelled, score_unlabelled) -> float:
    """Power-tuned prediction-powered estimate of a mean (Angelopoulos et al., 2023).

    lambda = 0 gives the labelled-only mean; lambda = 1 corrects the judge's mean by its bias
    on the labelled rows. lambda is fitted on the labelled rows.
    """
    y = np.asarray(y_labelled, float)
    s = np.asarray(score_labelled, float)
    u = np.asarray(score_unlabelled, float)
    pooled = np.var(np.concatenate([s, u]), ddof=1)
    if pooled == 0 or len(y) < 2:
        return float(y.mean())
    lam = np.cov(y, s, ddof=1)[0, 1] / ((1 + len(y) / len(u)) * pooled)
    lam = float(np.clip(lam, 0, 1))
    return float(lam * u.mean() + np.mean(y - lam * s))
