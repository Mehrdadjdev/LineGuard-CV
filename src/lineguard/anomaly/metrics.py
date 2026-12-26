"""Metrics for rare-defect problems, with intervals for small test sets."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta
from sklearn.metrics import roc_auc_score, roc_curve


def auroc(labels: ArrayLike, scores: ArrayLike) -> float:
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def fpr_at_recall(labels: ArrayLike, scores: ArrayLike, recall: float) -> float:
    """Lowest false-positive rate on the ROC curve with at least this recall."""
    fpr, tpr, _ = roc_curve(np.asarray(labels), np.asarray(scores), drop_intermediate=False)
    return float(fpr[tpr >= recall - 1e-12].min())


def threshold_metrics(labels: ArrayLike, scores: ArrayLike, threshold: float) -> dict[str, float]:
    """Recall, false-reject rate and F1 when parts with ``score >= threshold`` are NOK."""
    truth = np.asarray(labels) == 1
    rejected = np.asarray(scores) >= threshold
    tp = int((rejected & truth).sum())
    fp = int((rejected & ~truth).sum())
    fn = int((~rejected & truth).sum())
    return {
        "recall": tp / max(1, tp + fn),
        "false_reject_rate": fp / max(1, int((~truth).sum())),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def exact_interval(count: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval of a rate.

    A bootstrap gives an interval of zero width when all parts or none are rejected, which
    is the usual case here.
    """
    if total == 0:
        return 0.0, 1.0
    tail = (1.0 - level) / 2
    low = 0.0 if count == 0 else float(beta.ppf(tail, count, total - count + 1))
    high = 1.0 if count == total else float(beta.ppf(1 - tail, count + 1, total - count))
    return low, high


def _stratified_bootstrap(
    metric: Callable[[NDArray[np.intp]], float],
    labels: np.ndarray,
    n_resamples: int,
    seed: int,
    level: float,
) -> tuple[float, float]:
    """Percentile interval of ``metric(index)``, good and defective parts drawn separately."""
    groups = [np.flatnonzero(labels == c) for c in (0, 1)]
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(n_resamples):
        index = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        results.append(metric(index))
    tail = (1.0 - level) / 2
    low, high = np.quantile(results, [tail, 1.0 - tail])
    return float(low), float(high)


def bootstrap_interval(
    metric: Callable[[np.ndarray, np.ndarray], float],
    labels: ArrayLike,
    scores: ArrayLike,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval from resampling good and defective parts separately."""
    truth, values = np.asarray(labels), np.asarray(scores)
    return _stratified_bootstrap(
        lambda i: metric(truth[i], values[i]), truth, n_resamples, seed, level
    )


def paired_difference_interval(
    metric: Callable[[np.ndarray, np.ndarray], float],
    labels: ArrayLike,
    scores: ArrayLike,
    reference: ArrayLike,
    n_resamples: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Interval of ``metric(scores) - metric(reference)`` for two models on the same parts.

    Both see the same resampled parts. Parts that are hard for both then cancel out, which
    two separate intervals cannot show.
    """
    truth, a, b = np.asarray(labels), np.asarray(scores), np.asarray(reference)
    return _stratified_bootstrap(
        lambda i: metric(truth[i], a[i]) - metric(truth[i], b[i]), truth, n_resamples, seed, level
    )
