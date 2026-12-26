import numpy as np
import pytest

from lineguard.anomaly.metrics import (
    auroc,
    bootstrap_interval,
    exact_interval,
    fpr_at_recall,
    paired_difference_interval,
    threshold_metrics,
)

SCORES = np.array([0.1, 0.4, 0.35, 0.8])
LABELS = np.array([0, 0, 1, 1])


def test_auroc_known_value() -> None:
    assert auroc(LABELS, SCORES) == pytest.approx(0.75)


def test_fpr_at_recall() -> None:
    assert fpr_at_recall(LABELS, SCORES, 0.5) == 0.0
    assert fpr_at_recall(LABELS, SCORES, 1.0) == 0.5


def test_threshold_metrics() -> None:
    result = threshold_metrics(LABELS, SCORES, 0.35)
    assert result == {"recall": 1.0, "false_reject_rate": 0.5, "f1": pytest.approx(0.8)}
    nothing = threshold_metrics(LABELS, SCORES, 2.0)
    assert nothing == {"recall": 0.0, "false_reject_rate": 0.0, "f1": 0.0}


def test_bootstrap_is_seeded_and_brackets_the_estimate() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 60)
    scores = rng.normal(size=120) + labels
    low, high = bootstrap_interval(auroc, labels, scores, n_resamples=300, seed=0)
    assert low < auroc(labels, scores) < high
    assert (low, high) == bootstrap_interval(auroc, labels, scores, n_resamples=300, seed=0)


def test_bootstrap_of_a_perfect_result_has_no_width() -> None:
    labels = np.repeat([0, 1], 10)
    assert bootstrap_interval(auroc, labels, labels * 1.0, n_resamples=50, seed=0) == (1.0, 1.0)


def test_paired_difference_ignores_what_both_models_find_hard() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 60)
    reference = rng.normal(size=120) + labels
    better = reference + 0.3 * labels
    low, high = paired_difference_interval(auroc, labels, better, reference, 300, seed=0)
    assert 0 < low < auroc(labels, better) - auroc(labels, reference) < high
    own = [bootstrap_interval(auroc, labels, s, 300, seed=0) for s in (better, reference)]
    assert own[0][0] < own[1][1]  # the separate intervals overlap
    assert paired_difference_interval(auroc, labels, better, better, 50, seed=0) == (0.0, 0.0)


def test_exact_interval_known_values() -> None:
    assert exact_interval(48, 48) == pytest.approx((0.9260, 1.0), abs=1e-4)
    assert exact_interval(0, 20) == pytest.approx((0.0, 0.1684), abs=1e-4)
    assert exact_interval(5, 10) == pytest.approx((0.1871, 0.8129), abs=1e-4)
    assert exact_interval(0, 0) == (0.0, 1.0)
