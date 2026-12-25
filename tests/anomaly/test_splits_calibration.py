import numpy as np
import pytest

from lineguard.anomaly.calibration import normal_quantile_threshold, recall_target_threshold
from lineguard.anomaly.splits import bank_validation_split, calibration_evaluation_splits


def test_bank_and_validation_are_a_partition() -> None:
    bank, validation = bank_validation_split(200, seed=0)
    assert len(bank) == 160
    assert sorted([*bank, *validation]) == list(range(200))
    assert np.array_equal(bank, bank_validation_split(200, seed=0)[0])
    assert not np.array_equal(bank, bank_validation_split(200, seed=1)[0])


def test_calibration_and_evaluation_never_overlap() -> None:
    types = ["good"] * 22 + ["bent"] * 25 + ["scratch"] * 23
    splits = calibration_evaluation_splits(types, repeats=5, seed=0)
    assert len(splits) == 5
    for calibration, evaluation in splits:
        assert not set(calibration) & set(evaluation)
        assert sorted([*calibration, *evaluation]) == list(range(70))
        for name in set(types):
            count = sum(types[i] == name for i in calibration)
            assert abs(count - types.count(name) / 2) <= 0.5
    assert len({tuple(c) for c, _ in splits}) == 5


@pytest.mark.parametrize(("target", "expected"), [(1.0, 0.75), (0.75, 1.5), (0.5, 2.5), (0.6, 1.5)])
def test_recall_threshold_sits_midway_below_the_last_required_defect(
    target: float, expected: float
) -> None:
    scores = np.array([4.0, 3.0, 2.0, 1.0, 0.5, 9.0])
    labels = np.array([1, 1, 1, 1, 0, 0])
    threshold = recall_target_threshold(scores, labels, target)
    assert threshold == expected
    assert (scores[labels == 1] >= threshold).mean() >= target


def test_recall_threshold_midpoint_changes_no_calibration_decision() -> None:
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 50)
    scores = rng.normal(size=100) + 1.5 * labels
    threshold = recall_target_threshold(scores, labels, 0.9)
    last_required = np.sort(scores[labels == 1])[::-1][44]
    assert np.array_equal(scores >= threshold, scores >= last_required)


def test_recall_threshold_when_the_last_required_defect_has_the_lowest_score() -> None:
    assert recall_target_threshold(np.array([1.0, 2.0]), np.array([1, 1]), 1.0) == 1.0


def test_recall_threshold_needs_defects() -> None:
    with pytest.raises(ValueError, match="defective"):
        recall_target_threshold(np.array([1.0]), np.array([0]), 0.99)


def test_normal_quantile_with_enough_data() -> None:
    scores = np.arange(1000, dtype=float)
    threshold = normal_quantile_threshold(scores, 0.01)
    assert (scores >= threshold).sum() == 10


def test_normal_quantile_with_few_images_rejects_none_of_them() -> None:
    scores = np.array([1.0, 5.0, 3.0])
    threshold = normal_quantile_threshold(scores, 0.01)
    assert (scores >= threshold).sum() == 0
    assert threshold == pytest.approx(5.0)
