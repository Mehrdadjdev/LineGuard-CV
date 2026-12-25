import numpy as np
import pytest

from lineguard.anomaly.coreset import greedy_coreset


def test_toy_set_matches_hand_computation() -> None:
    # Start is the point nearest the mean (5, 1): index 4. The farthest from it is index 0
    # (distance^2 26), then index 1 (26), then index 2 at distance^2 16 from its nearest pick.
    points = np.array([[0, 0], [10, 0], [5, 5], [0.5, 0], [5, 1], [9.5, 0]], np.float32)
    picked = greedy_coreset(points, 4, projection_dim=None)
    assert picked.tolist() == [4, 0, 1, 2]


def test_selection_is_nested() -> None:
    points = np.random.default_rng(0).normal(size=(500, 32)).astype(np.float32)
    assert greedy_coreset(points, 100)[:10].tolist() == greedy_coreset(points, 10).tolist()


def test_same_seed_same_indices_and_no_duplicates() -> None:
    points = np.random.default_rng(1).normal(size=(400, 200)).astype(np.float32)
    a, b = greedy_coreset(points, 80, seed=3), greedy_coreset(points, 80, seed=3)
    assert np.array_equal(a, b)
    assert len(set(a.tolist())) == 80


def test_covers_space_better_than_random_choice() -> None:
    rng = np.random.default_rng(2)
    points = np.concatenate([rng.normal(0, 0.1, (990, 8)), rng.normal(5, 0.1, (10, 8))])
    points = points.astype(np.float32)

    def radius(index: np.ndarray) -> float:
        distances = np.linalg.norm(points[:, None] - points[index][None], axis=2)
        return float(distances.min(axis=1).max())

    assert radius(greedy_coreset(points, 20)) < 0.5 * radius(rng.choice(1000, 20, replace=False))


def test_invalid_sizes() -> None:
    points = np.zeros((5, 2), np.float32)
    for bad in (0, 6):
        with pytest.raises(ValueError, match="n_select"):
            greedy_coreset(points, bad)


def test_equals_the_textbook_algorithm() -> None:
    rng = np.random.default_rng(5)
    points = np.concatenate([rng.normal(c, 1.0, (700, 16)) for c in (0, 4, 9)]).astype(np.float32)
    centred = points.astype(np.float64) - points.astype(np.float64).mean(0)
    expected = [int((centred**2).sum(1).argmin())]
    nearest = ((centred - centred[expected[0]]) ** 2).sum(1)
    for _ in range(299):
        expected.append(int(nearest.argmax()))
        nearest = np.minimum(nearest, ((centred - centred[expected[-1]]) ** 2).sum(1))
    picked = greedy_coreset(points, 300, projection_dim=None, pool_size=64)
    assert picked.tolist() == expected
