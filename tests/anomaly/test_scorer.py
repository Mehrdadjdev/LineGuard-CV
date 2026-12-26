import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.scorer import Scorer, score  # noqa: E402


@pytest.fixture
def bank() -> np.ndarray:
    return np.random.default_rng(0).normal(size=(300, 48)).astype(np.float32)


def test_matches_float64_brute_force(bank: np.ndarray) -> None:
    features = np.random.default_rng(1).normal(size=(2, 784, 48)).astype(np.float32)
    scorer = Scorer(bank, out_size=224)
    patch = scorer.patch_scores(torch.from_numpy(features)).numpy()
    difference = features.astype(np.float64)[:, :, None] - bank.astype(np.float64)[None, None]
    reference = np.sqrt((difference**2).sum(-1)).min(-1)
    assert np.allclose(patch, reference, rtol=1e-3, atol=1e-2)


def test_image_score_is_the_largest_patch_score(bank: np.ndarray) -> None:
    features = np.random.default_rng(1).normal(size=(2, 784, 48)).astype(np.float32)
    scorer = Scorer(bank, out_size=224)
    scores, maps = scorer(torch.from_numpy(features))
    assert torch.allclose(scores, scorer.patch_scores(torch.from_numpy(features)).amax(1))
    assert maps.shape == (2, 224, 224)


def test_bank_members_score_zero(bank: np.ndarray) -> None:
    features = np.tile(bank[:1], (784, 1))[None]
    scores, maps = score(Scorer(bank, out_size=224), features)
    assert scores[0] == pytest.approx(0.0, abs=1e-2)
    assert maps.max() == pytest.approx(0.0, abs=1e-2)


def test_map_peak_is_at_the_anomalous_patch(bank: np.ndarray) -> None:
    features = np.tile(bank[:1], (784, 1))[None].copy()
    row, col = 20, 7
    features[0, row * 28 + col] += 10.0
    _, maps = score(Scorer(bank, out_size=224), features)
    y, x = np.unravel_index(maps[0].argmax(), maps[0].shape)
    assert abs(y - (row * 8 + 4)) <= 4
    assert abs(x - (col * 8 + 4)) <= 4


def test_smoothing_keeps_a_constant_map_constant() -> None:
    bank = np.zeros((4, 8), np.float32)
    features = np.full((1, 784, 8), 2.0, np.float32)
    scores, maps = score(Scorer(bank, out_size=224), features)
    assert scores[0] == pytest.approx(np.sqrt(32.0), rel=1e-5)
    assert np.allclose(maps, np.sqrt(32.0), rtol=1e-4)


def test_smoothing_covers_the_same_share_of_the_part_at_every_size() -> None:
    bank = np.zeros((1, 4), np.float32)
    assert len(Scorer(bank, 448).kernel) == 2 * len(Scorer(bank, 224).kernel) - 1
