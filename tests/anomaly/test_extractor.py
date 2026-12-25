import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.extractor import create_extractor, extract  # noqa: E402


@pytest.fixture(scope="module")
def images() -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 255, (256, 256, 3)).astype(np.uint8) for _ in range(3)]


def test_feature_shape_and_dtype(images: list[np.ndarray]) -> None:
    features = extract(create_extractor("resnet18", pretrained=False), images, batch_size=2)
    assert features.shape == (3, 28 * 28, 128 + 256)
    assert features.dtype == np.float32


def test_features_do_not_depend_on_batch_size(images: list[np.ndarray]) -> None:
    extractor = create_extractor("resnet18", pretrained=False)
    one, all_ = extract(extractor, images, batch_size=1), extract(extractor, images, batch_size=3)
    assert np.allclose(one, all_, atol=1e-4)


def test_same_seed_gives_the_same_random_network(images: list[np.ndarray]) -> None:
    a = extract(create_extractor("resnet18", pretrained=False, seed=1), images)
    b = extract(create_extractor("resnet18", pretrained=False, seed=1), images)
    c = extract(create_extractor("resnet18", pretrained=False, seed=2), images)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)


def test_extractor_is_frozen() -> None:
    extractor = create_extractor("resnet18", pretrained=False)
    assert not extractor.training
    assert not any(p.requires_grad for p in extractor.parameters())
