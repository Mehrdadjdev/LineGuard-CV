from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.data import load_image, scan_category
from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.parts import DEFECT_TYPES, render_part
from lineguard.simulator.providers import DatasetPartProvider, SyntheticPartProvider


def test_defect_rate_is_realised() -> None:
    provider = SyntheticPartProvider(seed=0, defect_rate=0.1, size=64)
    n = 1000
    defective = sum(provider.defect_type_of(i) != "good" for i in range(n))
    sigma = (n * 0.1 * 0.9) ** 0.5
    assert abs(defective - n * 0.1) <= 3 * sigma


def test_rate_zero_and_one() -> None:
    assert all(SyntheticPartProvider(0, 0.0, 64).defect_type_of(i) == "good" for i in range(50))
    assert all(
        SyntheticPartProvider(0, 1.0, 64).defect_type_of(i) in DEFECT_TYPES for i in range(50)
    )


def test_get_matches_defect_type_of_and_is_order_independent() -> None:
    provider = SyntheticPartProvider(seed=4, defect_rate=0.5, size=64)
    later_first = provider.get(9)
    for part_id in range(10):
        sample = provider.get(part_id)
        assert sample.defect_type == provider.defect_type_of(part_id)
        assert sample.image.shape == (64, 64, 3)
    assert np.array_equal(later_first.image, provider.get(9).image)


def test_dataset_provider_serves_dataset_images(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=2, n_test_good=3, n_test_per_defect=2, size=64)
    samples = [s for s in scan_category(tmp_path, "synthetic_disc") if s.split == "test"]
    good = [s for s in samples if s.label == 0]
    defective = [s for s in samples if s.label == 1]
    provider = DatasetPartProvider(good, defective, defect_rate=0.5, seed=1, size=48)
    paths = {str(s.image_path) for s in samples}
    for part_id in range(20):
        sample = provider.get(part_id)
        assert sample.source in paths
        assert sample.image.shape == (48, 48, 3)
        assert sample.mask.shape == (48, 48)
        assert (sample.defect_type == "good") == (not sample.mask.any())


def test_dataset_provider_rejects_empty_inputs() -> None:
    with pytest.raises(ValueError):
        DatasetPartProvider([], [], defect_rate=0.0, seed=0, size=48)


def test_stream_parts_are_not_dataset_parts(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=3, n_test_good=1, n_test_per_defect=1, size=64)
    train = [load_image(s.image_path) for s in scan_category(tmp_path, "synthetic_disc")]
    provider = SyntheticPartProvider(seed=0, defect_rate=0.0, size=64)
    for part_id in range(3):
        image = provider.get(part_id).image
        assert not any(np.array_equal(image, other) for other in train)


def test_stream_parts_look_like_dataset_images(tmp_path: Path) -> None:
    """The model learns from saved images, so belt parts must pass the same resampling."""
    provider = SyntheticPartProvider(seed=3, defect_rate=0.5, size=272)
    for part_id in range(6):
        part = provider.get(part_id)
        original = render_part(
            int(part.source.split(":")[1]),
            defect=None if part.defect_type == "good" else part.defect_type,
        )
        path = tmp_path / f"{part_id}.png"
        assert cv2.imwrite(str(path), original.image)
        np.testing.assert_array_equal(part.image, load_image(path, size=272))
        assert part.mask.shape == (272, 272)
        assert set(np.unique(part.mask)) <= {0, 255}
