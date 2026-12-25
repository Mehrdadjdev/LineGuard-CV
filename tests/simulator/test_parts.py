import cv2
import numpy as np
import pytest

from lineguard.simulator.parts import DEFECT_TYPES, render_part


def test_good_part_shape_dtype_and_empty_mask() -> None:
    sample = render_part(seed=1, size=288)
    assert sample.image.shape == (288, 288, 3)
    assert sample.image.dtype == np.uint8
    assert sample.mask.shape == (288, 288)
    assert sample.mask.dtype == np.uint8
    assert not sample.mask.any()
    assert sample.defect_type == "good"
    assert sample.source == "synthetic:1"


def test_same_seed_gives_identical_part() -> None:
    first, second = render_part(seed=5), render_part(seed=5)
    assert np.array_equal(first.image, second.image)


def test_different_seeds_give_different_parts() -> None:
    assert not np.array_equal(render_part(seed=5).image, render_part(seed=6).image)


def test_size_is_respected() -> None:
    assert render_part(seed=1, size=96).image.shape == (96, 96, 3)


def test_part_is_not_a_flat_image() -> None:
    assert render_part(seed=1).image.std() > 10.0


@pytest.mark.parametrize("defect", DEFECT_TYPES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_defect_is_visible_and_covered_by_mask(defect: str, seed: int) -> None:
    good = render_part(seed=seed)
    bad = render_part(seed=seed, defect=defect)
    assert bad.defect_type == defect
    assert set(np.unique(bad.mask)) <= {0, 255}

    area = (bad.mask > 0).mean()
    assert 0.0005 <= area <= 0.05

    changed = (good.image != bad.image).any(axis=2)
    assert changed.any()
    tolerance = cv2.dilate(bad.mask, np.ones((11, 11), np.uint8)) > 0
    assert not (changed & ~tolerance).any()

    difference = np.abs(good.image.astype(np.int16) - bad.image.astype(np.int16)).max(axis=2)
    assert difference[bad.mask > 0].mean() >= 8.0


def test_unknown_defect_raises() -> None:
    with pytest.raises(ValueError, match="unknown defect"):
        render_part(seed=1, defect="rust")


@pytest.mark.parametrize("defect", ["dent", "stain"])
def test_surface_defects_sit_on_metal_not_in_holes(defect: str) -> None:
    for seed in range(20):
        good = render_part(seed=seed)
        mask = render_part(seed=seed, defect=defect).mask > 0
        assert (good.image[:, :, 0][mask] < 80).mean() < 0.05
