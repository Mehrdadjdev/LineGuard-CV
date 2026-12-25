from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.data.mvtec import scan_category, summarize
from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.parts import DEFECT_TYPES


@pytest.fixture
def category_dir(tmp_path: Path) -> Path:
    return write_synthetic_category(
        tmp_path, n_train=6, n_test_good=3, n_test_per_defect=2, size=64, seed=0
    )


def test_counts_match_request(tmp_path: Path, category_dir: Path) -> None:
    counts = summarize(scan_category(tmp_path, "synthetic_disc"))
    assert counts["train/good"] == 6
    assert counts["test/good"] == 3
    for defect in DEFECT_TYPES:
        assert counts[f"test/{defect}"] == 2
    assert sum(counts.values()) == 6 + 3 + 2 * len(DEFECT_TYPES)


def test_masks_exist_only_for_defects(tmp_path: Path, category_dir: Path) -> None:
    for sample in scan_category(tmp_path, "synthetic_disc"):
        if sample.label == 1:
            assert sample.mask_path is not None
            mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
            assert mask is not None and mask.any()
        else:
            assert sample.mask_path is None


def test_generation_is_deterministic(tmp_path: Path) -> None:
    first = write_synthetic_category(
        tmp_path / "a", n_train=2, n_test_good=1, n_test_per_defect=1, size=64, seed=3
    )
    second = write_synthetic_category(
        tmp_path / "b", n_train=2, n_test_good=1, n_test_per_defect=1, size=64, seed=3
    )
    for path in sorted(first.rglob("*.png")):
        other = second / path.relative_to(first)
        assert np.array_equal(cv2.imread(str(path)), cv2.imread(str(other)))


def test_train_and_test_parts_differ(tmp_path: Path, category_dir: Path) -> None:
    train = cv2.imread(str(category_dir / "train" / "good" / "000.png"))
    test = cv2.imread(str(category_dir / "test" / "good" / "000.png"))
    assert not np.array_equal(train, test)


def test_refuses_to_overwrite(tmp_path: Path, category_dir: Path) -> None:
    with pytest.raises(FileExistsError):
        write_synthetic_category(
            tmp_path, n_train=1, n_test_good=1, n_test_per_defect=1, size=64, seed=0
        )
