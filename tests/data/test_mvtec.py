from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.data.mvtec import load_image, scan_category
from lineguard.simulator.dataset import write_synthetic_category


def test_missing_category_error_names_path_and_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as excinfo:
        scan_category(tmp_path, "metal_nut")
    message = str(excinfo.value)
    assert str(tmp_path / "metal_nut") in message
    assert "lineguard gen-data" in message


def test_scan_order_is_deterministic_and_train_first(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=3, n_test_good=2, n_test_per_defect=1, size=64)
    samples = scan_category(tmp_path, "synthetic_disc")
    assert samples == scan_category(tmp_path, "synthetic_disc")
    assert [s.split for s in samples[:3]] == ["train", "train", "train"]
    assert [s.image_path.name for s in samples[:3]] == ["000.png", "001.png", "002.png"]


def test_missing_mask_is_an_error(tmp_path: Path) -> None:
    category = write_synthetic_category(tmp_path, n_train=1, n_test_good=1,
                                        n_test_per_defect=1, size=64)
    (category / "ground_truth" / "scratch" / "000_mask.png").unlink()
    with pytest.raises(FileNotFoundError, match="000_mask.png"):
        scan_category(tmp_path, "synthetic_disc")


def test_load_image_resizes(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), np.full((40, 60, 3), 127, np.uint8))
    assert load_image(path).shape == (40, 60, 3)
    assert load_image(path, size=32).shape == (32, 32, 3)


def test_load_image_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="broken.png"):
        load_image(path)
