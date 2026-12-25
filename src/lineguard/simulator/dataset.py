"""Write a synthetic category in the MVTec AD directory layout."""

import json
from pathlib import Path

import cv2

from lineguard.data import DATASET_MARKER
from lineguard.simulator.parts import DEFECT_TYPES, PartSample, render_part

_SEED_STRIDE = 1_000_000
_TEST_GOOD_OFFSET = 100_000
_DEFECT_OFFSET = 200_000
_DEFECT_STRIDE = 10_000


def _write_image(path: Path, sample: PartSample) -> None:
    if not cv2.imwrite(str(path), sample.image):
        raise OSError(f"cannot write image: {path}")


def write_synthetic_category(
    root: Path,
    category: str = "synthetic_disc",
    n_train: int = 200,
    n_test_good: int = 40,
    n_test_per_defect: int = 25,
    size: int = 288,
    seed: int = 0,
) -> Path:
    """Render a full category. Part seeds are disjoint between all subsets."""
    base = root / category
    if base.exists() and any(base.iterdir()):
        raise FileExistsError(f"refusing to overwrite existing dataset: {base}")

    base.mkdir(parents=True, exist_ok=True)
    marker = {"data_source": "synthetic", "seed": seed, "size": size}
    (base / DATASET_MARKER).write_text(json.dumps(marker) + "\n", encoding="utf-8")

    first = seed * _SEED_STRIDE
    for subset, count, offset in (
        ("train", n_train, 0),
        ("test", n_test_good, _TEST_GOOD_OFFSET),
    ):
        folder = base / subset / "good"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            _write_image(folder / f"{i:03d}.png", render_part(first + offset + i, size))

    for k, defect in enumerate(DEFECT_TYPES):
        images = base / "test" / defect
        masks = base / "ground_truth" / defect
        images.mkdir(parents=True, exist_ok=True)
        masks.mkdir(parents=True, exist_ok=True)
        for i in range(n_test_per_defect):
            sample = render_part(first + _DEFECT_OFFSET + _DEFECT_STRIDE * k + i, size, defect)
            _write_image(images / f"{i:03d}.png", sample)
            mask_path = masks / f"{i:03d}_mask.png"
            if not cv2.imwrite(str(mask_path), sample.mask):
                raise OSError(f"cannot write mask: {mask_path}")
    return base
