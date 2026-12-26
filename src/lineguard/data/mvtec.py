"""Scanner for datasets in the MVTec AD directory layout.

::

    <root>/<category>/train/good/000.png
    <root>/<category>/test/<good or defect type>/000.png
    <root>/<category>/ground_truth/<defect type>/000_mask.png
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

# Written next to generated data, so reports can never pass it off as real images.
DATASET_MARKER = "lineguard_dataset.json"

_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class Sample:
    """One dataset image."""

    image_path: Path
    mask_path: Path | None  # None for good samples
    label: int  # 0 good, 1 defective
    defect_type: str  # "good" or the defect folder name
    split: Literal["train", "test"]


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in _EXTENSIONS)


def scan_category(root: Path, category: str) -> list[Sample]:
    """List all samples of a category: train first, then test folders in sorted order."""
    base = root / category
    if not base.is_dir():
        raise FileNotFoundError(
            f"dataset category not found: {base}. Download MVTec AD into {root}, "
            f"or create synthetic data with: lineguard gen-data --out {root}"
        )
    samples = [Sample(path, None, 0, "good", "train") for path in _images(base / "train" / "good")]
    test_dir = base / "test"
    folders = sorted(p for p in test_dir.iterdir() if p.is_dir()) if test_dir.is_dir() else []
    for folder in folders:
        defect_type = folder.name
        for path in _images(folder):
            if defect_type == "good":
                samples.append(Sample(path, None, 0, "good", "test"))
                continue
            mask_path = base / "ground_truth" / defect_type / f"{path.stem}_mask.png"
            if not mask_path.is_file():
                raise FileNotFoundError(f"ground-truth mask not found: {mask_path}")
            samples.append(Sample(path, mask_path, 1, defect_type, "test"))
    return samples


def summarize(samples: Sequence[Sample]) -> dict[str, int]:
    """Count samples per ``"<split>/<defect type>"``."""
    return dict(Counter(f"{s.split}/{s.defect_type}" for s in samples))


def resize_square(image: NDArray[np.uint8], size: int) -> NDArray[np.uint8]:
    """Area averaging for reduction; for enlargement it would repeat pixels in blocks."""
    method = cv2.INTER_LINEAR if max(image.shape[:2]) < size else cv2.INTER_AREA
    return cv2.resize(image, (size, size), interpolation=method).astype(np.uint8)


def load_image(path: Path, size: int | None = None) -> NDArray[np.uint8]:
    """Read an image as BGR uint8, optionally resized to ``size x size``."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    pixels = image.astype(np.uint8)
    return pixels if size is None else resize_square(pixels, size)
