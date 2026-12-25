# Task 04 — Dataset interface: MVTec layout scanner and synthetic category writer

> Status: [PENDING]
> SP: 2 U / 1 A
> Milestone: M1 · Requirements: FR-12, FR-13 · Decisions: D-002

## Goal

Give synthetic parts and MVTec AD one on-disk layout and one scanner, so every later
component reads both through the same interface.

## Files involved

**Created:**
- `src/lineguard/data/__init__.py`
- `src/lineguard/data/mvtec.py`
- `src/lineguard/simulator/dataset.py`
- `tests/data/__init__.py` (empty)
- `tests/data/test_mvtec.py`
- `tests/simulator/test_dataset.py`

Dependency direction: `simulator` imports `data`, never the reverse. The writer renders
parts, so it lives in `simulator`; `data` holds only the scanner and image loading.

## Layout (identical to MVTec AD)

```
<root>/<category>/train/good/000.png
<root>/<category>/test/good/000.png
<root>/<category>/test/<defect_type>/000.png
<root>/<category>/ground_truth/<defect_type>/000_mask.png
```

## Interface

`src/lineguard/data/mvtec.py`:

```python
@dataclass(frozen=True)
class Sample:
    image_path: Path
    mask_path: Path | None          # None for good samples
    label: int                      # 0 good, 1 defective
    defect_type: str                # "good" or the defect folder name
    split: Literal["train", "test"]


def scan_category(root: Path, category: str) -> list[Sample]: ...
def summarize(samples: Sequence[Sample]) -> dict[str, int]: ...
def load_image(path: Path, size: int | None = None) -> np.ndarray: ...
```

- `scan_category` returns samples sorted by `(split, defect_type, image_path.name)`, train
  first. It accepts `.png`, `.jpg`, `.jpeg` and `.bmp`. A missing category directory
  raises `FileNotFoundError` whose message contains the expected path and the text
  `lineguard gen-data`. A defective test image without its mask raises `FileNotFoundError`
  naming the missing mask.
- `summarize` returns counts keyed `"train/good"`, `"test/good"`, `"test/<defect_type>"`.
- `load_image` returns BGR uint8; with `size` it resizes to `size x size` using
  `cv2.INTER_AREA`; an unreadable file raises `ValueError` naming the path.

`src/lineguard/simulator/dataset.py`:

```python
def write_synthetic_category(
    root: Path,
    category: str = "synthetic_disc",
    n_train: int = 200,
    n_test_good: int = 40,
    n_test_per_defect: int = 25,
    size: int = 288,
    seed: int = 0,
) -> Path: ...
```

- Returns `root / category`. Refuses to write into an existing non-empty category
  directory (`FileExistsError`), so a run never mixes two generations.
- Part seeds are disjoint across subsets: train uses `seed * 1_000_000 + i`, test good
  uses `seed * 1_000_000 + 100_000 + i`, defect type number `k` (index in `DEFECT_TYPES`)
  uses `seed * 1_000_000 + 200_000 + 10_000 * k + i`.

## Steps

### Step 1 — Write the failing tests

`tests/simulator/test_dataset.py`:

```python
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
    first = write_synthetic_category(tmp_path / "a", n_train=2, n_test_good=1,
                                     n_test_per_defect=1, size=64, seed=3)
    second = write_synthetic_category(tmp_path / "b", n_train=2, n_test_good=1,
                                      n_test_per_defect=1, size=64, seed=3)
    for path in sorted(first.rglob("*.png")):
        other = second / path.relative_to(first)
        assert np.array_equal(cv2.imread(str(path)), cv2.imread(str(other)))


def test_train_and_test_parts_differ(tmp_path: Path, category_dir: Path) -> None:
    train = cv2.imread(str(category_dir / "train" / "good" / "000.png"))
    test = cv2.imread(str(category_dir / "test" / "good" / "000.png"))
    assert not np.array_equal(train, test)


def test_refuses_to_overwrite(tmp_path: Path, category_dir: Path) -> None:
    with pytest.raises(FileExistsError):
        write_synthetic_category(tmp_path, n_train=1, n_test_good=1,
                                 n_test_per_defect=1, size=64, seed=0)
```

`tests/data/test_mvtec.py`:

```python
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
    with pytest.raises(FileNotFoundError, match=r"000_mask\.png"):
        scan_category(tmp_path, "synthetic_disc")


def test_load_image_resizes(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    cv2.imwrite(str(path), np.full((40, 60, 3), 127, np.uint8))
    assert load_image(path).shape == (40, 60, 3)
    assert load_image(path, size=32).shape == (32, 32, 3)


def test_load_image_unreadable_file(tmp_path: Path) -> None:
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError, match=r"broken\.png"):
        load_image(path)
```

### Step 2 — Run the tests and confirm they fail

```bash
uv run pytest tests/data tests/simulator/test_dataset.py -v
```

Expected: `ModuleNotFoundError: No module named 'lineguard.data'`.

### Step 3 — Implement

- `scan_category`: iterate `train/good`, then each directory under `test` in sorted
  order; for a defect type `d`, the mask of `test/d/<stem>.<ext>` is
  `ground_truth/d/<stem>_mask.png`.
- `write_synthetic_category`: call `render_part` with the seeds given above and write
  with `cv2.imwrite`; file names are zero-padded to three digits.
- `data/__init__.py` re-exports `Sample`, `scan_category`, `summarize`, `load_image`.
- `simulator/__init__.py` re-exports `write_synthetic_category`.

### Step 4 — Run the gate

```bash
uv run pytest tests/data tests/simulator/test_dataset.py -v
make check
```

Expected: 10 tests pass (5 in each file); `make check` exits 0.

### Step 5 — Commit

```bash
git add src/lineguard/data src/lineguard/simulator tests/data tests/simulator
git commit -m "feat(data): add MVTec-layout scanner and synthetic category writer"
```

## Acceptance criteria

- [ ] A generated synthetic category scans to exactly the requested counts.
- [ ] Scanning is deterministic and reports a missing category or mask with a usable message.
- [ ] No test reads anything outside `tmp_path`.
- [ ] `make check` exits 0.
