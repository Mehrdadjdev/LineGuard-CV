# Task 03 — Synthetic part renderer with defect injection

> Status: [PENDING]
> SP: 3 U / 2 A
> Milestone: M1 · Requirements: FR-12, QT-04 · Decisions: D-002, D-019

## Goal

Render a metal part on a square carrier from a seed, optionally with one injected defect
and its pixel mask, so the whole project can run and be tested without any dataset.

## Files involved

**Created:**
- `src/lineguard/simulator/__init__.py`
- `src/lineguard/simulator/parts.py`
- `tests/simulator/__init__.py` (empty)
- `tests/simulator/test_parts.py`

## Interface

```python
DEFECT_TYPES: tuple[str, ...] = ("scratch", "dent", "stain", "missing_hole")


@dataclass(frozen=True)
class PartSample:
    image: np.ndarray        # (size, size, 3) uint8, BGR
    mask: np.ndarray         # (size, size) uint8, 0 or 255; all zero for a good part
    defect_type: str         # "good" or one of DEFECT_TYPES
    source: str              # "synthetic:<seed>" here; a file path for dataset parts


def render_part(seed: int, size: int = 288, defect: str | None = None) -> PartSample: ...
```

Contract:
- The good part is drawn from `np.random.default_rng([seed, 0])`. The defect is drawn from
  `np.random.default_rng([seed, 1])`. A defective sample is therefore the good sample of
  the same seed plus the defect, which the tests rely on.
- `defect=None` gives `defect_type == "good"`. An unknown defect name raises `ValueError`.

## Steps

### Step 1 — Write the failing tests

`tests/simulator/test_parts.py`:

```python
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
```

### Step 2 — Run the tests and confirm they fail

```bash
uv run pytest tests/simulator/test_parts.py -v
```

Expected: `ModuleNotFoundError: No module named 'lineguard.simulator'`.

### Step 3 — Implement the good part

All sizes are fractions of `size` so any resolution works. Draw in grayscale float32,
convert to 3-channel uint8 at the end.

1. Carrier plate: uniform gray level drawn in [95, 115], plus Gaussian noise (std 3)
   blurred with sigma 1 for a machined look; a 2% wide darker border.
2. Disc: centre at the image centre with a per-seed offset up to 1% of `size`; outer
   radius 0.38 x `size` with a per-seed variation of 2%; gray level in [165, 190].
3. Brushed-metal texture on the disc: an angular term
   `8 * cos(2 * (theta - phase))` with a per-seed `phase`, plus Gaussian noise (std 4).
4. Centre bore: radius 0.12 x `size`, gray level 30.
5. Six bolt holes: radius 0.035 x `size`, on a circle of radius 0.26 x `size`, with a
   per-seed rotation of the pattern; gray level 35.
6. Anti-alias with `cv2.LINE_AA` shapes, then a Gaussian blur of sigma 0.6.

### Step 4 — Implement the defects

Each defect function takes the good image, the disc geometry and the defect generator, and
returns the modified image and the mask. Defects are placed on the disc annulus between
the bore and the outer edge.

| Defect | Rendering | Mask |
|---|---|---|
| `scratch` | Polyline of 3 points, length 0.15 to 0.35 x `size`, thickness 2 px, 45 gray levels brighter than the disc | Same polyline, thickness 4 px |
| `dent` | Filled ellipse with axes 0.03 to 0.06 x `size`, 50 gray levels darker, edge softened with sigma 1.5 | Same ellipse |
| `stain` | Union of 3 overlapping circles with radii 0.03 to 0.05 x `size`, 28 gray levels darker, edge softened with sigma 2 | Union of the circles |
| `missing_hole` | One randomly chosen bolt hole filled with the local disc gray level and texture | Disc of the bolt-hole radius plus 2 px |

Build each defect as a delta image (defective minus good, float32). After softening the
edge, set the delta to zero outside the mask dilated by 3 px
(`cv2.dilate(mask, np.ones((7, 7), np.uint8))`), then add it to the good image. A Gaussian
kernel reaches several sigma, so without this step single gray-level changes leak far
outside the mask. Clip to [0, 255] before converting to uint8. Compute the mask from the
drawing primitive, not from the image difference.

### Step 5 — Run the gate

```bash
uv run pytest tests/simulator/test_parts.py -v
make check
```

Expected: 18 tests pass in this file; `make check` exits 0. Do not change the test. If
the coverage assertion fails (pixels changed outside the dilated mask), the soft edge is
not being limited as described in step 4. If the strength assertion fails (mean difference
below 8), raise the contrast constant of that defect in the table.

### Step 6 — Look at the output

Write a contact sheet to the scratchpad directory (not the repository) and inspect it:
one good part and one of each defect type for seeds 0 to 3. The parts should look like
machined discs and each defect should be visible to the eye.

### Step 7 — Commit

```bash
git add src/lineguard/simulator tests/simulator
git commit -m "feat(simulator): add synthetic part renderer with defect masks"
```

## Acceptance criteria

- [ ] Rendering is a pure function of `(seed, size, defect)`.
- [ ] Every defect type changes pixels only inside its dilated mask and is at least 8 gray levels strong on average.
- [ ] The contact sheet was inspected visually.
- [ ] `make check` exits 0.
