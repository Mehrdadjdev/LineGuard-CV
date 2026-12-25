# Task 05 — Conveyor scene: part providers, belt motion and ground truth

> Status: [PENDING]
> SP: 5 U / 2 A
> Milestone: M1 · Requirements: FR-12, NFR-04 · Decisions: D-002

## Goal

Render the camera view of the moving belt frame by frame, with exact ground truth for
every carrier, as a deterministic function of the configuration.

## Files involved

**Created:**
- `src/lineguard/simulator/providers.py`
- `src/lineguard/simulator/scene.py`
- `tests/simulator/test_providers.py`
- `tests/simulator/test_scene.py`

**Modified:**
- `src/lineguard/simulator/__init__.py` (re-export the new public names)

## Interface

`src/lineguard/simulator/providers.py`:

```python
class PartProvider(Protocol):
    def defect_type_of(self, part_id: int) -> str: ...   # cheap, no rendering
    def get(self, part_id: int) -> PartSample: ...


class SyntheticPartProvider:
    def __init__(self, seed: int, defect_rate: float, size: int) -> None: ...


class DatasetPartProvider:
    def __init__(
        self,
        good: Sequence[Sample],
        defective: Sequence[Sample],
        defect_rate: float,
        seed: int,
        size: int,
    ) -> None: ...
```

- Both providers decide per part with `np.random.default_rng([seed, part_id])`: the first
  uniform draw below `defect_rate` makes the part defective; the second draw selects the
  defect type (synthetic) or the sample (dataset). The decision depends only on
  `(seed, part_id)`, never on call order.
- `SyntheticPartProvider.get(part_id)` calls
  `render_part(seed=500_000_000 + seed * 1_000_000 + part_id, size=size, defect=...)`. The
  offset keeps parts on the belt disjoint from the images `gen-data` writes, so a model is
  never tested in-line on parts from its own memory bank.
- `DatasetPartProvider.get(part_id)` loads the chosen image with
  `load_image(path, size=size)`; the mask is loaded the same way with nearest-neighbour
  resizing, or is all zero for a good part. `source` is the image path as a string. An
  empty `good` list raises `ValueError`; an empty `defective` list with
  `defect_rate > 0` raises `ValueError`.

`src/lineguard/simulator/scene.py`:

```python
@dataclass(frozen=True)
class PartGT:
    part_id: int
    cx: float
    cy: float
    size: float
    angle_deg: float
    quad: tuple[tuple[float, float], ...]          # 4 corners, clockwise from top-left
    bbox_xyxy: tuple[float, float, float, float]   # axis-aligned bounds of quad, unclipped
    label: int                                     # 0 good, 1 defective
    defect_type: str
    source: str
    fully_visible: bool


@dataclass(frozen=True)
class Frame:
    index: int
    t_s: float
    image: np.ndarray                              # (height, width, 3) uint8 BGR
    parts: tuple[PartGT, ...]                      # ordered by part_id


class ConveyorSimulator:
    def __init__(self, config: SimulatorConfig, provider: PartProvider) -> None: ...
    def __len__(self) -> int: ...                  # config.n_frames
    def __iter__(self) -> Iterator[Frame]: ...
    def render_background(self, t_s: float) -> np.ndarray: ...
```

## Kinematics (the contract the tests check)

- Frame `i` has `t_s = i / fps`.
- Part `k` (k = 0, 1, 2, ...) has centre
  `cx_k(t) = speed_px_s * t - carrier_size_px / 2 - k * pitch_px`, so part 0 starts
  entering at `t = 0` and parts follow every `pitch_px / speed_px_s` seconds.
- `cy_k = lane_y_px + u_k` and `angle_k = a_k`, where `u_k` is uniform in
  `[-pos_jitter_px, pos_jitter_px]` and `a_k` uniform in
  `[-rot_jitter_deg, rot_jitter_deg]`, both drawn from
  `np.random.default_rng([seed, 7, k])`. They are constant for the life of the part.
- Camera shake: per frame, an offset `(dx, dy)` drawn from a normal distribution with
  standard deviation `camera.jitter_px` using `np.random.default_rng([seed, 11, i])`. It
  is added to the background shift and to every part position, so ground truth stays in
  image coordinates.
- A part is listed in `Frame.parts` when its `bbox_xyxy` intersects the image rectangle.
  `fully_visible` is true when all four quad corners satisfy `0 <= x <= width - 1` and
  `0 <= y <= height - 1`.

## Steps

### Step 1 — Write the failing provider tests

`tests/simulator/test_providers.py`:

```python
from pathlib import Path

import numpy as np
import pytest

from lineguard.data import scan_category
from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.parts import DEFECT_TYPES
from lineguard.simulator.providers import DatasetPartProvider, SyntheticPartProvider


def test_defect_rate_is_realised() -> None:
    provider = SyntheticPartProvider(seed=0, defect_rate=0.1, size=64)
    n = 1000
    defective = sum(provider.defect_type_of(i) != "good" for i in range(n))
    sigma = (n * 0.1 * 0.9) ** 0.5
    assert abs(defective - n * 0.1) <= 3 * sigma


def test_rate_zero_and_one() -> None:
    assert all(
        SyntheticPartProvider(0, 0.0, 64).defect_type_of(i) == "good" for i in range(50)
    )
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
```

### Step 2 — Write the failing scene tests

`tests/simulator/test_scene.py`:

```python
import hashlib

import numpy as np
import pytest

from lineguard.config import BeltConfig, CameraConfig, DriftConfig, SimulatorConfig
from lineguard.simulator.providers import SyntheticPartProvider
from lineguard.simulator.scene import ConveyorSimulator, Frame


def small_config(seed: int = 0, **belt: float) -> SimulatorConfig:
    belt_values = {"speed_px_s": 120.0, "pitch_px": 120.0, "carrier_size_px": 64,
                   "lane_y_px": 90.0, "pos_jitter_px": 2.0, "rot_jitter_deg": 3.0}
    belt_values.update(belt)
    return SimulatorConfig(
        seed=seed,
        duration_s=4.0,
        camera=CameraConfig(width=320, height=180, fps=30.0),
        belt=BeltConfig(**belt_values),
        drift=DriftConfig(noise_std=0.0),
    )


def run(config: SimulatorConfig) -> list[Frame]:
    provider = SyntheticPartProvider(config.seed, config.defects.rate,
                                     config.belt.carrier_size_px)
    return list(ConveyorSimulator(config, provider))


def digest(frames: list[Frame]) -> str:
    sha = hashlib.sha256()
    for frame in frames:
        sha.update(frame.image.tobytes())
    return sha.hexdigest()


def test_frame_count_shape_and_time() -> None:
    config = small_config()
    frames = run(config)
    assert len(frames) == config.n_frames == 120
    assert frames[0].image.shape == (180, 320, 3)
    assert frames[0].image.dtype == np.uint8
    assert frames[30].t_s == pytest.approx(1.0)
    assert [f.index for f in frames[:3]] == [0, 1, 2]


def test_parts_move_at_belt_speed() -> None:
    frames = run(small_config())
    track = [(f.index, p.cx) for f in frames for p in f.parts if p.part_id == 1]
    assert len(track) > 10
    steps = np.diff([cx for _, cx in track])
    assert np.allclose(steps, 120.0 / 30.0, atol=1e-6)


def test_part_ids_appear_in_order() -> None:
    first_seen: list[int] = []
    for frame in run(small_config()):
        assert [p.part_id for p in frame.parts] == sorted(p.part_id for p in frame.parts)
        for part in frame.parts:
            if part.part_id not in first_seen:
                first_seen.append(part.part_id)
    assert first_seen == list(range(len(first_seen)))
    assert len(first_seen) >= 3


def test_part_attributes_are_constant_over_its_life() -> None:
    seen: dict[int, tuple[float, float, int, str, str]] = {}
    for frame in run(small_config()):
        for p in frame.parts:
            key = (p.cy, p.angle_deg, p.label, p.defect_type, p.source)
            assert seen.setdefault(p.part_id, key) == key


def test_jitter_stays_within_limits() -> None:
    for frame in run(small_config()):
        for p in frame.parts:
            assert abs(p.cy - 90.0) <= 2.0
            assert abs(p.angle_deg) <= 3.0


def test_same_seed_is_bit_identical_and_other_seed_differs() -> None:
    assert digest(run(small_config(seed=3))) == digest(run(small_config(seed=3)))
    assert digest(run(small_config(seed=3))) != digest(run(small_config(seed=4)))


def test_ground_truth_boxes_cover_all_rendered_parts() -> None:
    config = small_config()
    provider = SyntheticPartProvider(config.seed, config.defects.rate, 64)
    simulator = ConveyorSimulator(config, provider)
    for frame in list(simulator)[::10]:
        background = simulator.render_background(frame.t_s)
        changed = (frame.image != background).any(axis=2)
        allowed = np.zeros_like(changed)
        for part in frame.parts:
            x0, y0, x1, y1 = part.bbox_xyxy
            allowed[max(0, int(y0) - 2): int(y1) + 3, max(0, int(x0) - 2): int(x1) + 3] = True
            cx, cy = int(round(part.cx)), int(round(part.cy))
            if 4 <= cx < 316 and 4 <= cy < 176:
                assert changed[cy - 4: cy + 5, cx - 4: cx + 5].any()
        assert not (changed & ~allowed).any()


def test_carrier_has_a_light_frame() -> None:
    frames = run(small_config(rot_jitter_deg=0.0, pos_jitter_px=0.0))
    checked = 0
    for frame in frames:
        for p in frame.parts:
            if p.fully_visible:
                x = int(round(p.cx - p.size / 2)) + 3
                assert frame.image[int(round(p.cy)), x].min() >= 180
                checked += 1
    assert checked > 0


def test_fully_visible_flag() -> None:
    frames = run(small_config(rot_jitter_deg=0.0, pos_jitter_px=0.0))
    for frame in frames:
        for p in frame.parts:
            inside = p.bbox_xyxy[0] >= 0 and p.bbox_xyxy[2] <= 319
            assert p.fully_visible == inside
```

### Step 3 — Run the tests and confirm they fail

```bash
uv run pytest tests/simulator/test_providers.py tests/simulator/test_scene.py -v
```

Expected: `ModuleNotFoundError` for `lineguard.simulator.providers`.

### Step 4 — Implement the providers

As specified in the Interface section.

### Step 5 — Implement the scene

1. Background: build once a noise strip of size `height x (2 * width)` with gray level 45
   and Gaussian noise of standard deviation 6 from `np.random.default_rng([seed, 3])`,
   blurred with sigma 1.2, and make it horizontally tileable by building it at width
   `width` and concatenating it with itself. Two lighter rails (gray 80, 6% of the height
   each) run along the top and bottom edges and do not move. `render_background(t_s)`
   returns the strip shifted by `int(round(speed_px_s * t_s)) % width` to the right, with
   the rails drawn on top. Camera shake is not applied in `render_background`; the test
   uses a configuration with `jitter_px = 0`.
2. For each frame, find the visible part indices from the kinematics, fetch each
   `PartSample` from the provider (keep a small dictionary cache keyed by `part_id`, and
   drop entries once the part has left the frame), build the carrier tile and composite it:
   - Carrier tile (design doc, section 3.3): a `carrier_size_px` square filled with gray
     level 215 (the light frame), with the part image pasted in the centre at size
     `carrier_size_px - 2 * carrier_frame_px`. A provider image of another size is resized
     with `cv2.INTER_AREA`. Cache the tile, not the raw sample.
   - Build the 2x3 affine matrix that maps the part image centre to `(cx, cy)` with
     rotation `angle_deg`.
   - `cv2.warpAffine` the part image and an all-255 single-channel alpha image with
     `cv2.INTER_LINEAR` and `cv2.BORDER_CONSTANT` (value 0) to the frame size.
   - Blend with the alpha as a float in [0, 1].
3. Compute `quad` by transforming the four part corners with the same matrix, and
   `bbox_xyxy` from the minimum and maximum of the quad.
4. Apply no lighting or blur here; task 06 adds the disturbance step.

### Step 6 — Run the gate

```bash
uv run pytest tests/simulator -v
make check
```

Expected: all tests in `tests/simulator` pass; `make check` exits 0.

### Step 7 — Look at the output

Write frames 0, 30, 60 and 90 of the reference configuration (1280 x 720) to the
scratchpad directory and inspect them: carriers evenly spaced, moving left to right,
slightly rotated, on a textured belt.

### Step 8 — Commit

```bash
git add src/lineguard/simulator tests/simulator
git commit -m "feat(simulator): add conveyor scene with part providers and ground truth"
```

## Acceptance criteria

- [ ] Realised defect rate over 1000 parts is within three binomial standard deviations of the configured rate.
- [ ] Ground-truth centres advance by exactly `speed_px_s / fps` per frame.
- [ ] Two runs with one seed are bit-identical; a different seed changes the frames.
- [ ] Pixels outside the ground-truth boxes equal the empty-belt background.
- [ ] `make check` exits 0.
