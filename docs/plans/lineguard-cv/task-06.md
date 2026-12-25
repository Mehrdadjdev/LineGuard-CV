# Task 06 — Disturbances: gradual lighting and focus drift, sensor noise

> Status: [PENDING]
> SP: 2 U / 1 A
> Milestone: M1 · Requirements: FR-12 (fault injection for FR-09, FR-10) · Decisions: D-002

## Goal

Degrade the rendered frames in a controlled, repeatable way, so later milestones can test
drift monitoring and robustness against known ground truth.

## Files involved

**Created:**
- `src/lineguard/simulator/disturbance.py`
- `tests/simulator/test_disturbance.py`

**Modified:**
- `src/lineguard/simulator/scene.py` (`ConveyorSimulator.__iter__` applies the disturbance after compositing)
- `src/lineguard/simulator/__init__.py` (re-export)

## Interface

```python
def drift_level(t_s: float, start_s: float, ramp_s: float) -> float: ...
def apply_disturbance(
    image: np.ndarray, level: float, config: DriftConfig, rng: np.random.Generator
) -> np.ndarray: ...
```

- `drift_level` is 0 up to `start_s`, rises linearly, and is 1 from `start_s + ramp_s` on.
- `apply_disturbance` applies, in this order:
  1. Gain: multiply by `1 + level * (brightness_gain_end - 1)`.
  2. Blur: Gaussian with `sigma = level * blur_sigma_end`; skipped when sigma is below 0.05.
  3. Noise: add Gaussian noise with standard deviation `noise_std` (independent of
     `level`); skipped when `noise_std == 0`.
  4. Clip to [0, 255] and round to uint8.
- With `level == 0` and `noise_std == 0` the function returns an array equal to the input.
- The input array is never modified.

Integration in the simulator: frame `i` uses
`level = drift_level(t_s, drift.start_s, drift.ramp_s)` and
`rng = np.random.default_rng([seed, 13, i])`.

## Steps

### Step 1 — Write the failing tests

`tests/simulator/test_disturbance.py`:

```python
import cv2
import numpy as np
import pytest

from lineguard.config import BeltConfig, CameraConfig, DriftConfig, SimulatorConfig
from lineguard.simulator.disturbance import apply_disturbance, drift_level
from lineguard.simulator.providers import SyntheticPartProvider
from lineguard.simulator.scene import ConveyorSimulator


@pytest.fixture
def image() -> np.ndarray:
    rng = np.random.default_rng(0)
    base = rng.integers(40, 200, size=(120, 160, 3)).astype(np.uint8)
    return cv2.GaussianBlur(base, (0, 0), 1.0)


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@pytest.mark.parametrize(
    ("t_s", "expected"), [(0.0, 0.0), (10.0, 0.0), (15.0, 0.5), (20.0, 1.0), (99.0, 1.0)]
)
def test_drift_level_ramp(t_s: float, expected: float) -> None:
    assert drift_level(t_s, start_s=10.0, ramp_s=10.0) == pytest.approx(expected)


def test_no_drift_no_noise_is_identity(image: np.ndarray) -> None:
    config = DriftConfig(brightness_gain_end=0.5, blur_sigma_end=3.0, noise_std=0.0)
    out = apply_disturbance(image, 0.0, config, np.random.default_rng(0))
    assert np.array_equal(out, image)


def test_input_is_not_modified(image: np.ndarray) -> None:
    before = image.copy()
    config = DriftConfig(brightness_gain_end=0.5, blur_sigma_end=3.0, noise_std=5.0)
    apply_disturbance(image, 1.0, config, np.random.default_rng(0))
    assert np.array_equal(image, before)


def test_full_brightness_drift_scales_mean(image: np.ndarray) -> None:
    config = DriftConfig(brightness_gain_end=0.6, noise_std=0.0)
    out = apply_disturbance(image, 1.0, config, np.random.default_rng(0))
    assert out.mean() == pytest.approx(0.6 * image.mean(), rel=0.02)


def test_brightness_is_monotonic_in_level(image: np.ndarray) -> None:
    config = DriftConfig(brightness_gain_end=0.6, noise_std=0.0)
    means = [
        apply_disturbance(image, level, config, np.random.default_rng(0)).mean()
        for level in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert all(a > b for a, b in zip(means, means[1:], strict=False))


def test_full_blur_drift_halves_sharpness(image: np.ndarray) -> None:
    config = DriftConfig(blur_sigma_end=3.0, noise_std=0.0)
    out = apply_disturbance(image, 1.0, config, np.random.default_rng(0))
    assert sharpness(out) < 0.5 * sharpness(image)


def test_noise_is_seeded(image: np.ndarray) -> None:
    config = DriftConfig(noise_std=4.0)
    first = apply_disturbance(image, 0.0, config, np.random.default_rng(1))
    second = apply_disturbance(image, 0.0, config, np.random.default_rng(1))
    third = apply_disturbance(image, 0.0, config, np.random.default_rng(2))
    assert np.array_equal(first, second)
    assert not np.array_equal(first, third)
    residual = first.astype(np.float64) - image.astype(np.float64)
    assert residual.std() == pytest.approx(4.0, rel=0.15)


def simulate_means(gain_end: float) -> list[float]:
    config = SimulatorConfig(
        seed=0,
        duration_s=4.0,
        camera=CameraConfig(width=320, height=180, fps=30.0),
        belt=BeltConfig(speed_px_s=120.0, pitch_px=120.0, carrier_size_px=64, lane_y_px=90.0),
        drift=DriftConfig(start_s=1.0, ramp_s=2.0, brightness_gain_end=gain_end, noise_std=0.0),
    )
    provider = SyntheticPartProvider(0, 0.0, 64)
    return [float(f.image.mean()) for f in ConveyorSimulator(config, provider)]


def test_simulator_applies_drift_only_after_start() -> None:
    reference = simulate_means(gain_end=1.0)
    drifted = simulate_means(gain_end=0.6)
    assert drifted[:30] == reference[:30]
    for with_drift, without in zip(drifted[-30:], reference[-30:], strict=True):
        assert with_drift == pytest.approx(0.6 * without, rel=0.02)
```

### Step 2 — Run the tests and confirm they fail

```bash
uv run pytest tests/simulator/test_disturbance.py -v
```

Expected: `ModuleNotFoundError: No module named 'lineguard.simulator.disturbance'`.

### Step 3 — Implement

Work in float32. Use `cv2.GaussianBlur(image, (0, 0), sigma)` so the kernel size follows
sigma. Draw noise with `rng.normal(0.0, noise_std, size=image.shape)`. Then call
`apply_disturbance` at the end of frame composition in `ConveyorSimulator.__iter__`.

`render_background` stays free of disturbance. The scene test
`test_ground_truth_boxes_cover_all_rendered_parts` uses `noise_std = 0` and the default
drift (gain 1, blur 0), so it still compares like with like.

### Step 4 — Run the gate

```bash
uv run pytest tests/simulator -v
make check
```

Expected: all tests in `tests/simulator` pass, including those of task 05; `make check` exits 0.

### Step 5 — Commit

```bash
git add src/lineguard/simulator tests/simulator
git commit -m "feat(simulator): add gradual lighting and blur drift with sensor noise"
```

## Acceptance criteria

- [ ] With `brightness_gain_end = 0.6` and no noise, mean intensity at full drift is 0.6 times the undrifted mean within 2%.
- [ ] With `blur_sigma_end = 3`, Laplacian variance at full drift is below 50% of the undrifted value.
- [ ] No drift and no noise leaves frames unchanged.
- [ ] `make check` exits 0.
