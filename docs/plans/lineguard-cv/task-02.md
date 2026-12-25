# Task 02 — Configuration schemas

> Status: [PENDING]
> SP: 2 U / 1 A
> Milestone: M1 · Requirements: NFR-04, NFR-07 · Decisions: D-001

## Goal

Define validated, immutable configuration for the simulator, load it from YAML, and
compute a stable configuration hash used later for traceability.

## Files involved

**Created:**
- `src/lineguard/config/__init__.py`
- `src/lineguard/config/schema.py`
- `src/lineguard/config/loader.py`
- `configs/line.default.yaml`
- `tests/config/__init__.py` (empty)
- `tests/config/test_schema.py`
- `tests/config/test_loader.py`

## Interface

`src/lineguard/config/schema.py`. Every model uses
`model_config = ConfigDict(extra="forbid", frozen=True)`.

```python
class CameraConfig(BaseModel):
    width: int = Field(1280, gt=0)
    height: int = Field(720, gt=0)
    fps: float = Field(30.0, gt=0)
    jitter_px: float = Field(0.0, ge=0)        # std of per-frame camera shake


class BeltConfig(BaseModel):
    speed_px_s: float = Field(480.0, gt=0)
    pitch_px: float = Field(480.0, gt=0)       # distance between carrier centres
    carrier_size_px: int = Field(288, gt=0)   # outer size, frame included
    carrier_frame_px: int = Field(8, ge=0)     # light frame drawn around the part image
    lane_y_px: float = 360.0                   # y of the lane centre
    pos_jitter_px: float = Field(4.0, ge=0)    # per-part lateral offset, uniform +/-
    rot_jitter_deg: float = Field(3.0, ge=0)   # per-part rotation, uniform +/-


class DefectConfig(BaseModel):
    rate: float = Field(0.1, ge=0.0, le=1.0)


class DriftConfig(BaseModel):
    start_s: float = Field(0.0, ge=0)
    ramp_s: float = Field(60.0, gt=0)
    brightness_gain_end: float = Field(1.0, gt=0)
    blur_sigma_end: float = Field(0.0, ge=0)
    noise_std: float = Field(2.0, ge=0)


class PartSourceConfig(BaseModel):
    kind: Literal["synthetic", "dataset"] = "synthetic"
    root: Path = Path("data/synthetic")
    category: str = "synthetic_disc"


class SimulatorConfig(BaseModel):
    seed: int = 0
    duration_s: float = Field(20.0, gt=0)
    camera: CameraConfig = CameraConfig()
    belt: BeltConfig = BeltConfig()
    defects: DefectConfig = DefectConfig()
    drift: DriftConfig = DriftConfig()
    parts: PartSourceConfig = PartSourceConfig()

    @property
    def n_frames(self) -> int: ...             # round(duration_s * camera.fps)

    # model_validator(mode="after"):
    #   belt.carrier_size_px < camera.height, else ValueError
    #   belt.pitch_px >= belt.carrier_size_px, else ValueError
    #   2 * belt.carrier_frame_px < belt.carrier_size_px, else ValueError


class LineConfig(BaseModel):
    simulator: SimulatorConfig = SimulatorConfig()
```

`src/lineguard/config/loader.py`:

```python
def load_config(path: Path) -> LineConfig: ...
def config_hash(config: BaseModel) -> str: ...
```

`config/__init__.py` re-exports all schema classes, `load_config` and `config_hash`.

## Steps

### Step 1 — Write the failing tests

`tests/config/test_schema.py`:

```python
import pytest
from pydantic import ValidationError

from lineguard.config import BeltConfig, CameraConfig, DefectConfig, LineConfig, SimulatorConfig


def test_defaults_are_the_reference_scenario() -> None:
    sim = LineConfig().simulator
    assert (sim.camera.width, sim.camera.height, sim.camera.fps) == (1280, 720, 30.0)
    assert sim.belt.speed_px_s == 480.0
    assert sim.belt.pitch_px == 480.0
    assert sim.belt.carrier_size_px == 288
    assert sim.defects.rate == 0.1


def test_n_frames_is_duration_times_fps() -> None:
    assert SimulatorConfig(duration_s=2.0).n_frames == 60


def test_unknown_key_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CameraConfig(widht=10)  # type: ignore[call-arg]


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_defect_rate_must_be_a_probability(rate: float) -> None:
    with pytest.raises(ValidationError):
        DefectConfig(rate=rate)


def test_carrier_must_fit_in_frame() -> None:
    with pytest.raises(ValidationError):
        SimulatorConfig(camera=CameraConfig(height=200), belt=BeltConfig(carrier_size_px=288))


def test_pitch_must_not_be_smaller_than_carrier() -> None:
    with pytest.raises(ValidationError):
        SimulatorConfig(belt=BeltConfig(pitch_px=100.0, carrier_size_px=288))


def test_frame_must_leave_room_for_the_part() -> None:
    with pytest.raises(ValidationError):
        SimulatorConfig(belt=BeltConfig(carrier_size_px=64, carrier_frame_px=32, pitch_px=100.0),
                        camera=CameraConfig(height=180))


def test_models_are_immutable() -> None:
    config = LineConfig()
    with pytest.raises(ValidationError):
        config.simulator = SimulatorConfig(seed=1)  # type: ignore[misc]
```

`tests/config/test_loader.py`:

```python
from pathlib import Path

import pytest
from pydantic import ValidationError

from lineguard.config import LineConfig, SimulatorConfig, config_hash, load_config


def test_load_config_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "line.yaml"
    path.write_text("simulator:\n  seed: 7\n  belt:\n    speed_px_s: 240.0\n")
    config = load_config(path)
    assert config.simulator.seed == 7
    assert config.simulator.belt.speed_px_s == 240.0
    assert config.simulator.camera.width == 1280


def test_load_config_empty_file_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("")
    assert load_config(path) == LineConfig()


def test_load_config_rejects_unknown_key(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("simulator:\n  camera:\n    widht: 10\n")
    with pytest.raises(ValidationError):
        load_config(path)


def test_load_config_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")


def test_default_yaml_equals_schema_defaults() -> None:
    assert load_config(Path("configs/line.default.yaml")) == LineConfig()


def test_config_hash_is_stable_and_sensitive() -> None:
    first = config_hash(LineConfig())
    assert first == config_hash(LineConfig())
    assert len(first) == 12
    assert int(first, 16) >= 0
    changed = LineConfig(simulator=SimulatorConfig(seed=1))
    assert config_hash(changed) != first
```

### Step 2 — Run the tests and confirm they fail

```bash
uv run pytest tests/config -v
```

Expected: `ModuleNotFoundError: No module named 'lineguard.config'`.

### Step 3 — Implement

- Schema: as in the Interface section, with the `model_validator` and the `n_frames`
  property filled in.
- `load_config`: read the file with `yaml.safe_load`; treat `None` (empty file) as `{}`;
  return `LineConfig.model_validate(data)`. A missing file raises `FileNotFoundError`
  from `Path.read_text` unchanged.
- `config_hash`: `json.dumps(config.model_dump(mode="json"), sort_keys=True,
  separators=(",", ":"))`, SHA-256, first 12 hexadecimal characters.
- `configs/line.default.yaml`: write every field of the reference scenario explicitly
  with the default values, with a one-line comment per section. The test
  `test_default_yaml_equals_schema_defaults` keeps the file and the schema in step.

### Step 4 — Run the gate

```bash
uv run pytest tests/config -v
make check
```

Expected: 15 tests pass in `tests/config` (the parametrised test counts twice); `make check` exits 0.

### Step 5 — Commit

```bash
git add src/lineguard/config configs tests/config
git commit -m "feat(config): add simulator configuration schemas and loader"
```

## Acceptance criteria

- [ ] Unknown keys, out-of-range values and geometrically impossible layouts are rejected.
- [ ] `configs/line.default.yaml` loads to an object equal to `LineConfig()`.
- [ ] `config_hash` is identical across processes for equal configurations (run the test twice).
- [ ] `make check` exits 0.
