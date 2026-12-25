# Task 07 — Run recorder and CLI: `gen-data` and `simulate`

> Status: [PENDING]
> SP: 3 U / 1 A
> Milestone: M1 · Requirements: FR-12, NFR-04, NFR-06 · Decisions: D-020

## Goal

Make the test bench usable from the command line: generate a synthetic dataset, and record
a simulated run as video, ground truth and a summary that proves reproducibility.

## Files involved

**Created:**
- `src/lineguard/simulator/recorder.py`
- `tests/simulator/test_recorder.py`
- `tests/test_cli.py`

**Modified:**
- `src/lineguard/cli.py` (register subcommands `gen-data` and `simulate`)
- `src/lineguard/simulator/__init__.py` (re-export)
- `tests/test_smoke.py` (no change expected; it must still pass)

## Interface

`src/lineguard/simulator/recorder.py`:

```python
@dataclass(frozen=True)
class RunSummary:
    n_frames: int
    n_parts: int                 # distinct part_id values seen
    n_defective: int             # distinct defective part_id values seen
    frames_sha256: str           # SHA-256 over the raw bytes of all frames, in order
    config_hash: str
    seed: int
    video_path: Path | None      # None when video was disabled or the codec is unavailable
    gt_path: Path


def build_provider(config: SimulatorConfig) -> PartProvider: ...
def write_run(config: SimulatorConfig, out_dir: Path, video: bool = True) -> RunSummary: ...
```

- `build_provider`: `kind == "synthetic"` gives a `SyntheticPartProvider`;
  `kind == "dataset"` scans `parts.root / parts.category` and builds a
  `DatasetPartProvider` from the `test` split (good and defective samples).
- `write_run` creates `out_dir` (parents included) and writes:
  - `gt.jsonl`: one JSON object per frame with keys `index`, `t_s`, `parts`; each part
    has every field of `PartGT`. Floats are rounded to 3 decimals and keys are sorted, so
    the file is byte-stable.
  - `video.mp4` through `cv2.VideoWriter` with the `mp4v` codec, when `video` is true.
    If the writer does not open, no video is written, a warning is logged and
    `video_path` is `None`.
  - `summary.json`: the `RunSummary` fields (paths as strings relative to `out_dir`).
- The hash is over raw frames because video compression is lossy.

CLI:

```
lineguard gen-data --out data/synthetic [--category synthetic_disc] [--seed 0]
                   [--n-train 200] [--n-test-good 40] [--n-test-per-defect 25] [--size 288]
lineguard simulate --config configs/line.default.yaml --out artifacts/sim/run0
                   [--duration SECONDS] [--seed N] [--no-video]
```

- `--duration` and `--seed` override the configuration (build a new `SimulatorConfig`
  with `model_copy(update=...)`).
- Both commands print one summary line and return 0. A `FileNotFoundError`,
  `FileExistsError` or Pydantic `ValidationError` is printed to standard error as
  `error: <message>` and the command returns 1.

## Steps

### Step 1 — Write the failing tests

`tests/simulator/test_recorder.py`:

```python
import json
from pathlib import Path

from lineguard.config import BeltConfig, CameraConfig, DriftConfig, SimulatorConfig
from lineguard.simulator.recorder import write_run


def tiny(seed: int = 0) -> SimulatorConfig:
    return SimulatorConfig(
        seed=seed,
        duration_s=2.0,
        camera=CameraConfig(width=320, height=180, fps=30.0),
        belt=BeltConfig(speed_px_s=120.0, pitch_px=120.0, carrier_size_px=64, lane_y_px=90.0),
        drift=DriftConfig(noise_std=1.0),
    )


def test_ground_truth_has_one_line_per_frame(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=False)
    lines = summary.gt_path.read_text().splitlines()
    assert len(lines) == summary.n_frames == 60
    first = json.loads(lines[0])
    assert set(first) == {"index", "t_s", "parts"}
    part = json.loads(lines[30])["parts"][0]
    assert {"part_id", "cx", "cy", "quad", "bbox_xyxy", "label", "defect_type"} <= set(part)


def test_two_runs_with_one_seed_are_identical(tmp_path: Path) -> None:
    first = write_run(tiny(seed=5), tmp_path / "a", video=False)
    second = write_run(tiny(seed=5), tmp_path / "b", video=False)
    assert first.frames_sha256 == second.frames_sha256
    assert first.gt_path.read_bytes() == second.gt_path.read_bytes()
    assert first.config_hash == second.config_hash


def test_other_seed_changes_the_run(tmp_path: Path) -> None:
    first = write_run(tiny(seed=5), tmp_path / "a", video=False)
    second = write_run(tiny(seed=6), tmp_path / "b", video=False)
    assert first.frames_sha256 != second.frames_sha256


def test_summary_file_matches_returned_summary(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=False)
    stored = json.loads((tmp_path / "summary.json").read_text())
    assert stored["n_frames"] == summary.n_frames
    assert stored["n_parts"] == summary.n_parts >= 1
    assert stored["frames_sha256"] == summary.frames_sha256
    assert stored["video_path"] is None


def test_video_is_written_when_codec_is_available(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=True)
    if summary.video_path is not None:
        assert summary.video_path.exists()
        assert summary.video_path.stat().st_size > 0
```

`tests/test_cli.py`:

```python
import json
from pathlib import Path

import pytest

from lineguard.cli import main
from lineguard.data import scan_category, summarize

CONFIG = """
simulator:
  seed: 2
  duration_s: 1.0
  camera: {width: 320, height: 180, fps: 30.0}
  belt: {speed_px_s: 120.0, pitch_px: 120.0, carrier_size_px: 64, lane_y_px: 90.0}
"""


def test_gen_data_writes_requested_counts(tmp_path: Path) -> None:
    code = main(["gen-data", "--out", str(tmp_path), "--n-train", "4", "--n-test-good", "2",
                 "--n-test-per-defect", "1", "--size", "64"])
    assert code == 0
    counts = summarize(scan_category(tmp_path, "synthetic_disc"))
    assert counts["train/good"] == 4
    assert counts["test/good"] == 2


def test_gen_data_twice_reports_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["gen-data", "--out", str(tmp_path), "--n-train", "1", "--n-test-good", "1",
            "--n-test-per-defect", "1", "--size", "64"]
    assert main(args) == 0
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_simulate_is_reproducible(tmp_path: Path) -> None:
    config = tmp_path / "line.yaml"
    config.write_text(CONFIG)
    for name in ("a", "b"):
        code = main(["simulate", "--config", str(config), "--out", str(tmp_path / name),
                     "--no-video"])
        assert code == 0
    first = json.loads((tmp_path / "a" / "summary.json").read_text())
    second = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert first["frames_sha256"] == second["frames_sha256"]
    assert first["n_frames"] == 30
    assert (tmp_path / "a" / "gt.jsonl").read_bytes() == (tmp_path / "b" / "gt.jsonl").read_bytes()


def test_simulate_overrides(tmp_path: Path) -> None:
    config = tmp_path / "line.yaml"
    config.write_text(CONFIG)
    code = main(["simulate", "--config", str(config), "--out", str(tmp_path / "run"),
                 "--duration", "0.5", "--seed", "9", "--no-video"])
    assert code == 0
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["n_frames"] == 15
    assert summary["seed"] == 9


def test_simulate_missing_config_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["simulate", "--config", str(tmp_path / "none.yaml"), "--out", str(tmp_path)])
    assert code == 1
    assert "error:" in capsys.readouterr().err
```

### Step 2 — Run the tests and confirm they fail

```bash
uv run pytest tests/simulator/test_recorder.py tests/test_cli.py -v
```

Expected: `ModuleNotFoundError: No module named 'lineguard.simulator.recorder'`.

### Step 3 — Implement the recorder

Iterate the simulator once: update the SHA-256 with `frame.image.tobytes()`, write the
frame to the video writer when enabled, write the ground-truth line, and collect the set
of part ids and defective part ids. Serialise ground truth with
`json.dumps(obj, sort_keys=True, separators=(",", ":"))` after rounding floats with a
small recursive helper.

### Step 4 — Implement the subcommands

In `cli.py`, register `gen-data` and `simulate` on the subparsers object, each with
`set_defaults(handler=...)`. `main` calls the handler inside a `try` that maps
`FileNotFoundError`, `FileExistsError` and `pydantic.ValidationError` to
`print(f"error: {exc}", file=sys.stderr)` and return code 1. The existing behaviour for
no command (usage, return 2) and `--version` stays.

### Step 5 — Run the gate

```bash
uv run pytest -v
make check
```

Expected: every test passes, including `tests/test_smoke.py`; `make check` exits 0.

### Step 6 — Run it for real

```bash
uv run lineguard gen-data --out data/synthetic
uv run lineguard simulate --config configs/line.default.yaml --out artifacts/sim/run0 --duration 10
```

Expected: `data/synthetic/synthetic_disc/` holds 200 training images, 40 good test images
and 25 test images per defect type; `artifacts/sim/run0/` holds `gt.jsonl`, `summary.json`
and `video.mp4`. Open the video and check that it plays and shows the moving belt. Both
directories are gitignored.

### Step 7 — Commit

```bash
git add src/lineguard tests
git commit -m "feat(cli): add gen-data and simulate commands with run recorder"
```

## Acceptance criteria

- [ ] Two `simulate` runs with one seed produce byte-identical `gt.jsonl` and the same `frames_sha256`.
- [ ] `gen-data` writes the requested counts and refuses to overwrite.
- [ ] Errors are reported as `error: ...` with return code 1, without a traceback.
- [ ] The recorded video was opened and inspected.
- [ ] `make check` exits 0.
