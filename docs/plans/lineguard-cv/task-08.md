# Task 08 — Milestone M1 exit: acceptance tests, coverage gate, hand-over

> Status: [PENDING]
> SP: 2 U / 1 A
> Milestone: M1 · Requirements: NFR-04, NFR-06, NFR-09

## Goal

Prove that M1 meets its acceptance criteria from the design doc, lock the coverage gate
into the build, and leave the repository ready for M2.

## Files involved

**Created:**
- `tests/acceptance/__init__.py` (empty)
- `tests/acceptance/test_m1.py`
- `tests/conftest.py` (blocks non-loopback sockets, NFR-08)
- `tests/test_network_guard.py`

**Modified:**
- `Makefile` (coverage threshold)
- `JOURNAL.md`, `README.md` (roadmap row M1), `docs/plans/lineguard-cv/overview.md` (statuses)

## Steps

### Step 1 — Write the acceptance tests

One test per M1 acceptance criterion in section 8 of the design doc. These run at the
reference resolution, so they carry the `slow` marker and are run explicitly.

`tests/acceptance/test_m1.py`:

```python
"""Acceptance tests for milestone M1 (design doc, section 8)."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.cli import main
from lineguard.config import DriftConfig, LineConfig
from lineguard.data import scan_category, summarize
from lineguard.simulator.disturbance import apply_disturbance
from lineguard.simulator.parts import DEFECT_TYPES
from lineguard.simulator.providers import SyntheticPartProvider
from lineguard.simulator.scene import ConveyorSimulator

pytestmark = pytest.mark.slow


def reference_frame() -> np.ndarray:
    config = LineConfig().simulator.model_copy(
        update={"duration_s": 2.0, "drift": DriftConfig(noise_std=0.0)}
    )
    provider = SyntheticPartProvider(config.seed, 0.0, config.belt.carrier_size_px)
    return list(ConveyorSimulator(config, provider))[-1].image


def test_ac1_gen_data_counts(tmp_path: Path) -> None:
    assert main(["gen-data", "--out", str(tmp_path)]) == 0
    counts = summarize(scan_category(tmp_path, "synthetic_disc"))
    assert counts["train/good"] == 200
    assert counts["test/good"] == 40
    assert all(counts[f"test/{d}"] == 25 for d in DEFECT_TYPES)


def test_ac2_simulate_is_reproducible_at_reference_resolution(tmp_path: Path) -> None:
    for name in ("a", "b"):
        assert main(["simulate", "--config", "configs/line.default.yaml", "--out",
                     str(tmp_path / name), "--duration", "5", "--no-video"]) == 0
    first = json.loads((tmp_path / "a" / "summary.json").read_text())
    second = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert first["frames_sha256"] == second["frames_sha256"]
    assert (tmp_path / "a" / "gt.jsonl").read_bytes() == (tmp_path / "b" / "gt.jsonl").read_bytes()


def test_ac3_defect_rate_over_1000_parts() -> None:
    rate = LineConfig().simulator.defects.rate
    provider = SyntheticPartProvider(seed=0, defect_rate=rate, size=288)
    defective = sum(provider.defect_type_of(i) != "good" for i in range(1000))
    sigma = (1000 * rate * (1 - rate)) ** 0.5
    assert abs(defective - 1000 * rate) <= 3 * sigma


def test_ac4_brightness_drift_on_a_rendered_frame() -> None:
    frame = reference_frame()
    config = DriftConfig(brightness_gain_end=0.6, noise_std=0.0)
    out = apply_disturbance(frame, 1.0, config, np.random.default_rng(0))
    assert out.mean() == pytest.approx(0.6 * frame.mean(), rel=0.02)


def test_ac5_blur_drift_on_a_rendered_frame() -> None:
    frame = reference_frame()
    config = DriftConfig(blur_sigma_end=3.0, noise_std=0.0)
    out = apply_disturbance(frame, 1.0, config, np.random.default_rng(0))

    def sharpness(img: np.ndarray) -> float:
        return float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())

    assert sharpness(out) < 0.5 * sharpness(frame)
```

The sixth criterion (network guard and coverage) is covered by steps 3 and 4.

### Step 2 — Run the acceptance tests

```bash
uv run pytest tests/acceptance/test_m1.py -m slow -v
```

Expected: `5 passed`. A failure here is a defect in tasks 03 to 07; fix it there, with a
unit test that reproduces it, and do not relax the acceptance test.

### Step 3 — Block network access in tests (NFR-08)

`tests/conftest.py`:

```python
import socket
from collections.abc import Iterator
from typing import Any

import pytest

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def block_external_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if isinstance(host, str) and host not in _LOOPBACK:
            raise RuntimeError(f"network access blocked in tests: {host}")
        real_connect(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    yield
```

`tests/test_network_guard.py`:

```python
import socket

import pytest


def test_external_connections_are_blocked() -> None:
    with socket.socket() as sock, pytest.raises(RuntimeError, match="network access blocked"):
        sock.connect(("192.0.2.1", 80))
```

`192.0.2.1` is a documentation address (RFC 5737); the guard raises before any packet is sent.

### Step 4 — Enforce coverage

Change the `test` target in the `Makefile`:

```make
test:
	uv run pytest --cov=lineguard --cov-report=term-missing --cov-fail-under=85
```

Run `make check`. If coverage is below 85%, read the `term-missing` output and add unit
tests for the uncovered branches (typically error paths in the CLI and the recorder's
video fallback).

### Step 5 — Full verification

```bash
make check
uv run pytest tests/acceptance/test_m1.py -m slow -v
uv run lineguard simulate --config configs/line.default.yaml --out artifacts/sim/m1-exit --duration 10
```

Record the three command outputs (pass counts, coverage percentage, the summary line and
`frames_sha256`) in the journal entry.

### Step 6 — Hand-over

- `JOURNAL.md`: update "Current state" (active milestone M2, next step "write M2 task
  files after the library spike") and add the log entry with the evidence from step 5.
- `README.md`: set the M1 roadmap row to "Done" and add a "Quick start" section with the
  three commands a new user runs: `make setup`, `uv run lineguard gen-data --out data/synthetic`,
  `uv run lineguard simulate --config configs/line.default.yaml --out artifacts/sim/run0`.
- `docs/plans/lineguard-cv/overview.md`: set tasks 01 to 08 to `[DONE]` and M1 to done.

### Step 7 — Commit

```bash
git add tests/acceptance tests/conftest.py tests/test_network_guard.py Makefile JOURNAL.md README.md docs/plans/lineguard-cv/overview.md
git commit -m "test: add M1 acceptance tests and coverage gate"
```

### Step 8 — Close the milestone

Report the evidence in the journal. M2 starts with a spike and with writing its task
files, not with code.

## Acceptance criteria

- [ ] All five acceptance tests pass.
- [ ] `make check` exits 0 with coverage of at least 85%.
- [ ] CI is green on the commit that closes M1.
- [ ] Journal, README roadmap and plan overview reflect the finished milestone.
