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
        assert (
            main(
                [
                    "simulate",
                    "--config",
                    "configs/line.default.yaml",
                    "--out",
                    str(tmp_path / name),
                    "--duration",
                    "5",
                    "--no-video",
                ]
            )
            == 0
        )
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
