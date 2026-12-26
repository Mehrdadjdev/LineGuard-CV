from pathlib import Path

import pytest

from lineguard.config import (
    BeltConfig,
    DriftConfig,
    LineConfig,
    SimulatorConfig,
    load_config,
    scale_camera,
)


def test_scale_one_changes_nothing() -> None:
    assert scale_camera(LineConfig(), 1.0) == LineConfig()


def test_every_length_in_pixels_grows_and_nothing_else() -> None:
    base = LineConfig(simulator=SimulatorConfig(drift=DriftConfig(blur_sigma_end=1.5)))
    line = scale_camera(base, 2.0)
    camera, belt = line.simulator.camera, line.simulator.belt
    assert (camera.width, camera.height, camera.fps) == (2560, 1440, 30.0)
    assert (belt.speed_px_s, belt.pitch_px, belt.lane_y_px) == (960.0, 960.0, 720.0)
    assert (belt.carrier_size_px, belt.carrier_frame_px, belt.pos_jitter_px) == (576, 16, 8.0)
    assert belt.rot_jitter_deg == base.simulator.belt.rot_jitter_deg
    assert line.simulator.drift.blur_sigma_end == 3.0  # the same lens error covers more pixels
    assert line.simulator.drift.noise_std == base.simulator.drift.noise_std  # per pixel
    assert line.vision.detector.carrier_size_px == 576.0
    assert line.vision.trigger_x_px == 1280.0
    assert line.vision.crop.size_px == 512
    assert line.vision.crop.frame_ratio == base.vision.crop.frame_ratio
    assert (line.pipeline, line.plc, line.monitoring) == (base.pipeline, base.plc, base.monitoring)


def test_scale_must_give_whole_pixels() -> None:
    odd = LineConfig(simulator=SimulatorConfig(belt=BeltConfig(carrier_frame_px=7)))
    with pytest.raises(ValueError, match="carrier_frame_px"):
        scale_camera(odd, 1.5)
    with pytest.raises(ValueError, match="positive"):
        scale_camera(LineConfig(), 0.0)


def test_shipped_high_resolution_line_is_the_default_line_at_twice_the_scale() -> None:
    assert load_config(Path("configs/line.camera2x.yaml")) == scale_camera(LineConfig(), 2.0)
