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
        SimulatorConfig(
            belt=BeltConfig(carrier_size_px=64, carrier_frame_px=32, pitch_px=100.0),
            camera=CameraConfig(height=180),
        )


def test_models_are_immutable() -> None:
    config = LineConfig()
    with pytest.raises(ValidationError):
        config.simulator = SimulatorConfig(seed=1)  # type: ignore[misc]
