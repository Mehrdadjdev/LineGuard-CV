import numpy as np
import pytest

from lineguard.config import BeltConfig, DetectorConfig, DriftConfig, SimulatorConfig
from lineguard.detection import ClassicalDetector, Detection, order_quad, quad_angle_deg
from lineguard.simulator import ConveyorSimulator, Frame, SyntheticPartProvider
from tests.geometry import quad_iou


def frames(drift: DriftConfig, rot_deg: float = 3.0, step: int = 10) -> list[Frame]:
    config = SimulatorConfig(duration_s=3.0, drift=drift, belt=BeltConfig(rot_jitter_deg=rot_deg))
    simulator = ConveyorSimulator(config, SyntheticPartProvider(0, 0.3, 272))
    return [f for f in simulator if f.index % step == 0]


SCENARIOS = {
    "nominal": DriftConfig(),
    "full_drift": DriftConfig(ramp_s=0.01, brightness_gain_end=0.6, blur_sigma_end=3.0),
}


@pytest.mark.parametrize("name", SCENARIOS)
def test_every_fully_visible_carrier_is_found_once(name: str) -> None:
    detector = ClassicalDetector(DetectorConfig())
    checked = 0
    for frame in frames(SCENARIOS[name]):
        detections = detector.detect(frame.image)
        visible = [p for p in frame.parts if p.fully_visible]
        for part in visible:
            ious = [quad_iou(d.quad, part.quad) for d in detections if d.quad is not None]
            assert sum(iou > 0.9 for iou in ious) == 1
            checked += 1
        assert len(detections) <= len(frame.parts)
    assert checked >= 8


def test_corner_order_matches_ground_truth_for_both_rotation_signs() -> None:
    detector = ClassicalDetector(DetectorConfig())
    signs = set()
    for frame in frames(DriftConfig(), rot_deg=10.0):
        for part in (p for p in frame.parts if p.fully_visible):
            best = max(detector.detect(frame.image), key=lambda d: quad_iou(d.quad, part.quad))
            assert best.quad is not None
            assert np.allclose(best.quad, part.quad, atol=2.0)
            assert quad_angle_deg(best.quad) == pytest.approx(part.angle_deg, abs=0.5)
            signs.add(part.angle_deg > 0)
    assert signs == {True, False}


def test_empty_belt_gives_no_detections() -> None:
    config = SimulatorConfig()
    simulator = ConveyorSimulator(config, SyntheticPartProvider(0, 0.0, 272))
    assert ClassicalDetector(DetectorConfig()).detect(simulator.render_background(0.0)) == []


def test_carrier_of_wrong_size_is_ignored() -> None:
    frame = next(f for f in frames(DriftConfig()) if any(p.fully_visible for p in f.parts))
    assert ClassicalDetector(DetectorConfig(carrier_size_px=200.0)).detect(frame.image) == []


@pytest.mark.parametrize("angle", [-40.0, -3.0, 0.0, 5.0, 44.0])
@pytest.mark.parametrize("roll", [0, 1, 2, 3])
def test_order_quad_undoes_any_starting_corner(angle: float, roll: int) -> None:
    rad = np.radians(angle)
    rotation = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ rotation.T * 50 + 200
    for points in (np.roll(corners, roll, axis=0), np.roll(corners, roll, axis=0)[::-1]):
        ordered = order_quad(points)
        assert np.allclose(ordered, corners)
        assert quad_angle_deg(ordered) == pytest.approx(angle)


def test_detection_defaults() -> None:
    detection = Detection(bbox_xyxy=(0.0, 0.0, 1.0, 1.0), score=1.0)
    assert detection.class_id == 0
    assert detection.quad is None
