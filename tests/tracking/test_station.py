from dataclasses import replace

import cv2
import numpy as np
import pytest

from lineguard.config import (
    BeltConfig,
    CropConfig,
    DriftConfig,
    SimulatorConfig,
    TrackerConfig,
    VisionConfig,
)
from lineguard.detection import ClassicalDetector, Detection
from lineguard.simulator import ConveyorSimulator, SyntheticPartProvider
from lineguard.tracking import Cropper, CropStation, Tracker, Trigger, image_quality

DT = 1 / 30


def detection(cx: float) -> Detection:
    quad = ((cx - 144, 216.0), (cx + 144, 216.0), (cx + 144, 504.0), (cx - 144, 504.0))
    return Detection((cx - 144, 216.0, cx + 144, 504.0), 1.0, quad=quad)


def test_trigger_fires_exactly_once_and_ids_count_up() -> None:
    tracker, trigger = Tracker(TrackerConfig()), Trigger(640.0)
    fired = []
    for i in range(80):
        cx = 200 + 16.0 * i
        boxes = [detection(c) for c in (cx, cx - 480) if 150 < c < 1130]
        fired += [(part_id, i) for part_id, _ in trigger.update(tracker.update(boxes, i * DT))]
    assert [part_id for part_id, _ in fired] == [0, 1]
    assert fired[0][1] == pytest.approx((640 - 200) / 16, abs=1)
    assert fired[1][1] == pytest.approx((640 - 200 + 480) / 16, abs=1)


def test_trigger_waits_for_a_detection_when_the_crossing_frame_has_none() -> None:
    tracker, trigger = Tracker(TrackerConfig(max_age=5)), Trigger(640.0)
    fired = []
    for i in range(60):
        cx = 200 + 16.0 * i
        boxes = [] if 26 <= i <= 28 else [detection(cx)]
        fired += [(i, t) for _, t in trigger.update(tracker.update(boxes, i * DT))]
    assert [i for i, _ in fired] == [29]
    assert fired[0][1].detection is not None


def test_trigger_waits_until_the_corners_are_known() -> None:
    tracker, trigger = Tracker(TrackerConfig()), Trigger(640.0)
    fired = []
    for i in range(60):
        found = detection(200 + 16.0 * i)
        if 26 <= i <= 29:
            found = replace(found, quad=None)
        fired += [(i, k) for k, _ in trigger.update(tracker.update([found], i * DT))]
    assert fired == [(30, 0)]


def test_part_without_corners_is_counted_as_lost() -> None:
    tracker, trigger = Tracker(TrackerConfig()), Trigger(640.0)
    for i in range(80):
        cx = 200 + 16.0 * i
        boxes = [replace(detection(cx), quad=None)] if cx < 1130 else []
        assert trigger.update(tracker.update(boxes, i * DT)) == []
    assert trigger.lost_count == 1


def test_part_first_seen_after_the_line_never_fires() -> None:
    tracker, trigger = Tracker(TrackerConfig()), Trigger(640.0)
    for i in range(20):
        assert trigger.update(tracker.update([detection(700 + 16.0 * i)], i * DT)) == []


def test_crop_recovers_the_original_part_image() -> None:
    config = SimulatorConfig(duration_s=3.0, drift=DriftConfig(noise_std=0.0))
    provider = SyntheticPartProvider(0, 0.5, 272)
    station = CropStation(VisionConfig(), ClassicalDetector(VisionConfig().detector))
    crops = [
        c for f in ConveyorSimulator(config, provider) for c in station.process(f.image, f.t_s)
    ]
    assert [c.part_id for c in crops] == [0, 1]
    for crop in crops:
        assert crop.image.shape == (256, 256, 3)
        original = cv2.resize(
            provider.get(crop.part_id).image, (256, 256), interpolation=cv2.INTER_AREA
        )
        inner = (slice(8, -8), slice(8, -8))
        difference = np.abs(crop.image[inner].astype(int) - original[inner].astype(int))
        assert difference.mean() < 4.0
    assert crops[0].t_trigger_s == pytest.approx((640 + 144) / 480, abs=1 / 30)


def test_cropper_removes_the_carrier_frame() -> None:
    image = np.zeros((400, 400, 3), np.uint8)
    cv2.rectangle(image, (50, 50), (337, 337), (215, 215, 215), 8)
    quad = ((49.5, 49.5), (337.5, 49.5), (337.5, 337.5), (49.5, 337.5))
    crop = Cropper(CropConfig(frame_ratio=16 / 288)).crop(image, quad)
    assert crop[4:-4, 4:-4].max() == 0


def test_quality_reacts_to_light_and_focus() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(60, 200, (256, 256, 3)).astype(np.uint8)
    base = image_quality(image)
    dark = image_quality((image * 0.5).astype(np.uint8))
    soft = image_quality(cv2.GaussianBlur(image, (0, 0), 2.0).astype(np.uint8))
    assert dark.brightness == pytest.approx(0.5 * base.brightness, rel=0.02)
    assert soft.brightness == pytest.approx(base.brightness, rel=0.02)
    assert soft.sharpness < 0.2 * base.sharpness


def test_clipped_detection_at_the_border_does_not_create_extra_parts() -> None:
    config = SimulatorConfig(duration_s=6.0, belt=BeltConfig(rot_jitter_deg=8.0))
    station = CropStation(VisionConfig(), ClassicalDetector(VisionConfig().detector))
    simulator = ConveyorSimulator(config, SyntheticPartProvider(1, 0.0, 272))
    ids = [c.part_id for f in simulator for c in station.process(f.image, f.t_s)]
    assert ids == [0, 1, 2, 3, 4]


def test_only_tracks_that_end_before_the_line_count_as_lost() -> None:
    config = SimulatorConfig(duration_s=5.0)
    simulator = ConveyorSimulator(config, SyntheticPartProvider(1, 0.0, 272))
    classical = ClassicalDetector(VisionConfig().detector)

    class Blind:
        """Loses part 1 for good at x = 400, before the line at 640."""

        def __init__(self) -> None:
            self.index = -1

        def detect(self, image: np.ndarray) -> list[Detection]:
            self.index += 1
            x = 16 * self.index - 144 - 480
            found = classical.detect(image)
            if x < 400:
                return found
            return [d for d in found if abs(sum(d.bbox_xyxy[::2]) / 2 - x) > 100]

    healthy, blind = CropStation(VisionConfig(), classical), CropStation(VisionConfig(), Blind())
    for frame in simulator:
        healthy.process(frame.image, frame.t_s)
        blind.process(frame.image, frame.t_s)
    assert healthy.lost_tracks == 0
    assert blind.lost_tracks == 1
