import hashlib

import numpy as np
import pytest

from lineguard.config import BeltConfig, CameraConfig, DriftConfig, SimulatorConfig
from lineguard.simulator.providers import SyntheticPartProvider
from lineguard.simulator.scene import ConveyorSimulator, Frame


def small_config(seed: int = 0, **belt: float) -> SimulatorConfig:
    belt_values = {
        "speed_px_s": 120.0,
        "pitch_px": 120.0,
        "carrier_size_px": 64,
        "lane_y_px": 90.0,
        "pos_jitter_px": 2.0,
        "rot_jitter_deg": 3.0,
    }
    belt_values.update(belt)
    return SimulatorConfig(
        seed=seed,
        duration_s=4.0,
        camera=CameraConfig(width=320, height=180, fps=30.0),
        belt=BeltConfig(**belt_values),
        drift=DriftConfig(noise_std=0.0),
    )


def run(config: SimulatorConfig) -> list[Frame]:
    provider = SyntheticPartProvider(config.seed, config.defects.rate, config.belt.carrier_size_px)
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
            allowed[max(0, int(y0) - 2) : int(y1) + 3, max(0, int(x0) - 2) : int(x1) + 3] = True
            cx, cy = round(part.cx), round(part.cy)
            if 4 <= cx < 316 and 4 <= cy < 176:
                assert changed[cy - 4 : cy + 5, cx - 4 : cx + 5].any()
        assert not (changed & ~allowed).any()


def test_carrier_has_a_light_frame() -> None:
    frames = run(small_config(rot_jitter_deg=0.0, pos_jitter_px=0.0))
    checked = 0
    for frame in frames:
        for p in frame.parts:
            if p.fully_visible:
                x = round(p.cx - p.size / 2) + 3
                assert frame.image[round(p.cy), x].min() >= 180
                checked += 1
    assert checked > 0


def test_fully_visible_flag() -> None:
    frames = run(small_config(rot_jitter_deg=0.0, pos_jitter_px=0.0))
    for frame in frames:
        for p in frame.parts:
            inside = p.bbox_xyxy[0] >= 0 and p.bbox_xyxy[2] <= 319
            assert p.fully_visible == inside
