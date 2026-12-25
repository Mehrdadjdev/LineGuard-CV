"""Training and test scenes for the trained detector, rendered by the simulator.

Labels come from the simulator's ground truth. Domain randomisation varies what a real
station cannot promise to keep constant: belt, lane, lighting, focus, noise, and objects
that do not belong on the belt.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import BeltConfig, DriftConfig, SimulatorConfig
from lineguard.simulator import ConveyorSimulator, SyntheticPartProvider, apply_disturbance

_WORLDS = 48  # different belts and part sequences to draw frames from
_WORLD_FRAMES = 900


@dataclass(frozen=True)
class SceneConfig:
    """Upper limits of the randomisation; every image draws its own values."""

    gain: tuple[float, float] = (0.4, 1.3)
    max_blur: float = 3.0
    max_noise: float = 6.0
    max_distractors: int = 4
    vary_world: bool = True  # belt brightness, lane position, rotation, mirroring


@dataclass(frozen=True)
class Scene:
    image: NDArray[np.uint8]
    boxes: NDArray[np.float32]  # (N, 4) xyxy, carriers completely in view
    partial: NDArray[np.float32]  # (M, 4) xyxy, carriers cut by the border


def draw_distractors(
    image: NDArray[np.uint8],
    carriers: Iterable[NDArray[np.float32]],
    count: int,
    rng: np.random.Generator,
) -> NDArray[np.uint8]:
    """Put foreign objects on the belt. Carriers stay on top, but objects may touch them."""
    height, width = image.shape[:2]
    layer = image.copy()
    for _ in range(count):
        centre = (int(rng.integers(0, width)), int(rng.integers(height // 8, height * 7 // 8)))
        colour = tuple(int(c) for c in rng.integers(60, 256, 3))
        size = int(rng.integers(20, 160))
        kind = int(rng.integers(3))
        if kind == 0:  # sheet or label
            box = (centre, (2 * size, int(size * rng.uniform(0.5, 2.0))), rng.uniform(0, 90))
            cv2.fillPoly(layer, [cv2.boxPoints(box).astype(np.int32)], colour)
        elif kind == 1:  # loose round part
            cv2.circle(layer, centre, size, colour, -1, cv2.LINE_AA)
        else:  # tool or cable
            angle = rng.uniform(0, math.pi)
            end = (
                int(centre[0] + 3 * size * math.cos(angle)),
                int(centre[1] + 3 * size * math.sin(angle)),
            )
            cv2.line(layer, centre, end, colour, int(rng.integers(8, 40)), cv2.LINE_AA)
    for quad in carriers:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.rint(quad).astype(np.int32)], 255)
        layer[mask > 0] = image[mask > 0]
    return layer


@lru_cache(maxsize=4)
def _world(seed: int, world: int, varied: bool) -> ConveyorSimulator:
    rng = np.random.default_rng([seed, 11, world])
    belt = BeltConfig()
    if varied:
        belt = BeltConfig(
            lane_y_px=float(rng.uniform(200, 520)),
            pitch_px=float(rng.uniform(320, 640)),
            rot_jitter_deg=15.0,
            pos_jitter_px=30.0,
        )
    config = SimulatorConfig(
        seed=int(rng.integers(2**31)),
        duration_s=_WORLD_FRAMES / 30,
        belt=belt,
        drift=DriftConfig(noise_std=0.0),
    )
    return ConveyorSimulator(config, SyntheticPartProvider(config.seed, 0.3, 272))


def make_scene(seed: int, index: int, config: SceneConfig) -> Scene:
    """Scene ``index`` of a dataset; the same arguments give the same pixels."""
    rng = np.random.default_rng([seed, 12, index])
    # Neighbouring indices share a world, so that its parts are rendered once.
    world = (index // 16) % _WORLDS
    frame = _world(seed, world, config.vary_world).frame(int(rng.integers(_WORLD_FRAMES)))
    image = frame.image
    if config.vary_world:
        image = _vary_belt(image, [np.array(p.quad, np.float32) for p in frame.parts], rng)
    count = int(rng.integers(config.max_distractors + 1)) if config.max_distractors else 0
    if count:
        quads = [np.array(p.quad, np.float32) for p in frame.parts]
        image = draw_distractors(image, quads, count, rng)
    drift = DriftConfig(
        brightness_gain_end=float(rng.uniform(*config.gain)),
        blur_sigma_end=float(rng.uniform(0, config.max_blur)),
        noise_std=round(float(rng.uniform(0, config.max_noise))),
    )
    image = apply_disturbance(image, 1.0, drift, rng)
    boxes = np.array([p.bbox_xyxy for p in frame.parts], np.float32).reshape(-1, 4)
    visible = np.array([p.fully_visible for p in frame.parts], bool)
    if config.vary_world and rng.random() < 0.5:
        image = image[:, ::-1].copy()
        boxes[:, [0, 2]] = image.shape[1] - 1 - boxes[:, [2, 0]]
    return Scene(image, boxes[visible], boxes[~visible])


def _vary_belt(
    image: NDArray[np.uint8], carriers: list[NDArray[np.float32]], rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Change belt brightness and add stripes, leaving the carriers as they are."""
    height, width = image.shape[:2]
    stripes = np.sin(np.arange(width) * rng.uniform(0.01, 0.3) + rng.uniform(0, 6.3))
    change = rng.uniform(-20, 50) + rng.uniform(0, 15) * stripes
    varied = np.clip(image + change[None, :, None], 0, 255).astype(np.uint8)
    mask = np.zeros((height, width), np.uint8)
    for quad in carriers:
        cv2.fillPoly(mask, [np.rint(quad).astype(np.int32)], 255)
    varied[mask > 0] = image[mask > 0]
    return varied


def scenes(seed: int, count: int, config: SceneConfig, start: int = 0) -> Iterator[Scene]:
    for index in range(start, start + count):
        yield make_scene(seed, index, config)
