"""Camera view of the moving belt with exact ground truth for every carrier.

Coordinates: a carrier of size ``s`` centred at ``(cx, cy)`` covers ``cx - s/2`` to
``cx + s/2``; pixel ``i`` has its centre at coordinate ``i``.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import SimulatorConfig
from lineguard.simulator.disturbance import apply_disturbance, drift_level
from lineguard.simulator.parts import PartSample
from lineguard.simulator.providers import PartProvider

_BELT_GRAY = 45.0
_RAIL_GRAY = 80
_CARRIER_FRAME_GRAY = 215

# Independent random streams, each combined with the run seed.
_STREAM_BELT = 3
_STREAM_POSE = 7
_STREAM_SHAKE = 11
_STREAM_NOISE = 13


@dataclass(frozen=True)
class PartGT:
    """Ground truth of one carrier in one frame, in image coordinates."""

    part_id: int
    cx: float
    cy: float
    size: float
    angle_deg: float
    quad: tuple[tuple[float, float], ...]  # clockwise from top-left
    bbox_xyxy: tuple[float, float, float, float]  # bounds of quad, unclipped
    label: int  # 0 good, 1 defective
    defect_type: str
    source: str
    fully_visible: bool


@dataclass(frozen=True)
class Frame:
    """Simulator output. The pipeline must only ever see ``image`` and ``t_s``."""

    index: int
    t_s: float
    image: NDArray[np.uint8]
    parts: tuple[PartGT, ...]  # ordered by part_id


@dataclass(frozen=True)
class _Carrier:
    tile: NDArray[np.uint8]
    sample: PartSample


class ConveyorSimulator:
    """Deterministic frame source: the same configuration gives the same frames."""

    def __init__(self, config: SimulatorConfig, provider: PartProvider) -> None:
        self._config = config
        self._provider = provider
        self._strip = self._build_belt_strip()
        self._cache: dict[int, _Carrier] = {}

    def __len__(self) -> int:
        return self._config.n_frames

    def __iter__(self) -> Iterator[Frame]:
        self._cache.clear()
        for index in range(len(self)):
            yield self._render(index)

    def frame(self, index: int) -> Frame:
        """Frame ``index`` on its own, without rendering the ones before it."""
        return self._render(index)

    def render_background(self, t_s: float) -> NDArray[np.uint8]:
        """The empty belt at time ``t_s``, without camera shake or disturbances."""
        return self._background(t_s, 0.0, 0.0)

    # -- geometry -----------------------------------------------------------------

    def _pose(self, part_id: int, t_s: float) -> tuple[float, float, float]:
        belt = self._config.belt
        rng = np.random.default_rng([self._config.seed, _STREAM_POSE, part_id])
        offset = rng.uniform(-belt.pos_jitter_px, belt.pos_jitter_px)
        angle = rng.uniform(-belt.rot_jitter_deg, belt.rot_jitter_deg)
        cx = belt.speed_px_s * t_s - belt.carrier_size_px / 2 - part_id * belt.pitch_px
        return cx, belt.lane_y_px + offset, angle

    def _candidate_ids(self, t_s: float, dx: float) -> range:
        """Part ids whose carrier may touch the image; a superset, filtered later."""
        belt = self._config.belt
        reach = belt.carrier_size_px  # generous bound on half the diagonal
        leader = belt.speed_px_s * t_s - belt.carrier_size_px / 2 + dx
        first = math.floor((leader - self._config.camera.width - reach) / belt.pitch_px)
        last = math.ceil((leader + reach) / belt.pitch_px)
        return range(max(0, first), max(0, last + 1))

    def _ground_truth(self, part_id: int, t_s: float, dx: float, dy: float) -> PartGT | None:
        camera, size = self._config.camera, float(self._config.belt.carrier_size_px)
        cx, cy, angle = self._pose(part_id, t_s)
        cx, cy = cx + dx, cy + dy
        rad, half = math.radians(angle), size / 2
        cos, sin = math.cos(rad), math.sin(rad)
        quad = tuple(
            (cx + cos * x - sin * y, cy + sin * x + cos * y)
            for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))
        )
        xs, ys = [x for x, _ in quad], [y for _, y in quad]
        bbox = (min(xs), min(ys), max(xs), max(ys))
        right, bottom = camera.width - 1, camera.height - 1
        if bbox[2] < 0 or bbox[0] > right or bbox[3] < 0 or bbox[1] > bottom:
            return None
        sample = self._carrier(part_id).sample
        return PartGT(
            part_id=part_id,
            cx=cx,
            cy=cy,
            size=size,
            angle_deg=angle,
            quad=quad,
            bbox_xyxy=bbox,
            label=int(sample.defect_type != "good"),
            defect_type=sample.defect_type,
            source=sample.source,
            fully_visible=bbox[0] >= 0 and bbox[1] >= 0 and bbox[2] <= right and bbox[3] <= bottom,
        )

    # -- rendering ----------------------------------------------------------------

    def _build_belt_strip(self) -> NDArray[np.uint8]:
        camera = self._config.camera
        rng = np.random.default_rng([self._config.seed, _STREAM_BELT])
        noise = rng.normal(_BELT_GRAY, 6.0, (camera.height, camera.width)).astype(np.float32)
        # Blur three copies and keep the middle one, so the strip tiles without a seam.
        tiled = cv2.GaussianBlur(np.hstack([noise, noise, noise]), (0, 0), 1.2)
        strip = tiled[:, camera.width : 2 * camera.width]
        gray = np.clip(np.rint(strip), 0, 255).astype(np.uint8)
        rail = max(1, round(0.06 * camera.height))
        gray[:rail] = _RAIL_GRAY
        gray[-rail:] = _RAIL_GRAY
        return np.repeat(gray[:, :, None], 3, axis=2)

    def _background(self, t_s: float, dx: float, dy: float) -> NDArray[np.uint8]:
        shift = round(self._config.belt.speed_px_s * t_s + dx) % self._config.camera.width
        # The rails are uniform along the belt, so rolling them with the strip is harmless.
        image = np.roll(self._strip, shift, axis=1)
        return np.roll(image, round(dy), axis=0) if round(dy) != 0 else image

    def _carrier(self, part_id: int) -> _Carrier:
        carrier = self._cache.get(part_id)
        if carrier is None:
            belt = self._config.belt
            sample = self._provider.get(part_id)
            inner = belt.carrier_size_px - 2 * belt.carrier_frame_px
            image = sample.image
            if image.shape[:2] != (inner, inner):
                resized = cv2.resize(image, (inner, inner), interpolation=cv2.INTER_AREA)
                image = resized.astype(np.uint8)
            tile = np.full(
                (belt.carrier_size_px, belt.carrier_size_px, 3), _CARRIER_FRAME_GRAY, np.uint8
            )
            frame = belt.carrier_frame_px
            tile[frame : frame + inner, frame : frame + inner] = image
            carrier = _Carrier(tile, sample)
            self._cache[part_id] = carrier
        return carrier

    def _composite(self, canvas: NDArray[np.uint8], part: PartGT) -> None:
        """Draw one carrier into ``canvas``, touching only its bounding box."""
        height, width = canvas.shape[:2]
        x0, y0 = (
            max(0, math.floor(part.bbox_xyxy[0]) - 1),
            max(0, math.floor(part.bbox_xyxy[1]) - 1),
        )
        x1 = min(width, math.ceil(part.bbox_xyxy[2]) + 2)
        y1 = min(height, math.ceil(part.bbox_xyxy[3]) + 2)
        if x0 >= x1 or y0 >= y1:
            return
        tile = self._carrier(part.part_id).tile
        centre = (tile.shape[0] - 1) / 2
        rad = math.radians(part.angle_deg)
        cos, sin = math.cos(rad), math.sin(rad)
        matrix = np.array(
            [
                [cos, -sin, part.cx - x0 - cos * centre + sin * centre],
                [sin, cos, part.cy - y0 - sin * centre - cos * centre],
            ],
            dtype=np.float64,
        )
        target = (x1 - x0, y1 - y0)
        solid = np.full(tile.shape[:2], 255, np.uint8)
        # Replicated borders keep the frame colour pure; alpha alone fades the edge.
        warped = cv2.warpAffine(
            tile, matrix, target, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        alpha = cv2.warpAffine(
            solid, matrix, target, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        weight = (alpha.astype(np.float32) / 255.0)[:, :, None]
        roi = canvas[y0:y1, x0:x1]
        blended = roi * (1.0 - weight) + warped * weight
        canvas[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

    def _render(self, index: int) -> Frame:
        t_s = index / self._config.camera.fps
        dx = dy = 0.0
        if self._config.camera.jitter_px > 0:
            rng = np.random.default_rng([self._config.seed, _STREAM_SHAKE, index])
            dx, dy = (float(v) for v in rng.normal(0.0, self._config.camera.jitter_px, 2))
        image = self._background(t_s, dx, dy)
        parts = []
        for part_id in self._candidate_ids(t_s, dx):
            part = self._ground_truth(part_id, t_s, dx, dy)
            if part is not None:
                self._composite(image, part)
                parts.append(part)
        visible = {part.part_id for part in parts}
        for part_id in [k for k in self._cache if k not in visible]:
            del self._cache[part_id]
        drift = self._config.drift
        image = apply_disturbance(
            image,
            drift_level(t_s, drift.start_s, drift.ramp_s),
            drift,
            np.random.default_rng([self._config.seed, _STREAM_NOISE, index]),
        )
        return Frame(index, t_s, image, tuple(parts))
