"""Procedural metal part on a carrier plate, with optional injected defects.

A part is a pure function of ``(seed, size, defect)``. The good part and the defect use
separate random streams, so a defective part equals the good part of the same seed plus
the defect.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

FloatImage = NDArray[np.float32]
ByteImage = NDArray[np.uint8]

_BOLT_COUNT = 6
_SHIFT = 4  # sub-pixel bits for OpenCV drawing functions


@dataclass(frozen=True)
class PartSample:
    """One part image with its ground truth."""

    image: ByteImage  # (size, size, 3), BGR
    mask: ByteImage  # (size, size), 0 or 255; all zero for a good part
    defect_type: str  # "good" or one of DEFECT_TYPES
    source: str


@dataclass(frozen=True)
class _Geometry:
    size: int
    cx: float
    cy: float
    outer_r: float
    bore_r: float
    bolt_r: float
    bolt_centres: tuple[tuple[float, float], ...]


def _disc(size: int, cx: float, cy: float, radius: float) -> FloatImage:
    """Anti-aliased filled disc as a coverage map in [0, 1]."""
    canvas = np.zeros((size, size), np.uint8)
    scale = 1 << _SHIFT
    centre = (round(cx * scale), round(cy * scale))
    cv2.circle(canvas, centre, round(radius * scale), 255, cv2.FILLED, cv2.LINE_AA, _SHIFT)
    coverage: FloatImage = canvas.astype(np.float32) / np.float32(255.0)
    return coverage


def _blend(image: FloatImage, coverage: FloatImage, value: FloatImage | float) -> FloatImage:
    blended: FloatImage = (image * (1.0 - coverage) + coverage * value).astype(np.float32)
    return blended


def _render_good(seed: int, size: int) -> tuple[FloatImage, FloatImage, _Geometry]:
    """Return the good part, the bare disc surface without holes, and the geometry."""
    rng = np.random.default_rng([seed, 0])

    plate = np.full((size, size), rng.uniform(95.0, 115.0), np.float32)
    plate += cv2.GaussianBlur(rng.normal(0.0, 3.0, (size, size)).astype(np.float32), (0, 0), 1.0)
    border = max(1, round(0.02 * size))
    edge = np.ones((size, size), dtype=bool)
    edge[border:-border, border:-border] = False
    plate[edge] -= 25.0

    cx = size / 2 + rng.uniform(-0.01, 0.01) * size
    cy = size / 2 + rng.uniform(-0.01, 0.01) * size
    outer_r = 0.38 * size * rng.uniform(0.98, 1.02)
    level = rng.uniform(165.0, 190.0)
    phase = rng.uniform(0.0, np.pi)
    rotation = rng.uniform(0.0, 2 * np.pi)

    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    theta = np.arctan2(ys - cy, xs - cx)
    surface = (level + 8.0 * np.cos(2 * (theta - phase))).astype(np.float32)
    surface += rng.normal(0.0, 4.0, (size, size)).astype(np.float32)

    angles = rotation + np.arange(_BOLT_COUNT) * 2 * np.pi / _BOLT_COUNT
    centres = tuple(
        (float(cx + 0.26 * size * np.cos(a)), float(cy + 0.26 * size * np.sin(a))) for a in angles
    )
    geometry = _Geometry(size, cx, cy, outer_r, 0.12 * size, 0.035 * size, centres)

    image = _blend(plate, _disc(size, cx, cy, outer_r), surface)
    image = _blend(image, _disc(size, cx, cy, geometry.bore_r), 30.0)
    for bx, by in centres:
        image = _blend(image, _disc(size, bx, by, geometry.bolt_r), 35.0)
    return (
        cv2.GaussianBlur(image, (0, 0), 0.6).astype(np.float32),
        cv2.GaussianBlur(surface, (0, 0), 0.6).astype(np.float32),
        geometry,
    )


def _point_on_metal(
    geometry: _Geometry, rng: np.random.Generator, margin: float
) -> tuple[float, float]:
    """Random point on the ring, ``margin`` pixels clear of the edges and the bolt holes."""
    low, high = geometry.bore_r + margin, geometry.outer_r - margin
    clearance = geometry.bolt_r + margin
    x, y = geometry.cx, geometry.cy
    for _ in range(100):
        radius, angle = rng.uniform(low, high), rng.uniform(0.0, 2 * np.pi)
        x, y = geometry.cx + radius * np.cos(angle), geometry.cy + radius * np.sin(angle)
        if all(np.hypot(x - bx, y - by) >= clearance for bx, by in geometry.bolt_centres):
            break
    return float(x), float(y)


def _soften(delta: FloatImage, sigma: float, mask: ByteImage) -> FloatImage:
    """Blur the edge of a defect but keep every change within 3 px of its mask."""
    limit = cv2.dilate(mask, np.ones((7, 7), np.uint8)) > 0
    softened = cv2.GaussianBlur(delta, (0, 0), sigma)
    return np.where(limit, softened, 0.0).astype(np.float32)


def _scratch(
    good: FloatImage, surface: FloatImage, geometry: _Geometry, rng: np.random.Generator
) -> tuple[FloatImage, ByteImage]:
    size = geometry.size
    length = rng.uniform(0.15, 0.35) * size
    start_x, start_y = _point_on_metal(geometry, rng, 0.03 * size)
    # Head towards the far side of the ring, tangentially, so the scratch stays on metal.
    radial = np.arctan2(start_y - geometry.cy, start_x - geometry.cx)
    heading = radial + np.pi / 2 + rng.uniform(-0.3, 0.3)
    points = [(start_x, start_y)]
    for bend in (0.0, rng.uniform(0.1, 0.5)):
        x, y = points[-1]
        points.append(
            (
                x + length / 2 * np.cos(heading + bend),
                y + length / 2 * np.sin(heading + bend),
            )
        )
    line = np.round(np.array(points)).astype(np.int32).reshape(-1, 1, 2)
    delta = np.zeros_like(good)
    cv2.polylines(delta, [line], False, 45.0, 2)
    mask = np.zeros(good.shape, np.uint8)
    cv2.polylines(mask, [line], False, 255, 4)
    return delta, mask


def _dent(
    good: FloatImage, surface: FloatImage, geometry: _Geometry, rng: np.random.Generator
) -> tuple[FloatImage, ByteImage]:
    size = geometry.size
    axes = (max(2, round(rng.uniform(0.03, 0.06) * size)), max(2, round(0.03 * size)))
    x, y = _point_on_metal(geometry, rng, 0.06 * size)
    centre, angle = (round(x), round(y)), rng.uniform(0.0, 180.0)
    mask = np.zeros(good.shape, np.uint8)
    cv2.ellipse(mask, centre, axes, angle, 0, 360, 255, cv2.FILLED)
    delta = np.where(mask > 0, -50.0, 0.0).astype(np.float32)
    return _soften(delta, 1.5, mask), mask


def _stain(
    good: FloatImage, surface: FloatImage, geometry: _Geometry, rng: np.random.Generator
) -> tuple[FloatImage, ByteImage]:
    size = geometry.size
    x, y = _point_on_metal(geometry, rng, 0.07 * size)
    mask = np.zeros(good.shape, np.uint8)
    for _ in range(3):
        offset = rng.uniform(-0.03, 0.03, 2) * size
        radius = max(2, round(rng.uniform(0.03, 0.05) * size))
        cv2.circle(mask, (round(x + offset[0]), round(y + offset[1])), radius, 255, cv2.FILLED)
    delta = np.where(mask > 0, -28.0, 0.0).astype(np.float32)
    return _soften(delta, 2.0, mask), mask


def _missing_hole(
    good: FloatImage, surface: FloatImage, geometry: _Geometry, rng: np.random.Generator
) -> tuple[FloatImage, ByteImage]:
    bx, by = geometry.bolt_centres[int(rng.integers(len(geometry.bolt_centres)))]
    mask = np.zeros(good.shape, np.uint8)
    cv2.circle(mask, (round(bx), round(by)), round(geometry.bolt_r + 2), 255, cv2.FILLED)
    return np.where(mask > 0, surface - good, 0.0).astype(np.float32), mask


_DefectFn = Callable[
    [FloatImage, FloatImage, _Geometry, np.random.Generator], tuple[FloatImage, ByteImage]
]
_DEFECTS: dict[str, _DefectFn] = {
    "scratch": _scratch,
    "dent": _dent,
    "stain": _stain,
    "missing_hole": _missing_hole,
}
DEFECT_TYPES: tuple[str, ...] = tuple(_DEFECTS)


def _to_bgr(gray: FloatImage) -> ByteImage:
    byte = np.clip(np.rint(gray), 0, 255).astype(np.uint8)
    return np.repeat(byte[:, :, None], 3, axis=2)


def render_part(seed: int, size: int = 288, defect: str | None = None) -> PartSample:
    """Render one part. ``defect`` is None for a good part or one of ``DEFECT_TYPES``."""
    if defect is not None and defect not in _DEFECTS:
        raise ValueError(f"unknown defect {defect!r}; expected one of {DEFECT_TYPES}")
    good, surface, geometry = _render_good(seed, size)
    source = f"synthetic:{seed}"
    if defect is None:
        return PartSample(_to_bgr(good), np.zeros((size, size), np.uint8), "good", source)
    delta, mask = _DEFECTS[defect](good, surface, geometry, np.random.default_rng([seed, 1]))
    return PartSample(_to_bgr(good + delta), mask, defect, source)
