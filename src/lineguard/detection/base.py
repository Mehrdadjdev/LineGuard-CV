"""Detection contracts shared by the classical and the trained detector."""

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

Quad = tuple[tuple[float, float], ...]  # 4 corners, clockwise from top-left


@dataclass(frozen=True)
class Detection:
    """One carrier found in one frame."""

    bbox_xyxy: tuple[float, float, float, float]
    score: float
    class_id: int = 0
    quad: Quad | None = None


class Detector(Protocol):
    """Finds carriers in a BGR image."""

    def detect(self, image: NDArray[np.uint8]) -> list[Detection]: ...


def box_iou(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over union of two ``xyxy`` boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    inter = width * height
    areas = [(c[2] - c[0]) * (c[3] - c[1]) for c in (a, b)]
    return inter / (areas[0] + areas[1] - inter)


def quad_angle_deg(quad: ArrayLike) -> float:
    """Rotation of the top edge against the image x axis, in degrees."""
    points = np.asarray(quad, dtype=np.float64)
    dx, dy = points[1] - points[0]
    return math.degrees(math.atan2(dy, dx))


def order_quad(points: ArrayLike) -> Quad:
    """Order the corners of a square clockwise, starting at its top-left corner.

    A square looks the same after a quarter turn, so its corners alone do not say which
    side is up. Carriers are mounted within 45 degrees of upright, so the start corner is
    the one that gives the rotation of smallest magnitude.
    """
    corners = np.asarray(points, dtype=np.float64)
    centre = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - centre[1], corners[:, 0] - centre[0])
    clockwise = corners[np.argsort(angles)]  # y points down, so growing angle is clockwise
    candidates = [np.roll(clockwise, -start, axis=0) for start in range(4)]
    best = min(candidates, key=lambda c: abs(quad_angle_deg(c)))
    return tuple((float(x), float(y)) for x, y in best)
