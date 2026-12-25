"""Constant-velocity Kalman filter for one bounding box.

State ``[cx, cy, w, h, vx, vy]`` in pixels and pixels per second; the measurement is
``[cx, cy, w, h]``. The time step is a parameter, so dropped frames need no special case.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_MEASUREMENT_STD = np.array([1.0, 1.0, 2.0, 2.0])  # px
_ACCELERATION_STD = 200.0  # px/s^2; the belt runs at nearly constant speed
_SIZE_WALK_STD = 5.0  # px per sqrt(second)
_INITIAL_SPEED_STD = 2000.0  # px/s; the first speed is unknown

_H = np.eye(4, 6)
_R = np.diag(_MEASUREMENT_STD**2)


class KalmanBox:
    """Position, size and velocity estimate of one carrier."""

    def __init__(self, cx: float, cy: float, w: float, h: float) -> None:
        self._x: FloatArray = np.array([cx, cy, w, h, 0.0, 0.0])
        self._p: FloatArray = np.diag(
            np.concatenate([_MEASUREMENT_STD**2, np.full(2, _INITIAL_SPEED_STD**2)])
        )

    @property
    def centre(self) -> tuple[float, float]:
        return float(self._x[0]), float(self._x[1])

    @property
    def size(self) -> tuple[float, float]:
        return float(self._x[2]), float(self._x[3])

    @property
    def velocity(self) -> tuple[float, float]:
        return float(self._x[4]), float(self._x[5])

    @property
    def bbox_xyxy(self) -> tuple[float, float, float, float]:
        (cx, cy), (w, h) = self.centre, self.size
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def predict(self, dt_s: float) -> None:
        f = np.eye(6)
        f[0, 4] = f[1, 5] = dt_s
        q = np.zeros((6, 6))
        accel = _ACCELERATION_STD**2
        for pos, vel in ((0, 4), (1, 5)):  # white-noise acceleration model
            q[pos, pos] = accel * dt_s**4 / 4
            q[pos, vel] = q[vel, pos] = accel * dt_s**3 / 2
            q[vel, vel] = accel * dt_s**2
        q[2, 2] = q[3, 3] = _SIZE_WALK_STD**2 * dt_s
        self._x = f @ self._x
        self._p = f @ self._p @ f.T + q

    def update(self, cx: float, cy: float, w: float, h: float) -> None:
        innovation = np.array([cx, cy, w, h]) - _H @ self._x
        s = _H @ self._p @ _H.T + _R
        gain = np.linalg.solve(s, _H @ self._p).T  # P H' S^-1, S and P symmetric
        self._x = self._x + gain @ innovation
        residual = np.eye(6) - gain @ _H
        # Joseph form keeps the covariance symmetric and positive definite.
        self._p = residual @ self._p @ residual.T + gain @ _R @ gain.T
