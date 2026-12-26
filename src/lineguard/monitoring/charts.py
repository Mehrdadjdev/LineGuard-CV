"""Control charts and the time-to-limit estimate."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EwmaChart:
    """Exponentially weighted moving average with fixed centre line and sigma."""

    centre: float
    sigma: float
    weight: float = 0.2

    def advance(self, state: float, values: Sequence[float]) -> float:
        for value in values:
            state = self.weight * value + (1 - self.weight) * state
        return state

    def deviation(self, state: float) -> float:
        """Distance from the centre line in standard deviations of the average."""
        spread = max(self.sigma, 1e-9) * math.sqrt(self.weight / (2 - self.weight))
        return abs(state - self.centre) / spread


def p_chart_upper_limit(rate: float, window: int) -> float:
    """Upper three-sigma limit for the share of NOK parts in a window."""
    return rate + 3 * math.sqrt(rate * (1 - rate) / window)


def smoothed_rate(count: int, total: int) -> float:
    """Rate estimate that is never exactly 0 or 1 (rule of succession)."""
    return (count + 1) / (total + 2)


def parts_to_limit(
    means: Sequence[float], window: int, lower: float, upper: float, points: int = 5
) -> float | None:
    """Parts until a straight line through the last window means leaves ``[lower, upper]``.

    Counted from the end of the last window; a mean belongs to the centre of its window.
    None when there is no trend that stands out from the scatter of the points. Zero when the
    last fitted value is already outside.
    """
    if len(means) < points:
        return None
    y = np.asarray(means[-points:], np.float64)
    x = np.arange(points, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    current = slope * x[-1] + intercept
    if not lower <= current <= upper:
        return 0.0
    residual = y - (slope * x + intercept)
    error = math.sqrt(
        float(residual @ residual) / (points - 2) / float(((x - x.mean()) ** 2).sum())
    )
    if abs(slope) <= max(4 * error, 1e-12):
        return None
    limit = lower if slope < 0 else upper
    return max(0.0, float((limit - current) / slope - 0.5) * window)
