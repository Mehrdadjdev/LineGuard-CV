"""Threshold rules. A part is NOK when ``score >= threshold``."""

import math

import numpy as np
from numpy.typing import ArrayLike


def recall_target_threshold(scores: ArrayLike, labels: ArrayLike, target: float) -> float:
    """Threshold that catches at least ``target`` of the defective calibration parts.

    Every value between the last required defect and the next lower score makes the same
    decisions on the calibration data. The midpoint of that gap is returned: a threshold
    exactly on the weakest defect would miss any new defect that is slightly weaker.
    """
    values, truth = np.asarray(scores, np.float64), np.asarray(labels)
    defective = np.sort(values[truth == 1])[::-1]
    if len(defective) == 0:
        raise ValueError("recall_target calibration needs defective samples")
    # The small epsilon keeps 0.99 * 100 = 99.00000000000001 from asking for 100.
    needed = max(1, math.ceil(target * len(defective) - 1e-9))
    last_required = defective[needed - 1]
    lower = values[values < last_required]
    return float((last_required + lower.max()) / 2 if len(lower) else last_required)


def normal_quantile_threshold(normal_scores: ArrayLike, false_reject_rate: float) -> float:
    """Lowest threshold that rejects at most this share of the normal validation parts.

    With fewer than ``1 / false_reject_rate`` parts, none may be rejected and the threshold
    sits just above the largest normal score.
    """
    values = np.sort(np.asarray(normal_scores, np.float64))[::-1]
    if len(values) == 0:
        raise ValueError("normal_quantile calibration needs normal scores")
    allowed = math.floor(false_reject_rate * len(values) + 1e-9)
    return float(np.nextafter(values[min(allowed, len(values) - 1)], np.inf))
