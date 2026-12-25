"""Controlled image degradation: ageing light, defocus and sensor noise."""

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import DriftConfig

_MIN_SIGMA = 0.05


def drift_level(t_s: float, start_s: float, ramp_s: float) -> float:
    """0 before ``start_s``, then a linear ramp that stays at 1 after ``ramp_s`` seconds."""
    return min(1.0, max(0.0, (t_s - start_s) / ramp_s))


def apply_disturbance(
    image: NDArray[np.uint8], level: float, config: DriftConfig, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Return a degraded copy: gain and blur scale with ``level``, noise is constant."""
    out = image.astype(np.float32)
    gain = 1.0 + level * (config.brightness_gain_end - 1.0)
    if gain != 1.0:
        out *= gain
    sigma = level * config.blur_sigma_end
    if sigma >= _MIN_SIGMA:
        out = cv2.GaussianBlur(out, (0, 0), sigma).astype(np.float32)
    if config.noise_std > 0:
        out += config.noise_std * rng.standard_normal(image.shape, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)
