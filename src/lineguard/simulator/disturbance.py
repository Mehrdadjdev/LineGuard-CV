"""Controlled image degradation: ageing light, defocus and sensor noise."""

from functools import lru_cache

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import DriftConfig

_MIN_SIGMA = 0.05
_NOISE_MARGIN = 256
_NOISE_SEED = 17


def drift_level(t_s: float, start_s: float, ramp_s: float) -> float:
    """0 before ``start_s``, then a linear ramp that stays at 1 after ``ramp_s`` seconds."""
    return min(1.0, max(0.0, (t_s - start_s) / ramp_s))


@lru_cache(maxsize=4)
def _noise_field(height: int, width: int, channels: int, std: float) -> NDArray[np.int16]:
    """Gaussian noise larger than the image by ``_NOISE_MARGIN`` in both directions."""
    shape = (height + _NOISE_MARGIN, width + _NOISE_MARGIN, channels)
    unit = np.random.default_rng(_NOISE_SEED).standard_normal(shape, dtype=np.float32)
    field = np.rint(std * unit).astype(np.int16)
    field.setflags(write=False)
    return field


def apply_disturbance(
    image: NDArray[np.uint8], level: float, config: DriftConfig, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Return a degraded copy: gain and blur scale with ``level``, noise is constant.

    Drawing fresh Gaussian noise for every pixel dominated the frame time, so noise is a
    window at a random offset into one precomputed field. Two frames share an offset with
    probability 1 in 65536.
    """
    out = image.copy()
    gain = 1.0 + level * (config.brightness_gain_end - 1.0)
    if gain != 1.0:
        out = cv2.convertScaleAbs(out, alpha=gain).astype(np.uint8)
    sigma = level * config.blur_sigma_end
    if sigma >= _MIN_SIGMA:
        out = cv2.GaussianBlur(out, (0, 0), sigma).astype(np.uint8)
    if config.noise_std > 0:
        height, width, channels = image.shape
        dy, dx = (int(v) for v in rng.integers(_NOISE_MARGIN, size=2))
        field = _noise_field(height, width, channels, config.noise_std)
        window = field[dy : dy + height, dx : dx + width]
        out = cv2.add(out, window, dtype=cv2.CV_8U).astype(np.uint8)  # saturating
    return out
