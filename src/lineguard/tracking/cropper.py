"""Aligned part crops and their image quality."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import CropConfig
from lineguard.detection import Quad


@dataclass(frozen=True)
class ImageQuality:
    brightness: float  # mean gray level
    sharpness: float  # variance of the Laplacian


@dataclass(frozen=True)
class PartCrop:
    """What the inspection needs to know about one triggered part."""

    part_id: int
    track_id: int
    t_trigger_s: float
    image: NDArray[np.uint8]  # square, upright, carrier frame removed
    quality: ImageQuality
    quad: Quad  # carrier corners in the trigger frame


def image_quality(image: NDArray[np.uint8]) -> ImageQuality:
    """Mean gray level, and Laplacian variance divided by the squared mean.

    Without the division, sharpness falls with the square of the lighting gain and a dim
    lamp would be reported as a focus problem.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    return ImageQuality(
        brightness=brightness,
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()) / max(brightness, 1.0) ** 2,
    )


class Cropper:
    """Warps the inside of a carrier to an upright square."""

    def __init__(self, config: CropConfig) -> None:
        self._size = config.size_px
        # Destination of the outer corners such that the inside fills the crop exactly.
        # Pixel i covers [i - 0.5, i + 0.5], so the crop spans [-0.5, size - 0.5].
        inner = 1.0 - 2.0 * config.frame_ratio
        margin = self._size * config.frame_ratio / inner
        low, high = -0.5 - margin, self._size - 0.5 + margin
        self._target = np.array(
            [[low, low], [high, low], [high, high], [low, high]], dtype=np.float32
        )

    def crop(self, image: NDArray[np.uint8], quad: Quad) -> NDArray[np.uint8]:
        matrix = cv2.getPerspectiveTransform(np.array(quad, dtype=np.float32), self._target)
        warped = cv2.warpPerspective(
            image, matrix, (self._size, self._size), flags=cv2.INTER_LINEAR
        )
        return warped.astype(np.uint8)
