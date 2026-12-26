"""Human-readable defect localisation."""

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.runtime.preprocess import PreprocessSpec, crop_image


def overlay(
    image: NDArray[np.uint8], anomaly_map: NDArray[np.float32], threshold: float
) -> NDArray[np.uint8]:
    """Blend the anomaly map over the inspected area.

    The colour scale is anchored to the threshold (red at 1.5 times the threshold), so a
    good part stays blue instead of having its own noise stretched to full contrast.
    """
    view = crop_image(image, PreprocessSpec.for_input(anomaly_map.shape[0]))
    scaled = np.clip(anomaly_map / max(1.5 * threshold, 1e-6), 0.0, 1.0)
    colour = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(view, 0.6, colour, 0.4, 0.0).astype(np.uint8)
