"""Carrier detector from classical image processing: threshold, contour, rectangle."""

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import DetectorConfig
from lineguard.detection.base import Detection, order_quad


class ClassicalDetector:
    """Finds the light carrier outline against the dark belt.

    The threshold is recomputed for every frame (Otsu), so slow lighting drift does not
    need retuning. Belt rails and carriers cut by the image border fail the size check.
    """

    def __init__(self, config: DetectorConfig) -> None:
        self._size = config.carrier_size_px
        self._tolerance = config.size_tolerance
        self._kernel = np.ones((5, 5), np.uint8)

    def detect(self, image: NDArray[np.uint8]) -> list[Detection]:
        gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            _, _, width, height = cv2.boundingRect(contour)
            if min(width, height) < self._size * (1 - self._tolerance):
                continue  # cheap reject before fitting a rectangle
            rectangle = cv2.minAreaRect(contour)
            error = max(abs(side / self._size - 1.0) for side in rectangle[1])
            if error > self._tolerance:
                continue
            quad = order_quad(cv2.boxPoints(rectangle))
            xs, ys = [x for x, _ in quad], [y for _, y in quad]
            detections.append(
                Detection(
                    bbox_xyxy=(min(xs), min(ys), max(xs), max(ys)),
                    score=1.0 - error,
                    quad=quad,
                )
            )
        return detections
