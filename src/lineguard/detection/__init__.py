"""Carrier detection."""

from lineguard.config import DetectorConfig
from lineguard.detection.base import (
    Detection,
    Detector,
    Quad,
    box_iou,
    order_quad,
    quad_angle_deg,
)
from lineguard.detection.classical import ClassicalDetector
from lineguard.detection.learned import LearnedDetector


def build_detector(config: DetectorConfig) -> Detector:
    """The detector selected by ``detector.kind``."""
    return LearnedDetector(config) if config.kind == "learned" else ClassicalDetector(config)


__all__ = [
    "ClassicalDetector",
    "Detection",
    "Detector",
    "LearnedDetector",
    "Quad",
    "box_iou",
    "build_detector",
    "order_quad",
    "quad_angle_deg",
]
