"""Trained carrier detector on ONNX Runtime. Decoding and corner fitting use NumPy and OpenCV."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from lineguard.config import DetectorConfig
from lineguard.detection.base import Detection, Quad, box_iou, order_quad

MODEL_FILE, META_FILE = "detector.onnx", "detector.json"
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class DetectorMeta(BaseModel):
    """Written next to the graph; says how to feed it and where it comes from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal[1] = 1
    input_width: int
    input_height: int
    stride: int
    model_sha256: str
    training: dict[str, Any]


@dataclass(frozen=True)
class Peak:
    """A decoded detection in network input pixels."""

    score: float
    box: tuple[float, float, float, float]


def prepare(image: NDArray[np.uint8], width: int, height: int) -> NDArray[np.float32]:
    """BGR camera image to a normalised ``(1, 3, H, W)`` tensor."""
    small = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32)
    return ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]


def decode(
    heatmap: NDArray[np.float32],
    size: NDArray[np.float32],
    offset: NDArray[np.float32],
    stride: int,
    min_score: float,
    max_detections: int = 20,
) -> list[Peak]:
    """Peaks of a ``(H, W)`` centre heatmap to boxes. ``size`` and ``offset`` are ``(2, H, W)``."""
    local_max = cv2.dilate(heatmap, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((heatmap >= min_score) & (heatmap == local_max))
    order = np.argsort(-heatmap[ys, xs], kind="stable")[:max_detections]
    peaks: list[Peak] = []
    for y, x in zip(ys[order], xs[order], strict=True):
        cx, cy = (x + offset[0, y, x]) * stride, (y + offset[1, y, x]) * stride
        w, h = size[0, y, x] * stride, size[1, y, x] * stride
        box = (float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))
        # Two equal neighbouring cells can both be maxima of one carrier.
        if all(box_iou(box, p.box) < 0.5 for p in peaks):
            peaks.append(Peak(float(heatmap[y, x]), box))
    return peaks


def fit_corners(
    image: NDArray[np.uint8], box: tuple[float, float, float, float], size: float, tolerance: float
) -> Quad | None:
    """Corners of the carrier inside a detected box, or None when its outline is unclear."""
    margin = 0.06 * size
    x0, y0 = max(0, int(box[0] - margin)), max(0, int(box[1] - margin))
    x1, y1 = int(box[2] + margin) + 1, int(box[3] + margin) + 1
    region = image[y0:y1, x0:x1]
    if min(region.shape[:2]) < 8:
        return None
    gray = cv2.GaussianBlur(cv2.cvtColor(region, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    rectangle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    if max(abs(side / size - 1.0) for side in rectangle[1]) > tolerance:
        return None
    corners = cv2.boxPoints(rectangle) + np.array([x0, y0], np.float32)
    return order_quad(corners)


class LearnedDetector:
    """CenterNet-style detector with the same interface as the classical one."""

    def __init__(self, config: DetectorConfig, threads: int = 0) -> None:
        if config.model is None:
            raise ValueError("detector.kind 'learned' needs detector.model")
        meta_path, model_path = config.model / META_FILE, config.model / MODEL_FILE
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"no trained detector at {config.model}; create one with: lineguard detector-train"
            )
        self.meta = DetectorMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != self.meta.model_sha256:
            raise ValueError(f"{model_path} does not belong to {meta_path}")
        self._config = config
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def heatmaps(self, image: NDArray[np.uint8]) -> list[NDArray[np.float32]]:
        """Raw network outputs: centre heatmap, size, offset."""
        batch = prepare(image, self.meta.input_width, self.meta.input_height)
        outputs: list[NDArray[np.float32]] = self._session.run(None, {"image": batch})
        return outputs

    def detect(self, image: NDArray[np.uint8]) -> list[Detection]:
        heatmap, size, offset = self.heatmaps(image)
        peaks = decode(heatmap[0, 0], size[0], offset[0], self.meta.stride, self._config.min_score)
        sx = image.shape[1] / self.meta.input_width
        sy = image.shape[0] / self.meta.input_height
        detections = []
        for peak in peaks:
            x0, y0, x1, y1 = peak.box
            box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
            quad = fit_corners(
                image, box, self._config.carrier_size_px, self._config.size_tolerance
            )
            detections.append(Detection(box, peak.score, quad=quad))
        return detections


def write_detector(folder: Path, meta: DetectorMeta) -> None:
    text = json.dumps(meta.model_dump(mode="json"), indent=2, sort_keys=True)
    (folder / META_FILE).write_text(text + "\n", encoding="utf-8")
