"""SORT-style multi-object tracker: Kalman prediction and Hungarian IoU matching."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from lineguard.config import TrackerConfig
from lineguard.detection import Detection
from lineguard.tracking.kalman import KalmanBox

Box = tuple[float, float, float, float]


class TrackState(Enum):
    TENTATIVE = "tentative"  # not yet seen min_hits times in a row
    CONFIRMED = "confirmed"  # matched in this frame
    LOST = "lost"  # confirmed before, coasting on its prediction


@dataclass(frozen=True)
class Track:
    """Snapshot of one track after a frame."""

    track_id: int
    state: TrackState
    bbox_xyxy: Box
    centre: tuple[float, float]
    velocity: tuple[float, float]  # px/s
    age: int  # frames since creation
    hits: int
    misses: int  # consecutive frames without a detection
    first_cx: float
    detection: Detection | None  # the match in this frame


class _LiveTrack:
    def __init__(self, track_id: int, detection: Detection) -> None:
        cx, cy, w, h = _to_cxcywh(detection.bbox_xyxy)
        self.track_id = track_id
        self.box = KalmanBox(cx, cy, w, h)
        self.first_cx = cx
        self.age = 1
        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self.detection: Detection | None = detection

    def snapshot(self) -> Track:
        if not self.confirmed:
            state = TrackState.TENTATIVE
        else:
            state = TrackState.LOST if self.misses else TrackState.CONFIRMED
        return Track(
            track_id=self.track_id,
            state=state,
            bbox_xyxy=self.box.bbox_xyxy,
            centre=self.box.centre,
            velocity=self.box.velocity,
            age=self.age,
            hits=self.hits,
            misses=self.misses,
            first_cx=self.first_cx,
            detection=self.detection,
        )


def _to_cxcywh(box: Box) -> Box:
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def iou_matrix(a: Sequence[Box], b: Sequence[Box]) -> NDArray[np.float64]:
    """Pairwise intersection over union of two box lists."""
    boxes_a = np.asarray(a, dtype=np.float64).reshape(-1, 1, 4)
    boxes_b = np.asarray(b, dtype=np.float64).reshape(1, -1, 4)
    top_left = np.maximum(boxes_a[..., :2], boxes_b[..., :2])
    bottom_right = np.minimum(boxes_a[..., 2:], boxes_b[..., 2:])
    inter = np.prod(np.clip(bottom_right - top_left, 0.0, None), axis=2)
    area_a = np.prod(boxes_a[..., 2:] - boxes_a[..., :2], axis=2)
    area_b = np.prod(boxes_b[..., 2:] - boxes_b[..., :2], axis=2)
    result: NDArray[np.float64] = inter / np.maximum(area_a + area_b - inter, 1e-9)
    return result


class Tracker:
    """Keeps one identity per carrier across frames."""

    def __init__(self, config: TrackerConfig) -> None:
        self._config = config
        self._tracks: list[_LiveTrack] = []
        self._next_id = 0
        self._last_t: float | None = None
        self.lost_count = 0  # confirmed tracks dropped after max_age misses

    def update(self, detections: Sequence[Detection], t_s: float) -> list[Track]:
        """Advance to time ``t_s`` and return all live tracks, ordered by id."""
        if self._last_t is not None:
            if t_s <= self._last_t:
                raise ValueError(f"time must advance: {t_s} after {self._last_t}")
            for track in self._tracks:
                track.box.predict(t_s - self._last_t)
                track.age += 1
        self._last_t = t_s

        unmatched = set(range(len(detections)))
        matched_tracks = set()
        for row, col in self._match(detections):
            self._hit(self._tracks[row], detections[col])
            matched_tracks.add(row)
            unmatched.discard(col)
        for row, track in enumerate(self._tracks):
            if row not in matched_tracks:
                track.detection = None
                track.misses += 1

        self._tracks = [t for t in self._tracks if self._keep(t)]
        for col in sorted(unmatched):
            track = _LiveTrack(self._next_id, detections[col])
            track.confirmed = self._config.min_hits <= 1
            self._tracks.append(track)
            self._next_id += 1
        return [t.snapshot() for t in self._tracks]

    def _match(self, detections: Sequence[Detection]) -> list[tuple[int, int]]:
        if not self._tracks or not detections:
            return []
        iou = iou_matrix([t.box.bbox_xyxy for t in self._tracks], [d.bbox_xyxy for d in detections])
        # Gated pairs get zero gain so they never displace a valid match.
        gain = np.where(iou >= self._config.iou_gate, iou, 0.0)
        rows, cols = linear_sum_assignment(gain, maximize=True)
        return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if gain[r, c] > 0]

    def _hit(self, track: _LiveTrack, detection: Detection) -> None:
        track.box.update(*_to_cxcywh(detection.bbox_xyxy))
        track.detection = detection
        track.hits += 1
        track.misses = 0
        track.confirmed = track.confirmed or track.hits >= self._config.min_hits

    def _keep(self, track: _LiveTrack) -> bool:
        if not track.confirmed:
            return track.misses == 0
        if track.misses > self._config.max_age:
            self.lost_count += 1
            return False
        return True
