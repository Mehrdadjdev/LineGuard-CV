"""Per-frame vision front end: detect, track, trigger, crop."""

import numpy as np
from numpy.typing import NDArray

from lineguard.config import VisionConfig
from lineguard.detection import Detection, Detector
from lineguard.tracking.cropper import Cropper, PartCrop, image_quality
from lineguard.tracking.tracker import Track, Tracker
from lineguard.tracking.trigger import Trigger


class CropStation:
    """Turns frames into one aligned crop per part."""

    def __init__(self, config: VisionConfig, detector: Detector) -> None:
        self._detector = detector
        self._tracker = Tracker(config.tracker)
        self._trigger = Trigger(config.trigger_x_px)
        self._cropper = Cropper(config.crop)
        self.tracks: list[Track] = []

    @property
    def lost_tracks(self) -> int:
        """Confirmed tracks that ended without a trigger. Their parts get no result."""
        return self._trigger.lost_count

    def detect(self, image: NDArray[np.uint8]) -> list[Detection]:
        return self._detector.detect(image)

    def track(self, detections: list[Detection], t_s: float) -> list[tuple[int, Track]]:
        """Update the tracks and return the parts triggered in this frame."""
        self.tracks = self._tracker.update(detections, t_s)
        return self._trigger.update(self.tracks)

    def crop(self, image: NDArray[np.uint8], part_id: int, track: Track, t_s: float) -> PartCrop:
        """Cut out a triggered part. The trigger only fires when the corners are known."""
        assert track.detection is not None
        quad = track.detection.quad
        assert quad is not None
        crop = self._cropper.crop(image, quad)
        return PartCrop(part_id, track.track_id, t_s, crop, image_quality(crop), quad)

    def process(self, image: NDArray[np.uint8], t_s: float) -> list[PartCrop]:
        """Run all four steps on one frame."""
        return [self.crop(image, i, t, t_s) for i, t in self.track(self.detect(image), t_s)]
