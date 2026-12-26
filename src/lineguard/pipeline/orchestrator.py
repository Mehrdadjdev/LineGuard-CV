"""Real-time inspection pipeline.

The frame loop detects, tracks and crops. Inspection runs in one worker thread behind a
bounded queue, or inline when ``threaded=False``. Every triggered part gets exactly one
published result, and a result that comes after the deadline is never published as OK.
"""

import logging
import math
import queue
import threading
import time
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass

from lineguard.config import PipelineConfig, VisionConfig
from lineguard.detection import Detector
from lineguard.pipeline.clock import Clock
from lineguard.pipeline.contracts import (
    CameraFrame,
    InspectionResult,
    Inspector,
    PartObserver,
    PartRecord,
    Reason,
    ResultSink,
    Verdict,
)
from lineguard.pipeline.profiler import StageProfiler
from lineguard.runtime import Inference
from lineguard.tracking import CropStation, PartCrop, Track

logger = logging.getLogger(__name__)
_STOP_TIMEOUT_S = 10.0  # for a worker that hangs in an inference


@dataclass
class _OpenPart:
    """A triggered part until its record is handed to the observers."""

    crop: PartCrop
    result: InspectionResult | None = None
    delivery: "Future[bool] | None" = None
    inference: Inference | None = None
    worker_done: bool = False
    closed: bool = False


class InspectionPipeline:
    """Turns camera frames into published results and part records."""

    def __init__(
        self,
        vision: VisionConfig,
        config: PipelineConfig,
        detector: Detector,
        inspector: Inspector,
        threshold: float,
        sink: ResultSink,
        clock: Clock,
        *,
        observers: Sequence[PartObserver] = (),
        bundle_hash: str = "",
        config_hash: str = "",
        threaded: bool = True,
    ) -> None:
        self._station = CropStation(vision, detector)
        self._config = config
        self._inspector = inspector
        self._threshold = threshold
        self._sink = sink
        self._clock = clock
        self._observers = tuple(observers)
        self._bundle_hash = bundle_hash
        self._config_hash = config_hash
        self._lock = threading.RLock()
        self._open: dict[int, _OpenPart] = {}
        self._counts: Counter[str] = Counter()
        self.profiler = StageProfiler()
        self._queue: queue.Queue[PartCrop | None] = queue.Queue(maxsize=config.queue_size)
        self._worker: threading.Thread | None = None
        if threaded:
            self._worker = threading.Thread(target=self._work, name="inspection", daemon=True)
            self._worker.start()

    def add_observer(self, observer: PartObserver) -> None:
        """Add an observer before the first frame."""
        self._observers = (*self._observers, observer)

    # -- frame loop ---------------------------------------------------------------

    def process_frame(self, frame: CameraFrame) -> None:
        """Handle one frame. Must be called from a single thread."""
        with self.profiler.stage("frame_loop"):
            with self.profiler.stage("detect"):
                detections = self._station.detect(frame.image)
            with self.profiler.stage("track"):
                fired = self._station.track(detections, frame.t_s)
            crops = []
            for part_id, track in fired:
                with self.profiler.stage("crop"):
                    crops.append(self._station.crop(frame.image, part_id, track, frame.t_s))
        self._count("frames")
        for crop in crops:
            self._submit(crop)
        self.check_deadlines()

    def check_deadlines(self) -> None:
        """Publish UNINSPECTED for parts whose deadline has passed."""
        now = self._clock.now()
        with self._lock:
            parts = list(self._open.values())
        for part in parts:
            if now > self._deadline(part.crop):
                self._publish(part, Verdict.UNINSPECTED, None, Reason.DEADLINE)
            if now > self._deadline(part.crop) + self._config.close_timeout_s:
                self._close(part, force=True)

    def close(self) -> None:
        """Finish queued parts and stop the worker."""
        if self._worker is not None:
            try:
                self._queue.put(None, timeout=_STOP_TIMEOUT_S)
                self._worker.join(timeout=_STOP_TIMEOUT_S)
            except queue.Full:
                logger.error("the inspection worker does not react; it is left behind")
        with self._lock:
            parts = list(self._open.values())
        for part in parts:
            self._publish(part, Verdict.UNINSPECTED, None, Reason.DEADLINE)
            if part.delivery is not None:
                self._wait_for(part.delivery)
            self._close(part, force=True)

    @property
    def tracks(self) -> list[Track]:
        """Current tracks, for display."""
        return self._station.tracks

    @property
    def counters(self) -> dict[str, int]:
        """Totals since start: frames, parts, verdicts, deadline misses and so on."""
        with self._lock:
            return dict(self._counts) | {
                "lost_tracks": self._station.lost_tracks,
                "dropped_frames": self._counts["dropped_frames"],
            }

    def frame_dropped(self) -> None:
        """Called by the frame source, from any thread."""
        self._count("dropped_frames")

    # -- inspection ---------------------------------------------------------------

    def _submit(self, crop: PartCrop) -> None:
        part = _OpenPart(crop)
        with self._lock:
            self._open[crop.part_id] = part
            self._counts["parts"] += 1
        if self._worker is None:
            self._inspect(part)
            return
        try:
            self._queue.put_nowait(crop)
        except queue.Full:
            part.worker_done = True
            self._publish(part, Verdict.UNINSPECTED, None, Reason.QUEUE_FULL)

    def _work(self) -> None:
        while (crop := self._queue.get()) is not None:
            with self._lock:
                part = self._open.get(crop.part_id)
            if part is not None:
                self._inspect(part)

    def _inspect(self, part: _OpenPart) -> None:
        if self._clock.now() > self._deadline(part.crop):
            # Waited too long in the queue; inference would only delay the next part.
            part.worker_done = True
            self._publish(part, Verdict.UNINSPECTED, None, Reason.DEADLINE)
            return
        try:
            inference = self._inspector.infer(part.crop.image)
            if not math.isfinite(inference.score):  # NaN is below every threshold
                raise ValueError(f"the anomaly score is {inference.score}")
        except Exception:
            logger.exception("inspection of part %d failed", part.crop.part_id)
            part.worker_done = True
            self._publish(part, Verdict.UNINSPECTED, None, Reason.INSPECTION_ERROR)
            return
        self.profiler.record("extract", inference.extract_ms)
        self.profiler.record("score", inference.score_ms)
        part.inference = inference
        part.worker_done = True
        verdict = Verdict.NOK if inference.score >= self._threshold else Verdict.OK
        self._publish(part, verdict, inference.score, None)

    # -- publication and closing --------------------------------------------------

    def _deadline(self, crop: PartCrop) -> float:
        return crop.t_trigger_s + self._config.deadline_ms / 1e3

    def _publish(
        self, part: _OpenPart, verdict: Verdict, score: float | None, reason: Reason | None
    ) -> None:
        """Publish once; later calls for the same part only try to close it.

        The deadline is checked here, under the lock, so no caller can publish a late OK.
        """
        published = False
        with self._lock:
            if part.result is None:
                published = True
                now = self._clock.now()
                if reason is None and now > self._deadline(part.crop):
                    verdict, score, reason = Verdict.UNINSPECTED, None, Reason.DEADLINE
                part.result = InspectionResult(
                    part_id=part.crop.part_id,
                    verdict=verdict,
                    score=score,
                    threshold=self._threshold,
                    t_trigger_s=part.crop.t_trigger_s,
                    t_decision_s=now,
                    bundle_hash=self._bundle_hash,
                    config_hash=self._config_hash,
                    reason=reason,
                )
                self._counts[verdict.value] += 1
                if reason is not None:
                    self._counts[f"uninspected_{reason.value}"] += 1
                start = time.perf_counter()
                part.delivery = self._sink.publish(part.result)
                self.profiler.record("publish", (time.perf_counter() - start) * 1e3)
                self.profiler.record("trigger_to_publish", (now - part.crop.t_trigger_s) * 1e3)
        if published and part.delivery is not None:
            part.delivery.add_done_callback(lambda _: self._close(part))
        else:
            self._close(part)

    def _close(self, part: _OpenPart, force: bool = False) -> None:
        """Hand the part to the observers once nothing about it can change any more."""
        with self._lock:
            if part.closed or part.result is None or part.delivery is None:
                return
            if not force and not (part.delivery.done() and part.worker_done):
                return
            part.closed = True
            self._open.pop(part.crop.part_id, None)
            delivered = part.delivery.done() and self._acknowledged(part.delivery)
            if not delivered:
                self._counts["undelivered"] += 1
            record = PartRecord(part.result, part.crop, part.inference, delivered)
        for observer in self._observers:
            try:
                observer.on_part_closed(record)
            except Exception:
                logger.exception("observer failed for part %d", part.crop.part_id)
                self._count("observer_errors")

    def _acknowledged(self, delivery: "Future[bool]") -> bool:
        return not delivery.cancelled() and delivery.exception() is None and delivery.result()

    def _wait_for(self, delivery: "Future[bool]") -> None:
        try:
            delivery.result(timeout=self._config.close_timeout_s)
        except Exception:
            logger.warning("a result was still undelivered at shutdown")

    def _count(self, name: str) -> None:
        with self._lock:
            self._counts[name] += 1
