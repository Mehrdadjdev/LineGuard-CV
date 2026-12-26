"""Run the simulated line with a model bundle."""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lineguard.config import LineConfig, config_hash
from lineguard.detection import Detector, build_detector
from lineguard.detection.learned import META_FILE
from lineguard.pipeline.clock import Clock, MonotonicClock, SimulatedClock
from lineguard.pipeline.contracts import (
    CameraFrame,
    MemorySink,
    PartObserver,
    PartRecord,
    ResultSink,
)
from lineguard.pipeline.orchestrator import InspectionPipeline
from lineguard.pipeline.source import LiveFrameSource
from lineguard.runtime import Bundle, BundleError, BundleInspector, load_bundle
from lineguard.simulator import ConveyorSimulator, Frame, build_provider

_FRAMES_PER_PART = 30  # at nominal speed; only used to skip warm-up samples


@dataclass
class RunReport:
    """Outcome of a run next to the simulator's ground truth."""

    counters: dict[str, int]
    latency_ms: dict[str, dict[str, float]]
    dropped_frames: int
    true_labels: dict[int, int] = field(repr=False)  # part_id to 0 good, 1 defective
    verdicts: dict[int, str] = field(repr=False)  # by ground-truth part_id

    @property
    def confusion(self) -> dict[str, int]:
        """Verdicts against ground truth. A part without result is rejected by the PLC."""
        table = {"good_ok": 0, "good_rejected": 0, "defect_rejected": 0, "defect_escaped": 0}
        for part_id, label in self.true_labels.items():
            passed = self.verdicts.get(part_id) == "OK"
            if label == 0:
                table["good_ok" if passed else "good_rejected"] += 1
            else:
                table["defect_escaped" if passed else "defect_rejected"] += 1
        return table


class _VerdictLog:
    """Observer that remembers what was decided for each part."""

    def __init__(self) -> None:
        self.entries: list[tuple[float, str]] = []

    def on_part_closed(self, record: PartRecord) -> None:
        self.entries.append((record.result.t_trigger_s, record.result.verdict.value))

    def by_true_part(self, arrivals: dict[int, float], tolerance_s: float) -> dict[int, str]:
        """Verdict per ground-truth part. The station's own numbers shift after a miss."""
        verdicts: dict[int, str] = {}
        for t_trigger, verdict in self.entries:
            part_id = min(arrivals, key=lambda k: abs(arrivals[k] - t_trigger), default=None)
            if part_id is not None and abs(arrivals[part_id] - t_trigger) <= tolerance_s:
                verdicts[part_id] = verdict
        return dict(sorted(verdicts.items()))


def line_hash(config: LineConfig) -> str:
    """Configuration hash. It covers the content of the trained detector, not just its path."""
    model = config.vision.detector.model
    if config.vision.detector.kind != "learned" or model is None:
        return config_hash(config)
    content = config_hash(config).encode() + (model / META_FILE).read_bytes()
    return hashlib.sha256(content).hexdigest()[:12]


def build_pipeline(
    config: LineConfig,
    bundle: Bundle,
    sink: ResultSink,
    clock: Clock,
    *,
    observers: Sequence[PartObserver] = (),
    threaded: bool,
    detector: Detector | None = None,
) -> InspectionPipeline:
    crop_px, expected = config.vision.crop.size_px, bundle.meta.crop_px
    if crop_px != expected:
        raise BundleError(
            f"the bundle was built from {expected} x {expected} pixel part images, but this line "
            f"cuts out {crop_px} x {crop_px}; build it with: lineguard build --config <this line>"
        )
    return InspectionPipeline(
        config.vision,
        config.pipeline,
        detector or build_detector(config.vision.detector),
        BundleInspector(bundle, config.pipeline.threads),
        bundle.meta.threshold,
        sink,
        clock,
        observers=observers,
        bundle_hash=bundle.bundle_hash,
        config_hash=line_hash(config),
        threaded=threaded,
    )


def drive(
    config: LineConfig,
    pipeline: InspectionPipeline,
    clock: Clock,
    *,
    live: bool,
    on_trigger: Callable[[int, float], None] | None = None,
    on_frame: Callable[[Frame], None] | None = None,
    warmup_parts: int = 0,
) -> RunReport:
    """Send ``simulator.duration_s`` of belt through the pipeline and close it.

    ``on_trigger`` is the simulated photo-eye: it gets the part number and time of every
    part that reaches the trigger line, from ground truth and independent of the vision.
    ``on_frame`` is called after each processed frame; offline runs only.
    """
    log = _VerdictLog()
    pipeline.add_observer(log)
    labels: dict[int, int] = {}
    arrivals: dict[int, float] = {}

    def photo_eye(frame: Frame, t_s: float) -> None:
        for part in frame.parts:
            if part.cx >= config.vision.trigger_x_px and part.part_id not in labels:
                labels[part.part_id] = part.label
                arrivals[part.part_id] = t_s
                if on_trigger is not None:
                    on_trigger(part.part_id, t_s)

    simulator = ConveyorSimulator(config.simulator, build_provider(config.simulator))
    dropped = 0
    try:
        if live:
            source = LiveFrameSource(simulator, clock, photo_eye, pipeline.frame_dropped)
            for camera_frame in source:
                pipeline.process_frame(camera_frame)
            dropped = source.dropped
        else:
            for frame in simulator:
                if isinstance(clock, SimulatedClock):
                    clock.advance_to(frame.t_s)
                photo_eye(frame, frame.t_s)
                pipeline.process_frame(CameraFrame(frame.index, frame.t_s, frame.image))
                if on_frame is not None:
                    on_frame(frame)
    finally:
        pipeline.close()
    per_part = ("crop", "extract", "score", "publish", "trigger_to_publish")
    warmup = dict.fromkeys(per_part, warmup_parts) | dict.fromkeys(
        ("detect", "track", "frame_loop"), _FRAMES_PER_PART * warmup_parts
    )
    return RunReport(
        counters=pipeline.counters,
        latency_ms=pipeline.profiler.summary(warmup),
        dropped_frames=dropped,
        true_labels=labels,
        verdicts=log.by_true_part(arrivals, config.plc.match_window_s),
    )


def run_line(
    config: LineConfig, bundle_path: Path, *, live: bool = False, warmup_parts: int = 0
) -> RunReport:
    """Run without PLC, audit or monitoring; the full station is in ``lineguard.station``."""
    clock = MonotonicClock() if live else SimulatedClock()
    pipeline = build_pipeline(config, load_bundle(bundle_path), MemorySink(), clock, threaded=live)
    return drive(config, pipeline, clock, live=live, warmup_parts=warmup_parts)
