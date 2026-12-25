"""Run the simulated line with a model bundle."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from lineguard.config import LineConfig, config_hash
from lineguard.detection import ClassicalDetector, Detector
from lineguard.pipeline.clock import Clock, MonotonicClock, SimulatedClock
from lineguard.pipeline.contracts import MemorySink, PartObserver, ResultSink
from lineguard.pipeline.orchestrator import InspectionPipeline
from lineguard.pipeline.source import LiveFrameSource, camera_frames
from lineguard.runtime import BundleInspector, load_bundle
from lineguard.simulator import ConveyorSimulator, Frame, build_provider


@dataclass
class RunReport:
    """Outcome of a run next to the simulator's ground truth."""

    counters: dict[str, int]
    latency_ms: dict[str, dict[str, float]]
    dropped_frames: int
    true_labels: dict[int, int] = field(repr=False)  # part_id to 0 good, 1 defective
    verdicts: dict[int, str] = field(repr=False)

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
    """Sink wrapper that remembers verdicts."""

    def __init__(self, sink: ResultSink) -> None:
        self.sink = sink
        self.verdicts: dict[int, str] = {}

    def publish(self, result):  # type: ignore[no-untyped-def]
        self.verdicts[result.part_id] = result.verdict.value
        return self.sink.publish(result)


def make_detector(config: LineConfig) -> Detector:
    return ClassicalDetector(config.vision.detector)


def run_line(
    config: LineConfig,
    bundle_path: Path,
    *,
    live: bool = False,
    sink: ResultSink | None = None,
    observers: Sequence[PartObserver] = (),
    on_truth: Callable[[Frame], None] | None = None,
    clock: Clock | None = None,
    warmup_parts: int = 0,
) -> RunReport:
    """Run for ``simulator.duration_s``. Offline runs use a simulated clock and no threads."""
    bundle = load_bundle(bundle_path)
    inspector = BundleInspector(bundle, config.pipeline.threads)
    log = _VerdictLog(sink or MemorySink())
    clock = clock or (MonotonicClock() if live else SimulatedClock())
    pipeline = InspectionPipeline(
        config.vision,
        config.pipeline,
        make_detector(config),
        inspector,
        bundle.meta.threshold,
        log,
        clock,
        observers=observers,
        bundle_hash=bundle.bundle_hash,
        config_hash=config_hash(config),
        threaded=live,
    )
    labels: dict[int, int] = {}

    def remember(frame: Frame) -> None:
        for part in frame.parts:
            if part.cx >= config.vision.trigger_x_px:
                labels[part.part_id] = part.label
        if on_truth is not None:
            on_truth(frame)

    simulator = ConveyorSimulator(config.simulator, build_provider(config.simulator))
    frames = camera_frames(simulator, remember)
    dropped = 0
    try:
        if live:
            source = LiveFrameSource(frames, clock)
            for frame in source:
                pipeline.process_frame(frame)
            dropped = source.dropped
        else:
            for frame in frames:
                if isinstance(clock, SimulatedClock):
                    clock.advance_to(frame.t_s)
                pipeline.process_frame(frame)
    finally:
        pipeline.close()
    warmup = dict.fromkeys(("crop", "extract", "score", "publish", "trigger_to_publish"), 0)
    warmup = {k: warmup_parts for k in warmup} | dict.fromkeys(
        ("detect", "track", "frame_loop"), 30 * warmup_parts
    )
    return RunReport(
        counters=pipeline.counters,
        latency_ms=pipeline.profiler.summary(warmup if warmup_parts else None),
        dropped_frames=dropped,
        true_labels=labels,
        verdicts=log.verdicts,
    )
