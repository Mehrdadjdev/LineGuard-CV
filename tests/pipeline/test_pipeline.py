import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import replace

import numpy as np
import pytest

from lineguard.config import DetectorConfig, PipelineConfig, VisionConfig
from lineguard.detection import ClassicalDetector
from lineguard.pipeline import (
    InspectionPipeline,
    InspectionResult,
    LiveFrameSource,
    MemorySink,
    MonotonicClock,
    Reason,
    SimulatedClock,
    StageProfiler,
    Verdict,
)
from lineguard.runtime import Inference
from lineguard.simulator import Frame
from tests.pipeline.helpers import FakeInspector, Recorder, belt

THRESHOLD = 110.0


def make(inspector, sink, clock, recorder, threaded, **config):  # type: ignore[no-untyped-def]
    return InspectionPipeline(
        VisionConfig(),
        PipelineConfig(**config),
        ClassicalDetector(DetectorConfig()),
        inspector,
        THRESHOLD,
        sink,
        clock,
        observers=[recorder],
        bundle_hash="b",
        config_hash="c",
        threaded=threaded,
    )


def run_sync(frames, inspector=None, clock=None, sink=None, **config):  # type: ignore[no-untyped-def]
    clock, sink, recorder = clock or SimulatedClock(), sink or MemorySink(), Recorder()
    pipeline = make(inspector or FakeInspector(), sink, clock, recorder, False, **config)
    for frame in frames:
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
    pipeline.close()
    return pipeline, sink, recorder


def test_every_part_gets_one_result_and_one_record() -> None:
    pipeline, sink, recorder = run_sync(belt(3))
    assert [r.part_id for r in sink.results] == [0, 1, 2]
    assert [r.result.part_id for r in recorder.records] == [0, 1, 2]
    for result, record in zip(sink.results, recorder.records, strict=True):
        assert result.score is not None
        assert result.verdict is (Verdict.NOK if result.score >= THRESHOLD else Verdict.OK)
        assert (result.bundle_hash, result.config_hash) == ("b", "c")
        assert record.inference is not None
        assert record.inference.anomaly_map.shape == (224, 224)
        assert record.delivered
    assert pipeline.counters["parts"] == 3
    assert set(pipeline.profiler.summary()) == {
        "detect",
        "track",
        "crop",
        "frame_loop",
        "extract",
        "score",
        "publish",
        "trigger_to_publish",
    }


def test_same_frames_same_decisions() -> None:
    first, second = run_sync(belt(3))[1].results, run_sync(belt(3))[1].results
    assert first == second


def test_late_inspection_is_never_ok_and_is_published_once() -> None:
    clock = SimulatedClock()
    slow = FakeInspector(before=lambda call: clock.advance(0.6) if call == 1 else None)
    pipeline, sink, recorder = run_sync(belt(3), slow, clock)
    assert [r.part_id for r in sink.results] == [0, 1, 2]
    late = sink.results[1]
    assert (late.verdict, late.reason, late.score) == (
        Verdict.UNINSPECTED,
        Reason.DEADLINE,
        None,
    )
    assert recorder.records[1].inference is not None  # kept for the audit, not published
    assert pipeline.counters["uninspected_deadline"] == 1
    assert sink.results[2].verdict is not Verdict.UNINSPECTED


def test_failing_inspection_is_uninspected_and_the_line_goes_on() -> None:
    def fail_first(call: int) -> None:
        if call == 0:
            raise RuntimeError("boom")

    _, sink, recorder = run_sync(belt(2), FakeInspector(before=fail_first))
    assert sink.results[0].reason is Reason.INSPECTION_ERROR
    assert sink.results[1].reason is None
    assert len(recorder.records) == 2


@pytest.mark.parametrize("score", [float("nan"), float("inf")])
def test_score_that_is_not_a_number_is_never_ok(score: float) -> None:
    class Broken(FakeInspector):
        def infer(self, image: np.ndarray) -> Inference:
            return replace(super().infer(image), score=score)

    _, sink, recorder = run_sync(belt(1), Broken())
    assert [(r.verdict, r.reason) for r in sink.results] == [
        (Verdict.UNINSPECTED, Reason.INSPECTION_ERROR)
    ]
    assert recorder.records[0].inference is None


def test_close_does_not_wait_for_a_stuck_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lineguard.pipeline.orchestrator._STOP_TIMEOUT_S", 0.1)
    clock, sink, recorder = SimulatedClock(), MemorySink(), Recorder()
    release, started = threading.Event(), threading.Event()

    def block(_: int) -> None:
        started.set()
        release.wait(20)

    pipeline = make(
        FakeInspector(before=block), sink, clock, recorder, True, queue_size=1, deadline_ms=60_000
    )
    for frame in belt(2):
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
        if pipeline.counters.get("parts") == 1:
            assert started.wait(5)
    begin = time.monotonic()
    pipeline.close()
    assert time.monotonic() - begin < 5
    assert [r.verdict for r in sink.results] == [Verdict.UNINSPECTED] * 2
    release.set()


def test_blocked_worker_times_out_from_the_frame_loop() -> None:
    clock, sink, recorder = SimulatedClock(), MemorySink(), Recorder()
    release, started = threading.Event(), threading.Event()

    def block(_: int) -> None:
        started.set()
        release.wait(5)

    pipeline = make(FakeInspector(before=block), sink, clock, recorder, True)
    for frame in belt(1):
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
    assert started.wait(5)  # otherwise the worker would skip a part that is already late
    assert sink.results == []
    clock.advance(1.0)
    pipeline.check_deadlines()
    assert [r.verdict for r in sink.results] == [Verdict.UNINSPECTED]
    assert recorder.records == []  # the worker may still deliver a late result
    release.set()
    recorder.wait_for(1)
    pipeline.close()
    assert len(sink.results) == 1
    assert recorder.records[0].inference is not None


def test_full_queue_is_uninspected_at_trigger_time() -> None:
    clock, sink, recorder = SimulatedClock(), MemorySink(), Recorder()
    release, started = threading.Event(), threading.Event()

    def block(_: int) -> None:
        started.set()
        release.wait(5)

    pipeline = make(
        FakeInspector(before=block), sink, clock, recorder, True, queue_size=1, deadline_ms=60_000
    )
    for frame in belt(3):
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
        if pipeline.counters.get("parts") == 1:
            assert started.wait(5)  # part 0 in the worker, part 1 in the queue, part 2 too many
    assert [(r.part_id, r.reason) for r in sink.results] == [(2, Reason.QUEUE_FULL)]
    release.set()
    pipeline.close()
    assert sorted(r.part_id for r in sink.results) == [0, 1, 2]
    assert pipeline.counters["uninspected_queue_full"] == 1


def test_record_waits_for_the_acknowledgement() -> None:
    class SlowSink:
        def __init__(self) -> None:
            self.futures: list[Future[bool]] = []

        def publish(self, result: InspectionResult) -> "Future[bool]":
            self.futures.append(Future())
            return self.futures[-1]

    clock, sink, recorder = SimulatedClock(), SlowSink(), Recorder()
    pipeline = make(FakeInspector(), sink, clock, recorder, False)
    for frame in belt(2):
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
    assert recorder.records == []
    sink.futures[0].set_result(True)
    sink.futures[1].set_result(False)
    assert [r.delivered for r in recorder.records] == [True, False]
    pipeline.close()
    assert pipeline.counters["undelivered"] == 1


def test_broken_observer_does_not_stop_the_line() -> None:
    class Broken:
        def on_part_closed(self, record) -> None:  # type: ignore[no-untyped-def]
            raise OSError("disk full")

    clock, sink = SimulatedClock(), MemorySink()
    pipeline = make(FakeInspector(), sink, clock, Broken(), False)
    for frame in belt(2):
        clock.advance_to(frame.t_s)
        pipeline.process_frame(frame)
    pipeline.close()
    assert len(sink.results) == 2
    assert pipeline.counters["observer_errors"] == 2


def test_live_source_drops_frames_when_the_loop_is_busy() -> None:
    template = belt(1)[0]
    frames = [Frame(i, i * 0.01, template.image, ()) for i in range(20)]
    sensed: list[int] = []
    source = LiveFrameSource(frames, MonotonicClock(), lambda f, _: sensed.append(f.index))
    seen = []
    for frame in source:
        seen.append(frame.index)
        time.sleep(0.035)
    assert source.dropped > 0
    assert len(seen) + source.dropped == 20
    assert seen == sorted(seen)
    assert sensed == list(range(20))  # other sensors see every frame time


def test_profiler_excludes_warmup() -> None:
    profiler = StageProfiler()
    for value in (100.0, 1.0, 1.0, 1.0):
        profiler.record("score", value)
    assert profiler.summary({"score": 1})["score"] == {"p50": 1.0, "p95": 1.0, "p99": 1.0, "n": 3}
    assert profiler.samples("missing") == []


def test_simulated_clock_never_goes_back() -> None:
    clock = SimulatedClock()
    clock.advance(2.0)
    clock.advance_to(1.0)
    assert clock.now() == pytest.approx(2.0)


def test_broken_camera_ends_the_frame_loop_with_its_error() -> None:
    template = belt(1)[0]

    def frames() -> Iterator[Frame]:
        yield Frame(0, 0.0, template.image, ())
        raise OSError("camera unplugged")

    seen = []
    with pytest.raises(OSError, match="unplugged"):
        for frame in LiveFrameSource(frames(), MonotonicClock()):
            seen.append(frame.index)
    assert seen == [0]
