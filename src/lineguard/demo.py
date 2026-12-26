"""Annotated video of the simulated line, in simulated time and therefore reproducible.

The PLC program is the same ``LineLogic`` that runs behind the OPC UA server; here it is
called directly, so the demo needs neither a network port nor the real clock.
"""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.config import DefectConfig, DriftConfig, LineConfig, SimulatorConfig
from lineguard.pipeline import (
    InspectionPipeline,
    InspectionResult,
    PartRecord,
    SimulatedClock,
    Verdict,
    build_pipeline,
    drive,
)
from lineguard.plc.logic import GateDecision, LatchOutcome, LineLogic
from lineguard.plc.types import PlcResult, ResultCode
from lineguard.runtime import load_bundle
from lineguard.runtime.heatmap import overlay
from lineguard.simulator import Frame
from lineguard.tracking import TrackState

Image = NDArray[np.uint8]
Colour = tuple[int, int, int]

_WIDTH, _HEIGHT = 1280, 720
_VIEW = (960, 540)
_BACK: Colour = (30, 27, 24)
_CARD: Colour = (46, 41, 37)
_TEXT: Colour = (235, 232, 228)
_MUTED: Colour = (165, 158, 150)
_OK: Colour = (120, 190, 90)
_NOK: Colour = (75, 80, 225)
_WAIT: Colour = (60, 175, 240)
_COLOURS = {Verdict.OK: _OK, Verdict.NOK: _NOK, Verdict.UNINSPECTED: _WAIT}


@dataclass(frozen=True)
class DemoConfig:
    bundle: Path
    out: Path  # .mp4
    duration_s: float = 14.0
    seed: int = 1
    defect_rate: float = 0.35


def _text(
    image: Image, text: str, at: tuple[int, int], scale: float, colour: Colour, bold: int = 1
) -> None:
    cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, bold, cv2.LINE_AA)


class _DemoLine:
    """Sink, observer and picture source at once: everything the video shows."""

    def __init__(self, config: LineConfig, clock: SimulatedClock, threshold: float) -> None:
        self._config = config
        self._clock = clock
        self._threshold = threshold
        self._logic = LineLogic(config.plc, config.pipeline.deadline_ms / 1e3)
        self._records: dict[int, PartRecord] = {}  # by track
        self._latest: PartRecord | None = None
        self._gate: deque[GateDecision] = deque(maxlen=12)
        self.passed = self.rejected = 0
        self.pipeline: InspectionPipeline | None = None

    def publish(self, result: InspectionResult) -> "Future[bool]":
        code = ResultCode[result.verdict.name]
        fields = PlcResult(
            result.part_id, code, result.score or 0.0, round(result.t_trigger_s * 1e3)
        )
        future: Future[bool] = Future()
        future.set_result(self._logic.latch(fields, self._clock.now()) is LatchOutcome.LATCHED)
        return future

    def on_part_closed(self, record: PartRecord) -> None:
        self._records[record.crop.track_id] = record
        self._latest = record

    def on_trigger(self, _: int, t_s: float) -> None:
        self._logic.part_present(t_s)

    def draw(self, frame: Frame) -> Image:
        for decision in self._logic.gate(frame.t_s):
            self._gate.append(decision)
            self.passed += decision.passed
            self.rejected += not decision.passed
        canvas = np.full((_HEIGHT, _WIDTH, 3), _BACK, np.uint8)
        canvas[: _VIEW[1], : _VIEW[0]] = self._camera_view(frame)
        self._draw_part_card(canvas)
        self._draw_gate(canvas, frame.t_s)
        return canvas

    def _camera_view(self, frame: Frame) -> Image:
        scale = _VIEW[0] / frame.image.shape[1]
        view = cv2.resize(frame.image, _VIEW, interpolation=cv2.INTER_AREA).astype(np.uint8)
        trigger = round(self._config.vision.trigger_x_px * scale)
        belt = self._config.simulator.belt
        gate = round(
            (self._config.vision.trigger_x_px + belt.speed_px_s * self._config.plc.gate_delay_s)
            * scale
        )
        for x, name, colour in ((trigger, "trigger", _WAIT), (gate, "reject gate", _TEXT)):
            cv2.line(view, (x, 34), (x, _VIEW[1] - 34), colour, 1, cv2.LINE_AA)
            _text(view, name, (x + 6, 52), 0.45, colour)
        assert self.pipeline is not None
        for track in self.pipeline.tracks:
            if track.state is TrackState.TENTATIVE:
                continue
            record = self._records.get(track.track_id)
            colour = _MUTED if record is None else _COLOURS[record.result.verdict]
            x0, y0, x1, y1 = (round(v * scale) for v in track.bbox_xyxy)
            cv2.rectangle(view, (x0, y0), (x1, y1), colour, 2, cv2.LINE_AA)
            label = f"track {track.track_id}"
            if record is not None:
                label += f"  {record.result.verdict.value}"
            cv2.rectangle(view, (x0, y0 - 22), (x0 + 11 * len(label), y0), colour, -1)
            _text(view, label, (x0 + 6, y0 - 6), 0.5, (20, 20, 20), 1)
        return view

    def _draw_part_card(self, canvas: Image) -> None:
        left = _VIEW[0] + 16
        cv2.rectangle(canvas, (_VIEW[0] + 8, 8), (_WIDTH - 8, _HEIGHT - 8), _CARD, -1)
        _text(canvas, "Latest inspected part", (left + 6, 38), 0.6, _TEXT)
        record = self._latest
        if record is None or record.inference is None:
            _text(canvas, "waiting", (left + 6, 70), 0.5, _MUTED)
            return
        crop = cv2.resize(record.crop.image, (270, 270), interpolation=cv2.INTER_AREA)
        view = overlay(record.crop.image, record.inference.anomaly_map, self._threshold)
        canvas[84 : 84 + 270, left + 6 : left + 276] = crop
        canvas[386 : 386 + 240, left + 21 : left + 261] = cv2.resize(view, (240, 240))
        result = record.result
        colour = _COLOURS[result.verdict]
        _text(canvas, f"part {result.part_id}", (left + 6, 70), 0.55, _MUTED)
        _text(canvas, result.verdict.value, (left + 200, 72), 0.8, colour, 2)
        _text(canvas, "anomaly map", (left + 6, 376), 0.45, _MUTED)
        score = record.inference.score
        top, right = 664, left + 276
        full = 2 * self._threshold
        cv2.rectangle(canvas, (left + 6, top), (right, top + 12), _BACK, -1)
        end = left + 6 + round(min(score / full, 1.0) * 270)
        cv2.rectangle(canvas, (left + 6, top), (end, top + 12), colour, -1)
        limit = left + 6 + 135
        cv2.line(canvas, (limit, top - 5), (limit, top + 17), _TEXT, 2)
        text = f"score {score:.2f}, threshold {self._threshold:.2f}"
        _text(canvas, text, (left + 6, top - 12), 0.45, _MUTED)

    def _draw_gate(self, canvas: Image, t_s: float) -> None:
        top = _VIEW[1]
        cv2.rectangle(canvas, (8, top + 8), (_VIEW[0], _HEIGHT - 8), _CARD, -1)
        _text(canvas, "PLC reject gate", (24, top + 38), 0.6, _TEXT)
        summary = f"passed {self.passed}   rejected {self.rejected}   line time {t_s:5.1f} s"
        _text(canvas, summary, (220, top + 38), 0.5, _MUTED)
        for k, decision in enumerate(self._gate):
            x = 24 + 76 * k
            colour = _OK if decision.passed else _NOK
            cv2.rectangle(canvas, (x, top + 56), (x + 66, top + 112), colour, 2, cv2.LINE_AA)
            _text(canvas, f"{decision.index}", (x + 8, top + 78), 0.5, _TEXT)
            word = "pass" if decision.passed else "reject"
            _text(canvas, word, (x + 8, top + 101), 0.42, colour)
        note = "Simulated camera, belt and PLC. Synthetic parts. PatchCore on ONNX Runtime."
        _text(canvas, note, (24, _HEIGHT - 24), 0.45, _MUTED)


def run_demo(config: DemoConfig) -> dict[str, int]:
    """Write the video and return what happened at the reject gate."""
    bundle = load_bundle(config.bundle)
    if bundle.meta.data_source != "synthetic":
        raise ValueError("demo videos are made from synthetic parts only (decision D-019)")
    simulator = SimulatorConfig(
        seed=config.seed,
        duration_s=config.duration_s,
        defects=DefectConfig(rate=config.defect_rate),
        drift=DriftConfig(noise_std=0.0),  # sensor noise makes videos large and adds nothing
    )
    line = LineConfig(simulator=simulator)
    clock = SimulatedClock()
    demo = _DemoLine(line, clock, bundle.meta.threshold)
    pipeline = build_pipeline(line, bundle, demo, clock, observers=[demo], threaded=False)
    demo.pipeline = pipeline
    config.out.parent.mkdir(parents=True, exist_ok=True)
    fourcc, fps = cv2.VideoWriter.fourcc(*"mp4v"), line.simulator.camera.fps
    writer = cv2.VideoWriter(str(config.out), fourcc, fps, (_WIDTH, _HEIGHT))
    if not writer.isOpened():
        raise OSError(f"cannot write {config.out}; the demo writes mp4 files")

    def record(frame: Frame) -> None:
        writer.write(demo.draw(frame))

    try:
        drive(line, pipeline, clock, live=False, on_trigger=demo.on_trigger, on_frame=record)
    finally:
        writer.release()
    return {"passed": demo.passed, "rejected": demo.rejected}
