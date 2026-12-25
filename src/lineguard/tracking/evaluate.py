"""Compare the crop station with simulator ground truth."""

import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from lineguard.config import (
    BeltConfig,
    CameraConfig,
    DriftConfig,
    LineConfig,
    SimulatorConfig,
    VisionConfig,
)
from lineguard.detection import ClassicalDetector, Detector, Quad, quad_angle_deg
from lineguard.reporting import markdown_table, percentiles, write_report
from lineguard.simulator import ConveyorSimulator, build_provider
from lineguard.tracking.station import CropStation
from lineguard.tracking.tracker import TrackState


@dataclass(frozen=True)
class ScenarioResult:
    name: str
    n_frames: int
    n_parts: int  # ground-truth parts whose centre crossed the trigger line
    triggered_ids: list[int]
    matched_gt_ids: list[int]  # ground-truth part under each trigger, in trigger order
    identity_switches: int
    lost_tracks: int
    quad_iou_median: float
    quad_iou_min: float
    angle_error_max_deg: float

    @property
    def counts_match(self) -> bool:
        expected = list(range(self.n_parts))
        return self.triggered_ids == expected and self.matched_gt_ids == expected


def scenarios(n_parts: int, seed: int) -> dict[str, SimulatorConfig]:
    """Nominal, full drift and maximum jitter, long enough for ``n_parts`` triggers."""
    line = LineConfig()
    belt = line.simulator.belt
    travel = line.vision.trigger_x_px + belt.carrier_size_px / 2 + (n_parts - 1) * belt.pitch_px
    duration = travel / belt.speed_px_s + 0.5
    return {
        "nominal": SimulatorConfig(seed=seed, duration_s=duration),
        "full_drift": SimulatorConfig(
            seed=seed,
            duration_s=duration,
            drift=DriftConfig(ramp_s=duration / 2, brightness_gain_end=0.6, blur_sigma_end=3.0),
        ),
        "max_jitter": SimulatorConfig(
            seed=seed,
            duration_s=duration,
            camera=CameraConfig(jitter_px=2.0),
            belt=BeltConfig(pos_jitter_px=20.0, rot_jitter_deg=10.0),
        ),
    }


def quad_iou(a: Quad, b: Quad) -> float:
    pa, pb = np.array(a, np.float32), np.array(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    return float(inter / (cv2.contourArea(pa) + cv2.contourArea(pb) - inter))


def count_identity_switches(history: Iterable[dict[int, int]]) -> int:
    """Count changes in a sequence of ``{part_id: track_id}`` maps, one map per frame.

    A switch is a part that continues under another track, or a track that moves on to
    another part.
    """
    track_of: dict[int, int] = {}
    part_of: dict[int, int] = {}
    switches = 0
    for frame in history:
        for part, track in frame.items():
            if track_of.get(part, track) != track or part_of.get(track, part) != part:
                switches += 1
            track_of[part], part_of[track] = track, part
    return switches


def evaluate_scenario(
    name: str,
    config: SimulatorConfig,
    vision: VisionConfig | None = None,
    detector: Detector | None = None,
) -> ScenarioResult:
    """Run one scenario and score it. The station only receives image and time."""
    vision = vision or VisionConfig()
    station = CropStation(vision, detector or ClassicalDetector(vision.detector))
    crossed: set[int] = set()
    triggered, matched, ious, angle_errors = [], [], [], []
    history: list[dict[int, int]] = []
    n_frames = 0
    for frame in ConveyorSimulator(config, build_provider(config)):
        n_frames += 1
        crossed.update(p.part_id for p in frame.parts if p.cx >= vision.trigger_x_px)
        for crop in station.process(frame.image, frame.t_s):
            truth = max(frame.parts, key=lambda p, q=crop.quad: quad_iou(p.quad, q))  # type: ignore[misc]
            triggered.append(crop.part_id)
            matched.append(truth.part_id)
            ious.append(quad_iou(truth.quad, crop.quad))
            angle_errors.append(abs(quad_angle_deg(crop.quad) - truth.angle_deg))
        pairs = {}
        for track in station.tracks:
            if track.state is TrackState.CONFIRMED:
                near = [p for p in frame.parts if abs(p.cx - track.centre[0]) < p.size / 2]
                if near:
                    pairs[min(near, key=lambda p, t=track: abs(p.cx - t.centre[0])).part_id] = (  # type: ignore[misc]
                        track.track_id
                    )
        history.append(pairs)
    return ScenarioResult(
        name=name,
        n_frames=n_frames,
        n_parts=len(crossed),
        triggered_ids=triggered,
        matched_gt_ids=matched,
        identity_switches=count_identity_switches(history),
        lost_tracks=station.lost_tracks,
        quad_iou_median=float(np.median(ious)) if ious else 0.0,
        quad_iou_min=float(np.min(ious)) if ious else 0.0,
        angle_error_max_deg=float(np.max(angle_errors)) if angle_errors else 0.0,
    )


def measure_latency(config: SimulatorConfig, warmup: int = 30) -> dict[str, dict[str, float]]:
    """Per-frame detect and track times in milliseconds."""
    vision = VisionConfig()
    station = CropStation(vision, ClassicalDetector(vision.detector))
    detect_ms, track_ms, total_ms = [], [], []
    for frame in ConveyorSimulator(config, build_provider(config)):
        t0 = time.perf_counter()
        detections = station.detect(frame.image)
        t1 = time.perf_counter()
        fired = station.track(detections, frame.t_s)
        t2 = time.perf_counter()
        for part_id, track in fired:
            station.crop(frame.image, part_id, track, frame.t_s)
        t3 = time.perf_counter()
        if frame.index >= warmup:
            detect_ms.append((t1 - t0) * 1e3)
            track_ms.append((t2 - t1) * 1e3)
            total_ms.append((t3 - t0) * 1e3)
    return {
        "detect": percentiles(detect_ms),
        "track": percentiles(track_ms),
        "frame_loop": percentiles(total_ms),
    }


def run_tracking_report(n_parts: int, seed: int, out_dir: Path) -> list[ScenarioResult]:
    """Evaluate all scenarios in parallel, then measure latency alone on the machine."""
    configs = scenarios(n_parts, seed)
    with ProcessPoolExecutor(max_workers=len(configs)) as pool:
        futures = [pool.submit(evaluate_scenario, name, c) for name, c in configs.items()]
        results = [f.result() for f in futures]
    latency = measure_latency(configs["nominal"].model_copy(update={"duration_s": 20.0}))

    quality = markdown_table(
        ["scenario", "parts", "triggered", "ids correct", "identity switches",
         "quad IoU median", "quad IoU min", "max angle error (deg)"],
        [
            [r.name, r.n_parts, len(r.triggered_ids), "yes" if r.counts_match else "NO",
             r.identity_switches, r.quad_iou_median, r.quad_iou_min, r.angle_error_max_deg]
            for r in results
        ],
    )  # fmt: skip
    speed = markdown_table(
        ["stage", "p50 (ms)", "p95 (ms)", "p99 (ms)"],
        [[stage, v["p50"], v["p95"], v["p99"]] for stage, v in latency.items()],
    )
    write_report(
        out_dir,
        "tracking",
        title="Detection and tracking against simulator ground truth",
        data_source="synthetic",
        command=f"lineguard track-eval --parts {n_parts} --seed {seed} --out {out_dir}",
        seed=seed,
        results={"scenarios": [asdict(r) for r in results], "latency_ms": latency},
        body=f"## Tracking quality\n\n{quality}\n\n"
        "Scenarios: `full_drift` ramps to 60% brightness and a blur of 3 px over the first half; "
        "`max_jitter` adds 2 px camera shake, 20 px lateral and 10 degree rotation offsets.\n\n"
        f"## Latency per 1280 x 720 frame\n\n{speed}",
    )
    return results
