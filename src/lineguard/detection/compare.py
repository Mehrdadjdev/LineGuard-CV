"""Classical against trained detector on the same simulated scenes."""

import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lineguard.config import DetectorConfig
from lineguard.detection.base import Detection, Detector, box_iou
from lineguard.detection.classical import ClassicalDetector
from lineguard.detection.dataset import Scene, SceneConfig, scenes
from lineguard.detection.learned import LearnedDetector
from lineguard.reporting import markdown_table, percentiles, write_report

_TEST_SEED_OFFSET = 7_000_000

SCENARIOS: dict[str, SceneConfig] = {
    "nominal": SceneConfig((1.0, 1.0), 0.0, 2.0, 0, vary_world=False),
    "half drift": SceneConfig((0.8, 0.8), 1.5, 2.0, 0, vary_world=False),
    "full drift": SceneConfig((0.6, 0.6), 3.0, 2.0, 0, vary_world=False),
    "foreign objects": SceneConfig((1.0, 1.0), 0.0, 2.0, 4, vary_world=False),
}


@dataclass(frozen=True)
class DetectionScore:
    carriers: int
    recall: float
    precision: float
    average_precision: float
    centre_error_px: float | None  # median over matched carriers
    corner_rate: float  # matched carriers with a corner quad, needed for the crop


def _ignored(detection: Detection, scene: Scene) -> bool:
    """Carriers cut by the border are neither required nor counted as mistakes."""
    return any(box_iou(detection.bbox_xyxy, tuple(map(float, b))) >= 0.5 for b in scene.partial)


def average_precision(hits: Sequence[tuple[float, bool]], total: int) -> float:
    """Area under the precision-recall curve with interpolated precision."""
    if total == 0 or not hits:
        return 0.0
    ordered = sorted(hits, key=lambda h: -h[0])
    correct = np.cumsum([hit for _, hit in ordered])
    precision = correct / np.arange(1, len(ordered) + 1)
    recall = correct / total
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * envelope))


def score_detections(
    results: Sequence[Sequence[Detection]], truth: Sequence[Scene]
) -> DetectionScore:
    """Greedy matching at IoU 0.5, best score first."""
    hits: list[tuple[float, bool]] = []
    errors: list[float] = []
    corners = total = 0
    for detections, scene in zip(results, truth, strict=True):
        boxes = [tuple(map(float, b)) for b in scene.boxes]
        total += len(boxes)
        free = set(range(len(boxes)))
        for detection in sorted(detections, key=lambda d: -d.score):
            overlaps = {k: box_iou(detection.bbox_xyxy, boxes[k]) for k in free}
            best = max(overlaps, key=lambda k: overlaps[k], default=None)
            if best is not None and overlaps[best] >= 0.5:
                free.discard(best)
                hits.append((detection.score, True))
                a, b = detection.bbox_xyxy, boxes[best]
                errors.append(
                    float(np.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2)
                )
                corners += detection.quad is not None
            elif not _ignored(detection, scene):
                hits.append((detection.score, False))
    found = len(errors)
    return DetectionScore(
        carriers=total,
        recall=found / total if total else 0.0,
        precision=found / len(hits) if hits else 1.0,
        average_precision=average_precision(hits, total),
        centre_error_px=float(np.median(errors)) if errors else None,
        corner_rate=corners / found if found else 0.0,
    )


def _detectors(models: Sequence[Path], threads: int = 0) -> dict[str, Detector]:
    detectors: dict[str, Detector] = {"classical": ClassicalDetector(DetectorConfig())}
    for model in models:
        trained = LearnedDetector(DetectorConfig(kind="learned", model=model), threads)
        detectors[f"trained {trained.meta.input_width}x{trained.meta.input_height}"] = trained
    if len(detectors) != len(models) + 1:
        raise ValueError("the trained detectors must have different input sizes")
    return detectors


def _run_scenario(
    config: SceneConfig, models: Sequence[Path], count: int, seed: int
) -> dict[str, DetectionScore]:
    detectors = _detectors(models, threads=1)
    results: dict[str, list[list[Detection]]] = {name: [] for name in detectors}
    truth = []
    for scene in scenes(seed, count, config):
        for name, detector in detectors.items():
            results[name].append(detector.detect(scene.image))
        truth.append(replace(scene, image=np.empty((0, 0, 3), np.uint8)))  # labels only
    return {name: score_detections(found, truth) for name, found in results.items()}


def _latency(
    detector: Detector, images: Sequence[NDArray[np.uint8]], frames: int
) -> dict[str, float]:
    times = []
    for k in range(frames + 20):
        start = time.perf_counter()
        detector.detect(images[k % len(images)])
        times.append((time.perf_counter() - start) * 1e3)
    return percentiles(times[20:])


def run_comparison(models: Sequence[Path], count: int, seed: int, out_dir: Path) -> Path:
    with ProcessPoolExecutor(max_workers=len(SCENARIOS)) as pool:
        jobs = {
            name: pool.submit(_run_scenario, config, models, count, seed + _TEST_SEED_OFFSET)
            for name, config in SCENARIOS.items()
        }
        scores = {name: job.result() for name, job in jobs.items()}
    results: dict[str, Any] = {
        "scenes": count,
        "scenarios": {n: {d: asdict(v) for d, v in s.items()} for n, s in scores.items()},
        "latency_ms": {},
    }
    rows = [
        [
            *(scenario, name, score.carriers, score.recall, score.precision),
            *(score.average_precision, score.centre_error_px, score.corner_rate),
        ]
        for scenario, by_detector in scores.items()
        for name, score in by_detector.items()
    ]
    images = [s.image for s in scenes(seed + _TEST_SEED_OFFSET, 32, SCENARIOS["nominal"])]
    for name, detector in _detectors(models).items():  # timed alone, after the pool is done
        results["latency_ms"][name] = _latency(detector, images, 300)
    latency = [[k, v["p50"], v["p95"], v["p99"]] for k, v in results["latency_ms"].items()]
    header = ["scenario", "detector", "carriers", "recall", "precision", "AP at IoU 0.5"]
    header += ["centre error (px, median)", "with corners"]
    return write_report(
        out_dir,
        "detector_comparison",
        title="Classical against trained carrier detector",
        data_source="synthetic",
        command=f"lineguard detector-compare --model {' '.join(map(str, models))} "
        f"--scenes {count} --seed {seed}",
        seed=seed,
        results=results,
        body=f"""
{count} simulated scenes per scenario, none of them used for training. All detectors see
the same images. The trained ones learned from the same simulator, so these numbers
say nothing about a real camera.

Drift means lighting gain 0.8 with blur up to sigma 1.5 (half) and gain 0.6 with blur up
to sigma 3 (full). Foreign objects are up to four sheets, discs or tools per image. They lie
under the carriers and may touch them.

{markdown_table(header, rows)}

"With corners" is the share of found carriers whose corner quad could be fitted. A part
without corners is not cropped, gets no result, and the PLC rejects it.

## Latency of the detection step (ms per frame, CPU)

{markdown_table(["detector", "p50", "p95", "p99"], latency)}
""",
    )
