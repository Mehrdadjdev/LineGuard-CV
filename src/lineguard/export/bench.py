"""Latency and accuracy of model bundles, and a real-time run of the simulated line."""

import tempfile
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.evaluate import detect_data_source
from lineguard.anomaly.inline import capture_crops
from lineguard.config import LineConfig, PartSourceConfig, SimulatorConfig
from lineguard.data import scan_category
from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.pipeline import RunReport, run_line
from lineguard.reporting import markdown_table, percentiles, write_report
from lineguard.runtime import BundleInspector, load_bundle

STAGES = (
    "detect",
    "track",
    "crop",
    "frame_loop",
    "extract",
    "score",
    "publish",
    "trigger_to_publish",
)

PRECISIONS: tuple[Literal["fp32", "int8"], ...] = ("fp32", "int8")


@dataclass(frozen=True)
class BenchConfig:
    root: Path
    category: str
    backbones: tuple[str, ...] = ("resnet18", "wide_resnet50_2")
    ratios: tuple[float, ...] = (0.01, 0.1)
    threads: tuple[int, ...] = (1, 4)
    parts: int = 500  # whole-pipeline run
    variant_parts: int = 150  # per row of the variant table
    warmup: int = 50
    live_parts: int = 120
    seed: int = 0
    pretrained: bool = True

    @property
    def command(self) -> str:
        return (
            f"lineguard bench --data {self.root} --category {self.category} "
            f"--backbones {' '.join(self.backbones)} --parts {self.parts} "
            f"--live-parts {self.live_parts} --seed {self.seed}"
        )


@dataclass(frozen=True)
class _Variant:
    backbone: str
    precision: Literal["fp32", "int8"]
    ratio: float

    @property
    def name(self) -> str:
        return f"{self.backbone}-{self.precision}-{self.ratio}"


def _build(config: BenchConfig, variant: _Variant, out: Path, crops: Path) -> None:
    build = BuildConfig(
        root=config.root,
        category=config.category,
        out=out,
        backbone=variant.backbone,
        ratio=variant.ratio,
        precision=variant.precision,
        seed=config.seed,
        pretrained=config.pretrained,
    )
    build_line_bundle(build, crops=list(np.load(crops)))


def _time_bundle(
    path: Path, crops: Sequence[NDArray[np.uint8]], threads: int, config: BenchConfig
) -> dict[str, Any]:
    inspector = BundleInspector(load_bundle(path), threads)
    runs = [
        inspector.infer(crops[i % len(crops)]) for i in range(config.warmup + config.variant_parts)
    ]
    kept = runs[config.warmup :]
    return {
        "extract": percentiles([r.extract_ms for r in kept]),
        "score": percentiles([r.score_ms for r in kept]),
        "total": percentiles([r.extract_ms + r.score_ms for r in kept]),
    }


def _line_config(config: BenchConfig, source: str, parts: int) -> LineConfig:
    """Belt run that triggers ``parts`` parts, showing the parts the bundle was built for."""
    simulator = SimulatorConfig(
        seed=config.seed,
        parts=PartSourceConfig(
            kind="synthetic" if source == "synthetic" else "dataset",
            root=config.root,
            category=config.category,
        ),
    )
    belt = simulator.belt
    travel = LineConfig().vision.trigger_x_px + belt.carrier_size_px / 2
    duration = (travel + (parts - 1) * belt.pitch_px) / belt.speed_px_s + 0.3
    return LineConfig(simulator=simulator.model_copy(update={"duration_s": duration}))


def _summary(report: RunReport) -> dict[str, Any]:
    return {
        "counters": report.counters,
        "dropped_frames": report.dropped_frames,
        "ground_truth_parts": len(report.true_labels),
        "parts_with_result": len(report.verdicts),
        "confusion": report.confusion,
        "latency_ms": report.latency_ms,
    }


def run_bench(config: BenchConfig, out_dir: Path) -> Path:
    """Build all variants, time them one after the other and write the report."""
    source = detect_data_source(config.root, config.category)
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    variants = [
        _Variant(backbone, precision, ratio)
        for backbone in config.backbones
        for precision in PRECISIONS
        for ratio in config.ratios
    ]
    crops = capture_crops(train + tests, seed=config.seed)
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        np.save(work / "crops.npy", np.stack(crops))
        with ProcessPoolExecutor(max_workers=2) as pool:
            jobs = [
                pool.submit(_build, config, v, work / v.name, work / "crops.npy") for v in variants
            ]
            for job in jobs:
                job.result()

        # Everything from here on is timed, so it runs strictly one after the other.
        rows = []
        for variant in variants:
            bundle = load_bundle(work / variant.name)
            for threads in config.threads:
                rows.append(
                    {
                        "backbone": variant.backbone,
                        "precision": variant.precision,
                        "ratio": variant.ratio,
                        "threads": threads,
                        "bank_size": bundle.meta.bank_size,
                        "extractor_mb": (bundle.path / "extractor.onnx").stat().st_size / 1e6,
                        "evaluation": bundle.meta.evaluation,
                        "latency_ms": _time_bundle(
                            bundle.path, crops[len(train) :], threads, config
                        ),
                    }
                )
        reference = work / _Variant(config.backbones[0], "fp32", config.ratios[-1]).name
        offline = run_line(
            _line_config(config, source, config.parts + config.warmup),
            reference,
            warmup_parts=config.warmup,
        )
        live = run_line(_line_config(config, source, config.live_parts), reference, live=True)

    results = {
        "variants": rows,
        "warmup": config.warmup,
        "parts": config.parts,
        "pipeline": _summary(offline),
        "live": _summary(live),
    }
    return write_report(
        out_dir,
        f"benchmark_{source}_{config.category}",
        title=f"Edge benchmark: {source} / {config.category}",
        data_source=source,
        command=config.command,
        seed=config.seed,
        results=results,
        body=_body(config, results, len(samples)),
    )


def _stage_table(latency: dict[str, dict[str, float]], skip: tuple[str, ...] = ()) -> str:
    rows = [
        [stage, int(latency[stage]["n"])] + [latency[stage][p] for p in ("p50", "p95", "p99")]
        for stage in STAGES
        if stage in latency and stage not in skip
    ]
    return markdown_table(["stage", "n", "p50", "p95", "p99"], rows)


def _latency_table(rows: list[dict[str, Any]]) -> str:
    header = ["backbone", "precision", "coreset", "bank", "threads"]
    header += ["extract p50", "score p50", "total p50", "total p95"]
    body = [
        [r["backbone"], r["precision"], f"{r['ratio']:.0%}", r["bank_size"], r["threads"]]
        + [r["latency_ms"][stage]["p50"] for stage in ("extract", "score", "total")]
        + [r["latency_ms"]["total"]["p95"]]
        for r in rows
    ]
    return markdown_table(header, body)


def _precision_table(rows: list[dict[str, Any]]) -> str:
    header = ["backbone", "coreset", "threads", "AUROC FP32", "AUROC INT8", "difference"]
    header += ["extract FP32 (ms)", "extract INT8 (ms)", "speed-up", "size FP32 / INT8 (MB)"]
    body: list[list[Any]] = []
    for fp32 in (r for r in rows if r["precision"] == "fp32"):
        same = ("backbone", "ratio", "threads")
        int8 = next(
            r for r in rows if r["precision"] == "int8" and all(r[k] == fp32[k] for k in same)
        )
        auc, auc8 = (r["evaluation"]["image_auroc_full_test"] for r in (fp32, int8))
        time, time8 = (r["latency_ms"]["extract"]["p50"] for r in (fp32, int8))
        body.append(
            [
                *(fp32["backbone"], f"{fp32['ratio']:.0%}", fp32["threads"], auc, auc8),
                *(f"{auc8 - auc:+.4f}", time, time8, f"{time / time8:.2f}x"),
                f"{fp32['extractor_mb']:.1f} / {int8['extractor_mb']:.1f}",
            ]
        )
    return markdown_table(header, body)


def _decision_table(rows: list[dict[str, Any]], threads: int) -> str:
    header = ["backbone", "precision", "coreset", "recall", "false-reject rate", "F1"]
    body = [
        [r["backbone"], r["precision"], f"{r['ratio']:.0%}"]
        + [r["evaluation"][k] for k in ("recall", "false_reject_rate", "f1")]
        for r in rows
        if r["threads"] == threads
    ]
    return markdown_table(header, body)


def _verdict(met: bool) -> str:
    return "met" if met else "not met"


def _body(config: BenchConfig, results: dict[str, Any], n_images: int) -> str:
    rows, offline, live = results["variants"], results["pipeline"], results["live"]
    loop = offline["latency_ms"]["frame_loop"]["p95"]
    decision = live["latency_ms"]["trigger_to_publish"]["p95"]
    uninspected = live["counters"].get("UNINSPECTED", 0)
    complete = live["ground_truth_parts"] == live["parts_with_result"] and not uninspected
    return f"""
CPU inference with ONNX Runtime on a laptop, not on an industrial PC. Belt, camera and
line are simulated. The bundles were built from {n_images} images sent down the simulated
belt (bank, threshold and evaluation as in the anomaly report).

## Inference latency per part (ms)

"extract" is preprocessing and backbone, "score" is the nearest-neighbour search and map.
Each row is {config.variant_parts} parts after {config.warmup} warm-up parts.

{_latency_table(rows)}

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. A speed-up
below 1 means that INT8 is slower.

{_precision_table(rows)}

## Decisions at the shipped threshold (evaluation half)

{_decision_table(rows, config.threads[0])}

## Whole pipeline, stage by stage (ms)

{config.backbones[0]}, FP32, {config.ratios[-1]:.0%} coreset, automatic thread count,
inspection inline, {config.parts} parts after {config.warmup} warm-up parts. Detect, track
and frame loop are per frame, the other stages per part.

{_stage_table(offline["latency_ms"], skip=("trigger_to_publish",))}

Design target NFR-10, frame loop p95 at most 20 ms: {_verdict(loop <= 20)} ({loop:.1f} ms).

## Real-time run (NFR-03)

{config.live_parts} parts at 60 parts per minute on the real clock, with the inspection in
its worker thread. The simulator renders its frames on the same CPU.

- Parts with a result: {live["parts_with_result"]} of {live["ground_truth_parts"]}.
  UNINSPECTED: {uninspected}. Dropped frames: {live["dropped_frames"]}.
- NFR-03, every part gets a result and none is UNINSPECTED: {_verdict(complete)}.
- Design target NFR-02, trigger to published result p95 at most 150 ms, without the PLC
  write: {_verdict(decision <= 150)} ({decision:.1f} ms).
- Verdicts against ground truth: {live["confusion"]}.

{_stage_table(live["latency_ms"])}
"""
