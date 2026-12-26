"""Latency and accuracy of model bundles, and a real-time run of the simulated line."""

import logging
import tempfile
from collections.abc import Sequence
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
from lineguard.parallel import worker_pool
from lineguard.pipeline import RunReport, run_line
from lineguard.reporting import markdown_table, percentiles, write_report
from lineguard.runtime import BundleInspector, Inference, load_bundle
from lineguard.simulator import build_provider

logger = logging.getLogger(__name__)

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

ROUNDS = 3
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


def time_bundles(
    settings: Sequence[tuple[Path, int]],
    crops: Sequence[NDArray[np.uint8]],
    parts: int,
    warmup: int,
) -> list[dict[str, Any]]:
    """Time ``(bundle, threads)`` settings in turns.

    Clock speed and temperature change over minutes. With several short rounds instead of
    one long run per setting, such a change affects all settings alike.
    """
    rounds: list[list[list[Inference]]] = [[] for _ in settings]
    skipped = -(-warmup // ROUNDS)
    count = -(-parts // ROUNDS)
    for k in range(ROUNDS):
        for setting, (path, threads) in enumerate(settings):
            inspector = BundleInspector(load_bundle(path), threads)
            runs = [inspector.infer(crops[i % len(crops)]) for i in range(skipped + count)]
            rounds[setting].append(runs[skipped:])
        logger.info("timing round %d of %d done", k + 1, ROUNDS)
    results = []
    for own in rounds:
        kept = [r for part in own for r in part]
        medians = [float(np.median([r.extract_ms for r in part])) for part in own]
        results.append(
            {
                "extract": percentiles([r.extract_ms for r in kept]),
                "extract_p50_range": [min(medians), max(medians)],
                "score": percentiles([r.score_ms for r in kept]),
                "total": percentiles([r.extract_ms + r.score_ms for r in kept]),
            }
        )
    return results


def _line_config(config: BenchConfig, source: str, parts: int) -> LineConfig:
    """Belt run that triggers ``parts`` parts, showing the parts the bundle was built for."""
    simulator = SimulatorConfig(
        seed=config.seed,
        parts=PartSourceConfig(
            kind="synthetic" if source == "synthetic" else "dataset",
            root=config.root,
            category=config.category,
            split_seed=config.seed,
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


def _distinct_images(line: LineConfig, report: RunReport) -> dict[str, int]:
    """Dataset images are drawn with replacement, so there are fewer images than parts."""
    provider = build_provider(line.simulator)
    seen: dict[int, set[str]] = {0: set(), 1: set()}
    for part_id, label in report.true_labels.items():
        seen[label].add(provider.get(part_id).source)
    return {"good": len(seen[0]), "defective": len(seen[1])}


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
        with worker_pool(2) as pool:
            jobs = [
                pool.submit(_build, config, v, work / v.name, work / "crops.npy") for v in variants
            ]
            for job in jobs:
                job.result()

        # Everything from here on is timed, so it runs strictly one after the other.
        settings = [(variant, threads) for variant in variants for threads in config.threads]
        times = time_bundles(
            [(work / v.name, threads) for v, threads in settings],
            crops[len(train) :],
            config.variant_parts,
            config.warmup,
        )
        rows = []
        for (variant, threads), latency in zip(settings, times, strict=True):
            bundle = load_bundle(work / variant.name)
            rows.append(
                {
                    "backbone": variant.backbone,
                    "precision": variant.precision,
                    "ratio": variant.ratio,
                    "threads": threads,
                    "bank_size": bundle.meta.bank_size,
                    "extractor_mb": (bundle.path / "extractor.onnx").stat().st_size / 1e6,
                    "evaluation": bundle.meta.evaluation,
                    "latency_ms": latency,
                }
            )
        reference = work / _Variant(config.backbones[0], "fp32", config.ratios[-1]).name
        offline = run_line(
            _line_config(config, source, config.parts + config.warmup),
            reference,
            warmup_parts=config.warmup,
        )
        live_config = _line_config(config, source, config.live_parts)
        live = run_line(live_config, reference, live=True)
        images = _distinct_images(live_config, live)

    results = {
        "variants": rows,
        "warmup": config.warmup,
        "parts": config.parts,
        "pipeline": _summary(offline),
        "live": _summary(live) | {"distinct_images": images},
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
    """Each precision at its own best thread count: nobody would deploy the slower one."""
    header = ["backbone", "coreset", "AUROC FP32", "AUROC INT8", "difference"]
    header += ["extract FP32 (ms)", "extract INT8 (ms)", "speed-up", "size FP32 / INT8 (MB)"]

    def p50(row: dict[str, Any]) -> float:
        return float(row["latency_ms"]["extract"]["p50"])

    def cell(row: dict[str, Any]) -> str:
        low, high = row["latency_ms"]["extract_p50_range"]
        threads = "1 thread" if row["threads"] == 1 else f"{row['threads']} threads"
        return f"{p50(row):.1f} ({low:.1f} to {high:.1f}), {threads}"

    body: list[list[Any]] = []
    for backbone, ratio in dict.fromkeys((r["backbone"], r["ratio"]) for r in rows):
        same = [r for r in rows if (r["backbone"], r["ratio"]) == (backbone, ratio)]
        fp32, int8 = (min((r for r in same if r["precision"] == p), key=p50) for p in PRECISIONS)
        auc, auc8 = (r["evaluation"]["image_auroc_full_test"] for r in (fp32, int8))
        body.append(
            [
                *(backbone, f"{ratio:.0%}", auc, auc8, f"{auc8 - auc:+.4f}"),
                *(cell(fp32), cell(int8), f"{p50(fp32) / p50(int8):.2f}x"),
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
Each row is {config.variant_parts} parts after {config.warmup} warm-up parts, measured in
{ROUNDS} rounds in which all rows take turns.

{_latency_table(rows)}

## INT8 against FP32

INT8 applies to the extractor only. Bank and threshold are rebuilt for it. Each precision is
shown with the thread count that suits it best. In brackets: lowest and highest median of the
{ROUNDS} timing rounds. A speed-up below 1 means that INT8 is slower.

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
- Verdicts against ground truth: {live["confusion"]}. These parts show
  {live["distinct_images"]["good"]} different good and {live["distinct_images"]["defective"]}
  different defective parts from the evaluation half, so this line tests the system. The
  accuracy is in the table above.

{_stage_table(live["latency_ms"])}
"""
