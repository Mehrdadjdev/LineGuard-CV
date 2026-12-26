"""Accuracy and latency of the deployed model by network input size (decision D-035)."""

import logging
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.calibration import recall_target_threshold
from lineguard.anomaly.evaluate import (
    RECALL_TARGET,
    SPLITS,
    deployed_metrics,
    detect_data_source,
)
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import auroc, bootstrap_interval, fpr_at_recall, threshold_metrics
from lineguard.data import load_image, scan_category
from lineguard.data.splits import calibration_evaluation_splits
from lineguard.export.bench import ROUNDS, time_bundles
from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.parallel import worker_pool
from lineguard.reporting import DataSource, markdown_table, write_report
from lineguard.runtime import BundleInspector

logger = logging.getLogger(__name__)

IMAGES: tuple[Literal["belt", "original"], ...] = ("belt", "original")


@dataclass(frozen=True)
class InputSizeConfig:
    root: Path
    category: str
    backbones: tuple[str, ...] = ("resnet18", "wide_resnet50_2")
    sizes: tuple[int, ...] = (224, 320, 384)
    ratio: float = 0.1
    max_bank: int = 20_000
    threads: int = 4
    timed_parts: int = 90
    warmup: int = 15
    repeats: int = SPLITS
    n_resamples: int = 1000
    seed: int = 0
    pretrained: bool = True

    @property
    def command(self) -> str:
        return (
            f"lineguard input-size --data {self.root} --category {self.category} "
            f"--backbones {' '.join(self.backbones)} --sizes {' '.join(map(str, self.sizes))} "
            f"--max-bank {self.max_bank} --seed {self.seed}"
        )


def build_and_score(
    config: InputSizeConfig, backbone: str, size: int, belt_crops: Path | None, out: Path
) -> tuple[int, NDArray[np.float32]]:
    """Build one bundle and score the test images with it. Returns bank size and scores."""
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    if belt_crops is None:
        images = [load_image(s.image_path) for s in train + tests]
    else:
        images = list(np.load(belt_crops))
    bundle = build_line_bundle(
        BuildConfig(
            root=config.root,
            category=config.category,
            out=out,
            backbone=backbone,
            ratio=config.ratio,
            seed=config.seed,
            pretrained=config.pretrained,
            input_size=size,
            max_bank=config.max_bank,
        ),
        crops=images,
    )
    inspector = BundleInspector(bundle, config.threads)
    scores = [inspector.infer(image).score for image in images[len(train) :]]
    return bundle.meta.bank_size, np.array(scores, np.float32)


def judge(
    config: InputSizeConfig,
    labels: NDArray[np.int64],
    defect_types: Sequence[str],
    scores: NDArray[np.float32],
) -> dict[str, Any]:
    """Every figure of one bundle that follows from its scores of the test images."""
    return {
        "image_auroc": auroc(labels, scores),
        "image_auroc_ci95": bootstrap_interval(
            auroc, labels, scores, config.n_resamples, config.seed
        ),
        "fpr_at_95_recall": fpr_at_recall(labels, scores, 0.95),
        "deployed": deployed_metrics(
            labels,
            defect_types,
            scores,
            repeats=config.repeats,
            seed=config.seed,
            n_resamples=config.n_resamples,
        ),
        "scores": [round(float(s), 5) for s in scores],
    }


def choose_size(
    scores: Mapping[int, NDArray[np.float32]],
    labels: NDArray[np.int64],
    defect_types: Sequence[str],
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Choose size and threshold on one half of the test set, judge both on the other half.

    The size with the highest AUROC wins, the smaller one if two are equal. ``rejected`` is, for
    every part, the share of the splits with this part in the evaluation half that reject it.
    """
    chosen, runs = [], []
    judged, rejected = np.zeros(len(labels)), np.zeros(len(labels))
    for calibration, evaluation in calibration_evaluation_splits(defect_types, repeats, seed):
        truth = labels[calibration]
        size = max(sorted(scores), key=lambda s: auroc(truth, scores[s][calibration]))
        own = scores[size]
        threshold = recall_target_threshold(own[calibration], truth, RECALL_TARGET)
        metrics = threshold_metrics(labels[evaluation], own[evaluation], threshold)
        chosen.append(size)
        judged[evaluation] += 1
        rejected[evaluation] += own[evaluation] >= threshold
        runs.append(metrics | {"image_auroc": auroc(labels[evaluation], own[evaluation])})
    keys = ("image_auroc", "recall", "false_reject_rate")
    means: dict[str, Any] = {key: float(np.mean([run[key] for run in runs])) for key in keys}
    low, high = np.quantile([run["false_reject_rate"] for run in runs], [0.1, 0.9])
    return means | {
        "false_reject_rate_p10_p90": (float(low), float(high)),
        "chosen": {str(size): chosen.count(size) for size in sorted(scores)},
        "rejected": [
            round(float(r / n), 4) if n else None for r, n in zip(rejected, judged, strict=True)
        ],
    }


def run_input_size_study(config: InputSizeConfig, out_dir: Path) -> Path:
    """Build every variant, judge it, time the belt variants and write the report."""
    source = detect_data_source(config.root, config.category)
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    labels = np.array([s.label for s in tests], np.int64)
    defect_types = [s.defect_type for s in tests]
    variants = [(b, i, s) for b in config.backbones for i in IMAGES for s in config.sizes]
    crops = capture_crops(train + tests, seed=config.seed)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        np.save(work / "crops.npy", np.stack(crops))
        with worker_pool(2) as pool:
            jobs = [
                pool.submit(
                    build_and_score,
                    config,
                    backbone,
                    size,
                    work / "crops.npy" if images == "belt" else None,
                    work / f"{backbone}-{images}-{size}",
                )
                for backbone, images, size in variants
            ]
            for (backbone, images, size), job in zip(variants, jobs, strict=True):
                bank_size, scores = job.result()
                logger.info("%s, %s images, %d px done", backbone, images, size)
                rows.append(
                    {
                        "backbone": backbone,
                        "images": images,
                        "input_size": size,
                        "bank_size": bank_size,
                    }
                    | judge(config, labels, defect_types, scores)
                )
        # Timing needs the machine for itself, so it starts after the pool has ended.
        belt = [row for row in rows if row["images"] == "belt"]
        times = time_bundles(
            [(work / f"{r['backbone']}-belt-{r['input_size']}", config.threads) for r in belt],
            crops[len(train) :],
            config.timed_parts,
            config.warmup,
        )
        for row, latency in zip(belt, times, strict=True):
            row["latency_ms"] = latency
    return write_study(config, out_dir, source, rows, labels, defect_types, crops[0].shape[0])


def write_study(
    config: InputSizeConfig,
    out_dir: Path,
    source: DataSource,
    rows: list[dict[str, Any]],
    labels: NDArray[np.int64],
    defect_types: Sequence[str],
    crop_px: int,
) -> Path:
    """Everything that follows from the stored scores and times."""
    selection = []
    for backbone in config.backbones:
        for images in IMAGES:
            own = {
                row["input_size"]: np.array(row["scores"], np.float32)
                for row in rows
                if (row["backbone"], row["images"]) == (backbone, images)
            }
            result = choose_size(own, labels, defect_types, config.repeats, config.seed)
            selection.append({"backbone": backbone, "images": images} | result)
    results = {
        "rows": rows,
        "selection": selection,
        "labels": labels.tolist(),
        "max_bank": config.max_bank,
        "threads": config.threads,
    }
    return write_report(
        out_dir,
        f"input_size_{source}_{config.category}",
        title=f"Network input size: {source} / {config.category}",
        data_source=source,
        command=config.command,
        seed=config.seed,
        results=results,
        body=_body(config, rows, selection, source, crop_px),
    )


ACCURACY_HEADER = ["image AUROC", "95% interval", "FPR at 95% recall"]
ACCURACY_HEADER += ["recall (middle 80%)", "false-reject rate (middle 80%)"]


def accuracy_cells(row: dict[str, Any]) -> list[Any]:
    """Table cells under ``ACCURACY_HEADER``."""

    def mean_and_range(key: str) -> str:
        low, high = row["deployed"][f"{key}_p10_p90"]
        return f"{row['deployed'][key]:.3f} ({low:.3f} to {high:.3f})"

    low, high = row["image_auroc_ci95"]
    return [
        *(row["image_auroc"], f"[{low:.3f}, {high:.3f}]", row["fpr_at_95_recall"]),
        *(mean_and_range("recall"), mean_and_range("false_reject_rate")),
    ]


def _accuracy_table(rows: list[dict[str, Any]]) -> str:
    header = ["backbone", "input", "bank", *ACCURACY_HEADER]
    return markdown_table(
        header,
        [[r["backbone"], r["input_size"], r["bank_size"], *accuracy_cells(r)] for r in rows],
    )


SELECTION_HEADER = ["input size, times chosen", "image AUROC", "recall"]
SELECTION_HEADER += ["false-reject rate (middle 80%)"]


def selection_cells(choice: dict[str, Any]) -> list[Any]:
    """Table cells under ``SELECTION_HEADER``."""
    low, high = choice["false_reject_rate_p10_p90"]
    return [
        ", ".join(f"{size}: {n}" for size, n in choice["chosen"].items() if n),
        *(choice["image_auroc"], choice["recall"]),
        f"{choice['false_reject_rate']:.3f} ({low:.3f} to {high:.3f})",
    ]


def _selection_table(selection: list[dict[str, Any]]) -> str:
    header = ["backbone", "images", *SELECTION_HEADER]
    return markdown_table(
        header,
        [[s["backbone"], s["images"], *selection_cells(s)] for s in selection],
    )


def _latency_table(rows: list[dict[str, Any]]) -> str:
    header = ["backbone", "input", "extract p50", "score p50", "total p50", "total p95"]
    return markdown_table(
        header,
        [
            [r["backbone"], r["input_size"]]
            + [r["latency_ms"][stage]["p50"] for stage in ("extract", "score", "total")]
            + [r["latency_ms"]["total"]["p95"]]
            for r in rows
        ],
    )


def _body(
    config: InputSizeConfig,
    rows: list[dict[str, Any]],
    selection: list[dict[str, Any]],
    source: DataSource,
    crop_px: int,
) -> str:
    belt = [r for r in rows if r["images"] == "belt"]
    original = [r for r in rows if r["images"] == "original"]
    any_run = rows[0]["deployed"]
    caveat = (
        "These are generated parts. They show that the study works, not how accurate it is.\n\n"
        if source == "synthetic"
        else ""
    )
    return f"""
{caveat}Every row is a complete bundle: memory bank from 80% of the good training parts
({config.ratio:.0%} coreset, at most {config.max_bank} entries), run with ONNX Runtime.
Recall and false-reject rate are measured at a threshold that is set for {RECALL_TARGET:.0%} recall
on one half of the test set and judged on the other half ({any_run["n_evaluation_good"]} good,
{any_run["n_evaluation_defective"]} defective): mean of
{config.repeats} random splits and, in brackets, the range of the middle 80% of them.

**Read with care.** The sizes are compared on the test set, so the best row is optimistic; the
section "Size chosen without the evaluation parts" removes this effect. With
this few good parts, one part changes the false-reject rate of a split by
{1 / any_run["n_evaluation_good"]:.3f}. A false-reject rate can only be compared between rows with
a similar recall; AUROC and FPR at 95% recall do not depend on a threshold.

## Crops from the simulated belt

The simulated camera shows a part with {crop_px} x {crop_px} pixels. A larger network input
enlarges this image: it adds no detail, but every patch covers a smaller area of the part.

{_accuracy_table(belt)}

## Original images of the dataset

What a camera with a higher resolution could give.

{_accuracy_table(original)}

## Size chosen without the evaluation parts

In every split, the size with the highest AUROC on the calibration half is used, and recall,
false-reject rate and AUROC come from the other half (means of {config.repeats} splits). This is
the honest figure for the whole procedure, the choice of the size included.

{_selection_table(selection)}

## Latency per part (ms)

Belt crops, {config.threads} threads on a laptop CPU, {config.timed_parts} parts after
{config.warmup} warm-up parts, in {ROUNDS} rounds in which all rows take turns.

{_latency_table(belt)}
"""
