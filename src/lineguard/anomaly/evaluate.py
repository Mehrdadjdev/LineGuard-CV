"""Offline and in-line evaluation of the anomaly model (design doc, section 4.2)."""

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.calibration import normal_quantile_threshold, recall_target_threshold
from lineguard.anomaly.coreset import greedy_coreset
from lineguard.anomaly.extractor import PatchExtractor, create_extractor, extract, pick_device
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import (
    auroc,
    bootstrap_interval,
    exact_interval,
    fpr_at_recall,
    threshold_metrics,
)
from lineguard.anomaly.scorer import Scorer, score
from lineguard.data import DATASET_MARKER, load_image, scan_category
from lineguard.data.splits import bank_validation_split, calibration_evaluation_splits
from lineguard.reporting import DataSource, markdown_table, write_report
from lineguard.runtime.preprocess import PreprocessSpec, crop_mask

logger = logging.getLogger(__name__)

FloatArray = NDArray[np.float32]
RECALL_TARGET = 0.99
ALLOWED_FALSE_REJECTS = (0.01, 0.05)

# Roth et al., CVPR 2022, tables S1 and S2, row "PatchCore-10%" (WideResNet-50-2, 224 px).
PUBLISHED = {
    ("mvtec", "metal_nut"): {"image_auroc": 1.000, "pixel_auroc": 0.984},
    ("mvtec", "screw"): {"image_auroc": 0.970, "pixel_auroc": 0.994},
}
GOOD_ONLY_HEADER = (
    "backbone",
    "allowed false rejects",
    "good parts used",
    "recall",
    "95% interval",
    "false-reject rate",
    "95% interval",
)
PUBLISHED_BACKBONE = "wide_resnet50_2"
PUBLISHED_TOLERANCE = 0.02


# Random halvings of the test set. Five gave false-reject rates that were off by a factor of
# two on small test sets (decision D-037).
SPLITS = 200


@dataclass(frozen=True)
class EvaluationConfig:
    root: Path
    category: str
    backbones: tuple[str, ...] = ("resnet18", "wide_resnet50_2")
    ratios: tuple[float, ...] = (0.01, 0.1, 0.25)
    main_ratio: float = 0.1
    seed: int = 0
    device: str = "auto"
    pretrained: bool = True
    repeats: int = SPLITS
    n_resamples: int = 1000


@dataclass(frozen=True)
class _TestSet:
    labels: NDArray[np.int64]
    defect_types: list[str]
    masks: NDArray[np.uint8]  # (N, 224, 224), 0 or 1


def detect_data_source(root: Path, category: str) -> DataSource:
    """Generated data carry a marker file, MVTec AD its own readme. Anything else is refused."""
    base = root / category
    marker, readme = base / DATASET_MARKER, base / "readme.txt"
    if marker.is_file():
        return cast(DataSource, json.loads(marker.read_text(encoding="utf-8"))["data_source"])
    if readme.is_file() and "MVTec" in readme.read_text(encoding="utf-8", errors="replace"):
        return "mvtec"
    raise ValueError(
        f"cannot tell where {base} comes from: neither {DATASET_MARKER} nor the MVTec AD "
        "readme.txt is present, and a report must state its data source"
    )


def build_bank(
    features: FloatArray,
    ratio: float,
    seed: int,
    order: NDArray[np.int64] | None = None,
    max_size: int | None = None,
) -> FloatArray:
    """Coreset memory bank from ``(images, patches, channels)`` features."""
    flat = features.reshape(-1, features.shape[-1])
    n_select = max(1, int(ratio * len(flat)))
    if max_size is not None:
        n_select = min(n_select, max_size)
    if order is None:
        order = greedy_coreset(flat, n_select, seed=seed)
    return flat[order[:n_select]]


def _load_masks(paths: Sequence[Path | None], spec: PreprocessSpec) -> NDArray[np.uint8]:
    masks = np.zeros((len(paths), spec.crop, spec.crop), np.uint8)
    for i, path in enumerate(paths):
        if path is not None:
            raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f"cannot read mask: {path}")
            masks[i] = crop_mask(raw.astype(np.uint8), spec) > 0
    return masks


def _ranking_metrics(
    test: _TestSet, scores: FloatArray, maps: FloatArray, config: EvaluationConfig
) -> dict[str, Any]:
    return {
        "image_auroc": auroc(test.labels, scores),
        "image_auroc_ci95": bootstrap_interval(
            auroc, test.labels, scores, config.n_resamples, config.seed
        ),
        "pixel_auroc": auroc(test.masks.ravel(), maps.ravel()),
    }


def deployed_metrics(
    labels: NDArray[np.int64],
    defect_types: Sequence[str],
    scores: FloatArray,
    *,
    repeats: int,
    seed: int,
    n_resamples: int,
) -> dict[str, Any]:
    """Threshold from one half of the test set, metrics from the other half."""
    runs = []
    splits = calibration_evaluation_splits(defect_types, repeats, seed)
    for calibration, evaluation in splits:
        threshold = recall_target_threshold(scores[calibration], labels[calibration], RECALL_TARGET)
        metrics = threshold_metrics(labels[evaluation], scores[evaluation], threshold)
        runs.append({"threshold": threshold, **metrics})
    calibration, evaluation = splits[0]
    first = runs[0]["threshold"]
    result: dict[str, Any] = {
        key: float(np.mean([run[key] for run in runs]))
        for key in ("recall", "false_reject_rate", "f1")
    }
    for key in ("recall", "false_reject_rate"):
        low, high = np.quantile([run[key] for run in runs], [0.1, 0.9])
        result[f"{key}_p10_p90"] = (float(low), float(high))
    result["n_splits"] = repeats
    result["threshold"] = first
    result["first_split"] = runs[0]
    truth, rejected = labels[evaluation], scores[evaluation] >= first
    for key, label in (("recall", 1), ("false_reject_rate", 0)):
        own = rejected[truth == label]
        result[f"{key}_ci95_rep0"] = exact_interval(int(own.sum()), len(own))
    result["f1_ci95_rep0"] = bootstrap_interval(
        lambda y, s: threshold_metrics(y, s, first)["f1"],
        truth,
        scores[evaluation],
        n_resamples,
        seed,
    )
    result["n_calibration_defective"] = int(labels[calibration].sum())
    result["n_evaluation_defective"] = int(labels[evaluation].sum())
    result["n_evaluation_good"] = int((labels[evaluation] == 0).sum())
    return result


def _deployed(
    test: _TestSet, scores: FloatArray, config: EvaluationConfig, repeats: int
) -> dict[str, Any]:
    return deployed_metrics(
        test.labels,
        test.defect_types,
        scores,
        repeats=repeats,
        seed=config.seed,
        n_resamples=config.n_resamples,
    )


def _good_only_metrics(test: _TestSet, scores: FloatArray, normal: FloatArray) -> list[Any]:
    """Threshold from held-out good training parts, judged on the full test set."""
    rows = []
    for allowed in ALLOWED_FALSE_REJECTS:
        threshold = normal_quantile_threshold(normal, allowed)
        row: dict[str, Any] = {
            "allowed_false_reject_rate": allowed,
            "threshold": threshold,
            "n_validation": len(normal),
            **threshold_metrics(test.labels, scores, threshold),
        }
        for key, label in (("recall", 1), ("false_reject_rate", 0)):
            rejected = scores[test.labels == label] >= threshold
            row[f"{key}_ci95"] = exact_interval(int(rejected.sum()), len(rejected))
        rows.append(row)
    return rows


class _BackboneRun:
    """All builds of one backbone; features are extracted once and reused."""

    def __init__(self, backbone: str, config: EvaluationConfig, device: str) -> None:
        self.config = config
        self.device = device
        self.extractor: PatchExtractor = create_extractor(backbone, config.pretrained, config.seed)

    def features(self, images: Sequence[NDArray[np.uint8]]) -> FloatArray:
        return extract(self.extractor, images, self.device)

    def evaluate(self, bank: FloatArray, features: FloatArray) -> tuple[FloatArray, FloatArray]:
        return score(Scorer(bank), features, self.device)


def _evaluate_backbone(
    backbone: str,
    config: EvaluationConfig,
    device: str,
    offline: tuple[list[NDArray[np.uint8]], list[NDArray[np.uint8]]],
    inline: tuple[list[NDArray[np.uint8]], list[NDArray[np.uint8]]],
    bank_index: list[int],
    validation_index: list[int],
    test: _TestSet,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run = _BackboneRun(backbone, config, device)
    train_features, test_features = run.features(offline[0]), run.features(offline[1])
    flat = train_features.reshape(-1, train_features.shape[-1])

    # One nested selection at the largest ratio serves the whole ablation.
    largest = max(1, int(max(*config.ratios, config.main_ratio) * len(flat)))
    order = greedy_coreset(flat, largest, seed=config.seed)
    ablation = []
    protocol: dict[str, Any] = {}
    for ratio in sorted({*config.ratios, config.main_ratio}):
        bank = build_bank(train_features, ratio, config.seed, order)
        metrics = _ranking_metrics(test, *run.evaluate(bank, test_features), config)
        ablation.append(
            {"backbone": backbone, "selection": "greedy", "ratio": ratio, "bank": len(bank)}
            | metrics
        )
        if ratio == config.main_ratio:
            protocol = metrics | {"bank": len(bank)}
    rng = np.random.default_rng(config.seed)
    smallest = min(config.ratios)
    random_order = rng.choice(len(flat), size=max(1, int(smallest * len(flat))), replace=False)
    random_bank = build_bank(train_features, smallest, config.seed, random_order)
    ablation.append(
        {"backbone": backbone, "selection": "random", "ratio": smallest, "bank": len(random_bank)}
        | _ranking_metrics(test, *run.evaluate(random_bank, test_features), config)
    )

    bank = build_bank(train_features[bank_index], config.main_ratio, config.seed)
    scores, maps = run.evaluate(bank, test_features)
    deployment = _ranking_metrics(test, scores, maps, config) | {"bank": len(bank)}
    result: dict[str, Any] = {
        "protocol": protocol,
        "deployment": deployment,
        "roc_operating_points": {
            "fpr_at_99_recall": fpr_at_recall(test.labels, scores, 0.99),
            "fpr_at_95_recall": fpr_at_recall(test.labels, scores, 0.95),
        },
        "deployed_threshold": _deployed(test, scores, config, config.repeats),
    }
    normal, _ = run.evaluate(bank, train_features[validation_index])
    result["good_only_threshold"] = _good_only_metrics(test, scores, normal)
    del train_features, test_features, flat

    line_bank = build_bank(run.features(inline[0]), config.main_ratio, config.seed)
    line_scores, line_maps = run.evaluate(line_bank, run.features(inline[1]))
    # Repetition 0 only: its calibration half sets the line threshold, its evaluation half
    # is what the line is judged on.
    result["inline"] = _ranking_metrics(test, line_scores, line_maps, config) | _deployed(
        test, line_scores, config, repeats=1
    )
    result["inline"]["image_auroc_gap"] = (
        result["inline"]["image_auroc"] - deployment["image_auroc"]
    )
    return result, ablation


def _compare_with_paper(
    source: DataSource, category: str, backbones: dict[str, Any], main_ratio: float
) -> dict[str, Any] | None:
    """QT-03: the protocol build must come within 0.02 AUROC of the published value."""
    published = PUBLISHED.get((source, category))
    if published is None or PUBLISHED_BACKBONE not in backbones or main_ratio != 0.1:
        return None
    measured = backbones[PUBLISHED_BACKBONE]["protocol"]
    return {
        "source": "Roth et al., CVPR 2022, tables S1 and S2, PatchCore-10%",
        "published": published,
        "measured": {key: measured[key] for key in published},
        "passed": measured["image_auroc"] >= published["image_auroc"] - PUBLISHED_TOLERANCE,
    }


def _render_paper(comparison: dict[str, Any] | None) -> str:
    if comparison is None:
        return ""
    rows = [
        [label, comparison["published"][key], comparison["measured"][key]]
        for label, key in (("image AUROC", "image_auroc"), ("pixel AUROC", "pixel_auroc"))
    ]
    verdict = "met" if comparison["passed"] else "NOT met"
    return f"""## Comparison with the published result

{markdown_table(["metric", "published", "this implementation"], rows)}

Published: {comparison["source"]}. Same backbone, coreset ratio and protocol. One difference:
the paper re-weights the image score with the neighbourhood of the nearest bank entry; here
the image score is the highest patch distance. Requirement QT-03 (image AUROC no more than
{PUBLISHED_TOLERANCE} below the published value) is {verdict}.

"""


def _render_target(backbones: dict[str, Any]) -> str:
    """QT-01: the threshold is set for a recall on one half; does it hold on the other?"""
    parts = []
    for name, r in backbones.items():
        low, high = r["deployed_threshold"]["recall_p10_p90"]
        mean = r["deployed_threshold"]["recall"]
        verdict = "reached" if mean >= RECALL_TARGET else "NOT reached"
        parts.append(
            f"{name}: {verdict}, {mean:.4f} on average, {low:.3f} to {high:.3f} in the middle "
            "80% of the splits"
        )
    return f"Recall target of {RECALL_TARGET:.0%} (QT-01) on unseen parts: {'; '.join(parts)}."


def _interval(values: Sequence[float]) -> str:
    return f"[{values[0]:.3f}, {values[1]:.3f}]"


def _first(metrics: dict[str, Any], key: str) -> str:
    """Value and interval of the first split."""
    return f"{metrics['first_split'][key]:.3f} {_interval(metrics[f'{key}_ci95_rep0'])}"


def _render(results: dict[str, Any], source: DataSource) -> str:
    counts = results["counts"]
    ranking, thresholds, roc = [], [], []
    for name, r in results["backbones"].items():
        for label, key in (
            ("protocol (100% bank)", "protocol"),
            ("deployment (80% bank)", "deployment"),
            ("in-line crops", "inline"),
        ):
            m = r[key]
            ranking.append(
                [name, label, m["image_auroc"], _interval(m["image_auroc_ci95"]), m["pixel_auroc"]]
            )
        for label, key in (("offline", "deployed_threshold"), ("in-line", "inline")):
            m = r[key]
            thresholds.append(
                [name, label, m["recall"], _first(m, "recall"),
                 m["false_reject_rate"], _first(m, "false_reject_rate"), m["f1"]]
            )  # fmt: skip
        points = r["roc_operating_points"]
        roc.append([name, points["fpr_at_99_recall"], points["fpr_at_95_recall"]])
    good_only = [
        [
            *(name, f"{row['allowed_false_reject_rate']:.0%}", row["n_validation"]),
            *(row["recall"], _interval(row["recall_ci95"])),
            *(row["false_reject_rate"], _interval(row["false_reject_rate_ci95"])),
        ]
        for name, r in results["backbones"].items()
        for row in r["good_only_threshold"]
    ]
    first_backbone = next(iter(results["backbones"].values()))
    n_held_out: int = first_backbone["good_only_threshold"][0]["n_validation"]
    few_good = (
        f" With {n_held_out} parts, an allowance of 1% means that none of them may be rejected: "
        "the threshold sits just above the highest good score and depends on that one part, so the "
        "measured false-reject rate can be far above the allowance."
        if n_held_out < 100
        else ""
    )
    any_run = next(iter(results["backbones"].values()))["deployed_threshold"]
    n_cal = any_run["n_calibration_defective"]
    small = (
        f" The calibration half holds {n_cal} defective parts, fewer than 100, so a 99% recall "
        "target means zero misses and one part fixes the threshold."
        if n_cal < 100
        else ""
    )
    caveat = (
        "These results come from generated parts with high-contrast defects. They show that "
        "the system works end to end; they are not accuracy claims.\n\n"
        if source == "synthetic"
        else ""
    )
    ablation = markdown_table(
        ["backbone", "selection", "ratio", "bank size", "image AUROC", "pixel AUROC"],
        [
            [a["backbone"], a["selection"], f"{a['ratio']:.0%}", a["bank"], a["image_auroc"],
             a["pixel_auroc"]]
            for a in results["ablation"]
        ],
    )  # fmt: skip
    return f"""{caveat}Images: {counts["train_good"]} good for training, {
        counts["test_good"]
    } good and \
{counts["test_defective"]} defective for testing. Coreset ratio {results["main_ratio"]:.0%}.

## Ranking quality (full test set)

{markdown_table(["backbone", "build", "image AUROC", "95% interval", "pixel AUROC"], ranking)}

{_render_paper(results["published_comparison"])}## At the deployed threshold

The threshold is set on one half of the test set for {RECALL_TARGET:.0%} recall and judged on the
other half ({any_run["n_evaluation_good"]} good, {any_run["n_evaluation_defective"]} defective).
Offline values are the mean of {any_run["n_splits"]} random splits. The in-line track uses
the first split only, so compare it with the "first split" columns.{small}

{_render_target(results["backbones"])} A lower threshold trades false rejects for recall, so
false-reject rates are only comparable between rows with a similar recall. The intervals are
exact (Clopper-Pearson) and do not include the uncertainty of the threshold itself.

{
        markdown_table(
            [
                "backbone",
                "track",
                "recall",
                "first split, 95% interval",
                "false-reject rate",
                "first split, 95% interval",
                "F1",
            ],
            thresholds,
        )
    }

## Threshold without defective parts

Before the first defect has been collected, the threshold can only come from good parts. Here it
is the lowest one that rejects at most the allowed share of {good_only[0][2]} good training parts
that are not in the memory bank. No test part is involved, so the full test set judges it
(deployment build, original images).{few_good}
The rule says nothing about recall.

{markdown_table(GOOD_ONLY_HEADER, good_only)}

## ROC operating points

ROC operating point, not a deployed threshold: read from the curve of the full test set
(deployment build).

{markdown_table(["backbone", "FPR at 99% recall", "FPR at 95% recall"], roc)}

## Ablation: backbone and coreset ratio (protocol build)

{ablation}
"""


def run_evaluation(config: EvaluationConfig, out_dir: Path) -> Path:
    """Evaluate every backbone and write ``anomaly_<source>_<category>.{{json,md}}``."""
    source = detect_data_source(config.root, config.category)
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    test = _TestSet(
        labels=np.array([s.label for s in tests], np.int64),
        defect_types=[s.defect_type for s in tests],
        masks=_load_masks([s.mask_path for s in tests], PreprocessSpec()),
    )
    bank_index, validation_index = bank_validation_split(len(train), config.seed)
    device = pick_device(config.device)
    logger.info("evaluating %s/%s on %s", source, config.category, device)

    offline = ([load_image(s.image_path) for s in train], [load_image(s.image_path) for s in tests])
    crops = capture_crops([train[i] for i in bank_index] + tests, seed=config.seed)
    inline = (crops[: len(bank_index)], crops[len(bank_index) :])

    backbones: dict[str, Any] = {}
    ablation: list[dict[str, Any]] = []
    for backbone in config.backbones:
        backbones[backbone], rows = _evaluate_backbone(
            backbone, config, device, offline, inline, bank_index, validation_index, test
        )
        ablation += rows
    results = {
        "counts": {
            "train_good": len(train),
            "test_good": int((test.labels == 0).sum()),
            "test_defective": int(test.labels.sum()),
        },
        "main_ratio": config.main_ratio,
        "device": device,
        "pretrained": config.pretrained,
        "backbones": backbones,
        "ablation": ablation,
        "published_comparison": _compare_with_paper(
            source, config.category, backbones, config.main_ratio
        ),
    }
    command = (
        f"lineguard evaluate --data {config.root} --category {config.category} "
        f"--backbones {' '.join(config.backbones)} --seed {config.seed}"
    )
    return write_report(
        out_dir,
        f"anomaly_{source}_{config.category}",
        title=f"Anomaly detection: {source} / {config.category}",
        data_source=source,
        command=command,
        seed=config.seed,
        results=results,
        body=_render(results, source),
    )
