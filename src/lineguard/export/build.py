"""Build the line bundle: belt crops, memory bank, threshold, ONNX files, metadata."""

import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.calibration import normal_quantile_threshold, recall_target_threshold
from lineguard.anomaly.evaluate import build_bank, detect_data_source
from lineguard.anomaly.extractor import create_extractor
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import auroc, threshold_metrics
from lineguard.config import load_config
from lineguard.data import scan_category
from lineguard.data.splits import bank_validation_split, calibration_evaluation_splits
from lineguard.export.onnx_export import export_extractor, export_scorer
from lineguard.export.quantize import quantize_extractor
from lineguard.reporting import library_versions
from lineguard.runtime.bundle import (
    EXTRACTOR_FILE,
    SCORER_FILE,
    Bundle,
    BundleMeta,
    file_sha256,
    load_bundle,
    spec_to_dict,
    write_meta,
)
from lineguard.runtime.preprocess import PreprocessSpec, preprocess
from lineguard.runtime.session import open_session
from lineguard.tracking import image_quality

_QUANTIZATION_IMAGES = 64


@dataclass(frozen=True)
class BuildConfig:
    root: Path
    category: str
    out: Path
    backbone: str = "resnet18"
    ratio: float = 0.1
    precision: Literal["fp32", "int8"] = "fp32"
    calibration_mode: Literal["recall_target", "normal_quantile"] = "recall_target"
    seed: int = 0
    pretrained: bool = True
    input_size: int = 224
    max_bank: int | None = None
    line: Path | None = None  # configuration of the line, default: the reference line

    @property
    def calibration_target(self) -> float:
        return 0.99 if self.calibration_mode == "recall_target" else 0.01

    @property
    def command(self) -> str:
        return (
            f"lineguard build --data {self.root} --category {self.category} --out {self.out} "
            f"--backbone {self.backbone} --ratio {self.ratio} --precision {self.precision} "
            f"--calibration {self.calibration_mode} --seed {self.seed}"
            + ("" if self.input_size == 224 else f" --input-size {self.input_size}")
            + ("" if self.max_bank is None else f" --max-bank {self.max_bank}")
            + ("" if self.line is None else f" --config {self.line}")
            + ("" if self.pretrained else " --random-weights")
        )


def _features(
    path: Path, images: Sequence[NDArray[np.uint8]], spec: PreprocessSpec
) -> NDArray[np.float32]:
    session = open_session(path)
    return np.concatenate(
        [session.run(None, {"image": preprocess([i], spec)})[0] for i in images]
    ).astype(np.float32)


def _scores(path: Path, features: NDArray[np.float32]) -> NDArray[np.float32]:
    session = open_session(path)
    return np.array([session.run(["score"], {"features": f[None]})[0][0] for f in features])


def build_line_bundle(config: BuildConfig, crops: list[NDArray[np.uint8]] | None = None) -> Bundle:
    """Build, calibrate and write a bundle. ``crops`` may be passed to reuse a belt run."""
    spec = PreprocessSpec.for_input(config.input_size)
    source = detect_data_source(config.root, config.category)
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    labels = np.array([s.label for s in tests])
    if crops is None:
        line = None if config.line is None else load_config(config.line)
        crops = capture_crops(train + tests, line, config.seed)
    bank_index, validation_index = bank_validation_split(len(train), config.seed)
    bank_crops = [crops[i] for i in bank_index]

    quality = [image_quality(crops[i]) for i in validation_index]

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        extractor_path, scorer_path = work / EXTRACTOR_FILE, work / SCORER_FILE
        extractor = create_extractor(config.backbone, config.pretrained, config.seed)
        if config.precision == "int8":
            export_extractor(extractor, work / "fp32.onnx", spec.crop)
            quantize_extractor(
                work / "fp32.onnx", extractor_path, bank_crops[:_QUANTIZATION_IMAGES], spec
            )
        else:
            export_extractor(extractor, extractor_path, spec.crop)

        # From here on everything goes through the exported graphs: the bank and the
        # threshold belong to the numerics that will run on the line.
        bank = build_bank(
            _features(extractor_path, bank_crops, spec),
            config.ratio,
            config.seed,
            max_size=config.max_bank,
        )
        export_scorer(bank, scorer_path, spec.crop)
        normal = _scores(
            scorer_path, _features(extractor_path, [crops[i] for i in validation_index], spec)
        )
        test_scores = _scores(scorer_path, _features(extractor_path, crops[len(train) :], spec))
        calibration, evaluation = calibration_evaluation_splits(
            [s.defect_type for s in tests], repeats=1, seed=config.seed
        )[0]
        if config.calibration_mode == "recall_target":
            threshold = recall_target_threshold(
                test_scores[calibration], labels[calibration], config.calibration_target
            )
        else:
            threshold = normal_quantile_threshold(normal, config.calibration_target)
        metrics = threshold_metrics(labels[evaluation], test_scores[evaluation], threshold)
        metrics["image_auroc_full_test"] = auroc(labels, test_scores)

        config.out.mkdir(parents=True, exist_ok=True)
        for path in (extractor_path, scorer_path):
            shutil.copyfile(path, config.out / path.name)
    write_meta(
        config.out,
        BundleMeta(
            backbone=config.backbone,
            precision=config.precision,
            coreset_ratio=config.ratio,
            bank_size=len(bank),
            preprocess=spec_to_dict(spec),
            crop_px=crops[0].shape[0],
            threshold=threshold,
            calibration_mode=config.calibration_mode,
            calibration_target=config.calibration_target,
            normal_scores=[float(s) for s in normal],
            normal_quality={
                "brightness": [q.brightness for q in quality],
                "sharpness": [q.sharpness for q in quality],
            },
            extractor_sha256=file_sha256(config.out / EXTRACTOR_FILE),
            scorer_sha256=file_sha256(config.out / SCORER_FILE),
            data_source=source,
            category=config.category,
            seed=config.seed,
            command=config.command,
            versions=library_versions(),
            evaluation=metrics,
        ),
    )
    return load_bundle(config.out)
