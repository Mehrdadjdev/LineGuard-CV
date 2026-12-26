"""Record a simulated run: ground truth, optional video, and a reproducibility summary."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from lineguard.config import SimulatorConfig, config_hash
from lineguard.data import scan_category
from lineguard.data.splits import calibration_evaluation_splits
from lineguard.simulator.providers import (
    DatasetPartProvider,
    PartProvider,
    SyntheticPartProvider,
)
from lineguard.simulator.scene import ConveyorSimulator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSummary:
    """What a run contained, with a hash that identifies its raw frames."""

    n_frames: int
    n_parts: int
    n_defective: int
    frames_sha256: str  # over raw frames, because video compression is lossy
    config_hash: str
    seed: int
    video_path: Path | None
    gt_path: Path


def build_provider(config: SimulatorConfig) -> PartProvider:
    """Create the part source named in the configuration."""
    size = config.belt.carrier_size_px - 2 * config.belt.carrier_frame_px
    if config.parts.kind == "synthetic":
        return SyntheticPartProvider(config.seed, config.defects.rate, size)
    samples = scan_category(config.parts.root, config.parts.category)
    tests = [s for s in samples if s.split == "test"]
    # The other half set the threshold. Showing it to the line would flatter the result.
    _, evaluation = calibration_evaluation_splits(
        [s.defect_type for s in tests], repeats=1, seed=config.parts.split_seed
    )[0]
    shown = [tests[i] for i in evaluation]
    return DatasetPartProvider(
        good=[s for s in shown if s.label == 0],
        defective=[s for s in shown if s.label == 1],
        defect_rate=config.defects.rate,
        seed=config.seed,
        size=size,
    )


def _rounded(value: Any) -> Any:
    """Round floats to 3 decimals recursively, so the ground-truth file is byte-stable."""
    if isinstance(value, float):
        return round(value, 3)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(v) for v in value]
    return value


def _dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _open_video(path: Path, config: SimulatorConfig) -> cv2.VideoWriter | None:
    size = (config.camera.width, config.camera.height)
    fourcc = cv2.VideoWriter.fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, config.camera.fps, size)
    if writer.isOpened():
        return writer
    logger.warning("mp4v codec is not available, no video written")
    return None


def write_run(config: SimulatorConfig, out_dir: Path, video: bool = True) -> RunSummary:
    """Render the run once and write ``gt.jsonl``, ``summary.json`` and ``video.mp4``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_path, video_path = out_dir / "gt.jsonl", out_dir / "video.mp4"
    simulator = ConveyorSimulator(config, build_provider(config))
    writer = _open_video(video_path, config) if video else None
    digest = hashlib.sha256()
    parts: set[int] = set()
    defective: set[int] = set()
    try:
        with gt_path.open("w", encoding="utf-8") as gt_file:
            for frame in simulator:
                digest.update(frame.image.tobytes())
                if writer is not None:
                    writer.write(frame.image)
                record = {
                    "index": frame.index,
                    "t_s": frame.t_s,
                    "parts": [asdict(p) for p in frame.parts],
                }
                gt_file.write(_dumps(_rounded(record)) + "\n")
                parts.update(p.part_id for p in frame.parts)
                defective.update(p.part_id for p in frame.parts if p.label == 1)
    finally:
        if writer is not None:
            writer.release()

    summary = RunSummary(
        n_frames=len(simulator),
        n_parts=len(parts),
        n_defective=len(defective),
        frames_sha256=digest.hexdigest(),
        config_hash=config_hash(config),
        seed=config.seed,
        video_path=video_path if writer is not None else None,
        gt_path=gt_path,
    )
    stored = asdict(summary)
    stored["gt_path"] = gt_path.name
    stored["video_path"] = video_path.name if writer is not None else None
    (out_dir / "summary.json").write_text(
        json.dumps(stored, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
