import json
from pathlib import Path

from lineguard.config import (
    BeltConfig,
    CameraConfig,
    DefectConfig,
    DriftConfig,
    PartSourceConfig,
    SimulatorConfig,
)
from lineguard.data import scan_category
from lineguard.data.splits import calibration_evaluation_splits
from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.recorder import build_provider, write_run


def tiny(seed: int = 0) -> SimulatorConfig:
    return SimulatorConfig(
        seed=seed,
        duration_s=2.0,
        camera=CameraConfig(width=320, height=180, fps=30.0),
        belt=BeltConfig(speed_px_s=120.0, pitch_px=120.0, carrier_size_px=64, lane_y_px=90.0),
        drift=DriftConfig(noise_std=1.0),
    )


def test_ground_truth_has_one_line_per_frame(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=False)
    lines = summary.gt_path.read_text().splitlines()
    assert len(lines) == summary.n_frames == 60
    first = json.loads(lines[0])
    assert set(first) == {"index", "t_s", "parts"}
    part = json.loads(lines[30])["parts"][0]
    assert {"part_id", "cx", "cy", "quad", "bbox_xyxy", "label", "defect_type"} <= set(part)


def test_two_runs_with_one_seed_are_identical(tmp_path: Path) -> None:
    first = write_run(tiny(seed=5), tmp_path / "a", video=False)
    second = write_run(tiny(seed=5), tmp_path / "b", video=False)
    assert first.frames_sha256 == second.frames_sha256
    assert first.gt_path.read_bytes() == second.gt_path.read_bytes()
    assert first.config_hash == second.config_hash


def test_other_seed_changes_the_run(tmp_path: Path) -> None:
    first = write_run(tiny(seed=5), tmp_path / "a", video=False)
    second = write_run(tiny(seed=6), tmp_path / "b", video=False)
    assert first.frames_sha256 != second.frames_sha256


def test_summary_file_matches_returned_summary(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=False)
    stored = json.loads((tmp_path / "summary.json").read_text())
    assert stored["n_frames"] == summary.n_frames
    assert stored["n_parts"] == summary.n_parts >= 1
    assert stored["frames_sha256"] == summary.frames_sha256
    assert stored["video_path"] is None


def test_video_is_written_when_codec_is_available(tmp_path: Path) -> None:
    summary = write_run(tiny(), tmp_path, video=True)
    if summary.video_path is not None:
        assert summary.video_path.exists()
        assert summary.video_path.stat().st_size > 0


def test_belt_shows_only_images_that_did_not_set_the_threshold(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=1, n_test_good=6, n_test_per_defect=4, size=64)
    tests = [s for s in scan_category(tmp_path, "synthetic_disc") if s.split == "test"]
    calibration, evaluation = calibration_evaluation_splits(
        [s.defect_type for s in tests], repeats=1, seed=7
    )[0]
    parts = PartSourceConfig(kind="dataset", root=tmp_path, split_seed=7)
    config = SimulatorConfig(parts=parts, defects=DefectConfig(rate=0.5))
    provider = build_provider(config)
    shown = {provider.get(k).source for k in range(200)}
    assert shown == {str(tests[i].image_path) for i in evaluation}
    assert not shown & {str(tests[i].image_path) for i in calibration}


def test_dataset_parts_ride_on_the_belt(tmp_path: Path) -> None:
    root = tmp_path / "data"
    write_synthetic_category(root, n_train=1, n_test_good=2, n_test_per_defect=1, size=64)
    parts = PartSourceConfig(kind="dataset", root=root, category="synthetic_disc")
    config = tiny().model_copy(update={"parts": parts})
    summary = write_run(config, tmp_path / "run", video=False)
    sources = {
        part["source"]
        for line in summary.gt_path.read_text().splitlines()
        for part in json.loads(line)["parts"]
    }
    assert sources
    assert all("/test/" in source for source in sources)
