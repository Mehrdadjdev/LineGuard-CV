import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("asyncua")

from lineguard.export.camera import CameraStudyConfig, run_camera_study
from lineguard.simulator import write_synthetic_category
from tests.plc.helpers import free_url


def test_study_compares_cameras_on_the_same_parts(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    config = CameraStudyConfig(
        tmp_path, "synthetic_disc", backbones=("resnet18",), sizes=(64, 288), max_bank=40,
        repeats=2, n_resamples=20, pretrained=False, scales=(1.0, 1.5), live_parts=2,
    )  # fmt: skip
    path = run_camera_study(config, tmp_path / "reports", free_url())
    assert path.name == "camera_synthetic_synthetic_disc.json"
    results = json.loads(path.read_text())["results"]
    rows = results["rows"]
    assert [(r["part_px"], r["input_size"]) for r in rows] == [
        (256, 64),
        (256, 288),
        (384, 64),
        (384, 288),
    ]
    differences = results["differences"]
    assert [(d["scale"], d["input_size"]) for d in differences] == [(1.5, 64), (1.5, 288)]
    for row, reference, change in zip(rows[2:], rows[:2], differences, strict=True):
        assert row["scores"] != reference["scores"]
        assert change["image_auroc"] == row["image_auroc"] - reference["image_auroc"]
        low, high = change["image_auroc_ci95"]
        assert change["image_auroc_clear"] == (low > 0 or high < 0)
    (change,) = results["reject_changes"]
    assert (change["backbone"], change["scale"]) == ("resnet18", 1.5)
    low, high = change["false_reject_rate_ci95"]
    assert low <= change["false_reject_rate"] <= high
    live = results["live"]
    assert (live["parts"], live["uninspected"], live["scale"]) == (2, 0, 1.5)
    assert live["input_size"] in (64, 288)
    text = path.with_suffix(".md").read_text()
    assert "| 1 | 1280 x 720 | 256 | 288 |" in text
    assert "| 1.5 | 1920 x 1080 | 384 | none |" in text
    assert "upper limit for the benefit" in text
