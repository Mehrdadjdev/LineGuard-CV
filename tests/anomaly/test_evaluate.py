import json
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.evaluate import (  # noqa: E402
    EvaluationConfig,
    _render_target,
    detect_data_source,
    run_evaluation,
)
from lineguard.anomaly.inline import capture_crops  # noqa: E402
from lineguard.config import LineConfig, scale_camera  # noqa: E402
from lineguard.data import load_image, scan_category  # noqa: E402
from lineguard.simulator import write_synthetic_category  # noqa: E402


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data")
    write_synthetic_category(path, n_train=6, n_test_good=4, n_test_per_defect=2, size=128)
    return path


def test_data_source_is_detected_not_assumed(root: Path, tmp_path: Path) -> None:
    assert detect_data_source(root, "synthetic_disc") == "synthetic"
    category = tmp_path / "metal_nut"
    category.mkdir()
    with pytest.raises(ValueError, match="cannot tell"):
        detect_data_source(tmp_path, "metal_nut")
    (category / "readme.txt").write_text("Copyright 2019 MVTec Software GmbH")
    assert detect_data_source(tmp_path, "metal_nut") == "mvtec"


def test_in_line_crops_match_their_source_images(root: Path) -> None:
    samples = scan_category(root, "synthetic_disc")[:3]
    crops = capture_crops(samples)
    assert len(crops) == 3
    for sample, crop in zip(samples, crops, strict=True):
        original = load_image(sample.image_path, size=256).astype(int)
        others = [load_image(s.image_path, size=256).astype(int) for s in samples if s != sample]
        own = np.abs(crop - original).mean()
        assert own < 8
        assert all(own < np.abs(crop - other).mean() for other in others)


def test_a_better_camera_gives_larger_crops_of_the_same_parts(root: Path) -> None:
    samples = scan_category(root, "synthetic_disc")[:2]
    normal = capture_crops(samples)
    large = capture_crops(samples, scale_camera(LineConfig(), 2.0))
    for small, big in zip(normal, large, strict=True):
        assert big.shape == (512, 512, 3)
        reduced = cv2.resize(big, (256, 256), interpolation=cv2.INTER_AREA)
        assert np.abs(reduced.astype(int) - small.astype(int)).mean() < 4


def test_evaluation_writes_a_complete_report(root: Path, tmp_path: Path) -> None:
    config = EvaluationConfig(
        root=root,
        category="synthetic_disc",
        backbones=("resnet18",),
        ratios=(0.01, 0.1),
        main_ratio=0.1,
        seed=0,
        device="cpu",
        pretrained=False,
        repeats=2,
        n_resamples=20,
    )
    path = run_evaluation(config, tmp_path)
    assert path.name == "anomaly_synthetic_synthetic_disc.json"
    report = json.loads(path.read_text())
    assert report["data_source"] == "synthetic"
    good_only = report["results"]["backbones"]["resnet18"]["good_only_threshold"]
    assert [row["allowed_false_reject_rate"] for row in good_only] == [0.01, 0.05]
    assert good_only[0]["n_validation"] == 1  # 20% of 6 training images
    assert good_only[0]["threshold"] >= good_only[1]["threshold"]
    assert all(0 <= row["recall_ci95"][0] <= row["recall"] <= 1 for row in good_only)
    page = path.with_suffix(".md").read_text()
    assert "Threshold without defective parts" in page
    assert "depends on that one part" in page  # too few parts for an allowance of 1%
    results = report["results"]
    assert results["counts"] == {"train_good": 6, "test_good": 4, "test_defective": 8}
    main = results["backbones"]["resnet18"]
    for build in ("protocol", "deployment"):
        assert 0.0 <= main[build]["image_auroc"] <= 1.0
        assert 0.0 <= main[build]["pixel_auroc"] <= 1.0
        assert len(main[build]["image_auroc_ci95"]) == 2
    assert set(main["roc_operating_points"]) == {"fpr_at_99_recall", "fpr_at_95_recall"}
    for track in ("deployed_threshold", "inline"):
        assert {"recall", "false_reject_rate", "f1", "threshold"} <= set(main[track])
    assert "image_auroc" in main["inline"]
    assert len(results["ablation"]) == 3  # two coreset ratios and the random baseline
    text = path.with_suffix(".md").read_text()
    assert "not accuracy claims" in text
    assert "ROC operating point" in text


def test_recall_just_below_the_target_is_not_shown_as_the_target() -> None:
    runs = [{"recall": 1.0}, {"recall": 0.9796}]
    line = _render_target(
        {"resnet18": {"deployed_threshold": {"recall": 0.9898, "repetitions": runs}}}
    )
    assert "NOT reached, 0.9898 on average" in line
