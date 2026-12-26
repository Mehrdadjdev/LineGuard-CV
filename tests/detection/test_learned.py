import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from lineguard.config import DetectorConfig
from lineguard.detection import Detection, box_iou, build_detector
from lineguard.detection.compare import average_precision, score_detections
from lineguard.detection.dataset import Scene
from lineguard.detection.learned import decode, fit_corners

torch = pytest.importorskip("torch")

from lineguard.detection.centernet import STRIDE, CenterNet, detection_loss, encode  # noqa: E402
from lineguard.detection.compare import run_comparison  # noqa: E402
from lineguard.detection.train import (  # noqa: E402
    TrainConfig,
    train_detector,
    write_training_report,
)

NO_BOXES = np.zeros((0, 4), np.float32)


def test_decoding_inverts_the_encoding() -> None:
    boxes = np.array([[100, 80, 245, 226], [401, 90, 547, 235]], np.float32)
    target = encode(boxes, NO_BOXES, 640, 360)
    peaks = decode(target["heatmap"][0], target["size"], target["offset"], STRIDE, 0.5)
    found = np.array(sorted(p.box for p in peaks))
    assert found == pytest.approx(boxes, abs=1e-3)


def test_equal_neighbouring_peaks_give_one_detection() -> None:
    heatmap = np.zeros((20, 20), np.float32)
    heatmap[10, 10:12] = 0.9
    size, offset = np.full((2, 20, 20), 8, np.float32), np.zeros((2, 20, 20), np.float32)
    assert len(decode(heatmap, size, offset, 4, 0.3)) == 1


def test_cut_carriers_do_not_count_in_the_loss() -> None:
    partial = np.array([[-100, 100, 44, 244]], np.float32)
    visible = np.array([[300, 100, 444, 244]], np.float32)
    target = encode(visible, partial, 640, 360)
    y, x = 172 // STRIDE, 0
    assert target["weight"][0, y, x] == 0
    assert target["heatmap"][0, y, x] < 0.01
    assert target["weight"][0, y, 372 // STRIDE] == 1


def test_loss_prefers_the_right_answer() -> None:
    boxes = np.array([[100, 80, 245, 226]], np.float32)
    target = {k: torch.from_numpy(v)[None] for k, v in encode(boxes, NO_BOXES, 640, 360).items()}
    perfect = (target["mask"] * 0.999, target["size"], target["offset"])
    nothing = (target["mask"] * 0, target["size"], target["offset"])
    assert float(detection_loss(perfect, target)["total"]) < 0.01
    assert float(detection_loss(nothing, target)["total"]) > 5


def test_corner_fit_finds_a_rotated_carrier() -> None:
    image = np.full((720, 1280, 3), 45, np.uint8)
    corners = cv2.boxPoints(((640, 360), (288, 288), 5.0))
    cv2.fillPoly(image, [np.rint(corners).astype(np.int32)], (225, 225, 225))
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    quad = fit_corners(image, (x0 + 4, y0 - 3, x1 + 4, y1 - 3), 288, 0.1)
    assert quad is not None
    assert np.array(quad).mean(axis=0) == pytest.approx([640, 360], abs=1.0)
    assert fit_corners(image, (0, 0, 200, 200), 288, 0.1) is None


def test_scoring() -> None:
    boxes = np.array([[0, 0, 100, 100], [200, 0, 300, 100]], np.float32)
    cut = np.array([[500, 0, 600, 100]], np.float32)
    scene = Scene(np.empty((0, 0, 3), np.uint8), boxes, cut)
    found = [
        Detection((3.0, 4.0, 103.0, 104.0), 0.9, quad=((0, 0),) * 4),
        Detection((500.0, 0.0, 600.0, 100.0), 0.8),  # cut by the border: ignored
        Detection((800.0, 0.0, 900.0, 100.0), 0.7),  # wrong
    ]
    score = score_detections([found], [scene])
    assert score.carriers == 2
    assert score.recall == 0.5
    assert score.precision == 0.5
    assert score.centre_error_px == pytest.approx(5.0)
    assert score.corner_rate == 1.0
    assert score.average_precision == pytest.approx(0.5)
    assert average_precision([(0.9, True), (0.8, False), (0.7, True)], 2) == pytest.approx(5 / 6)
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert box_iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[CenterNet, TrainConfig]:
    config = TrainConfig(
        tmp_path_factory.mktemp("detector"), train_scenes=4, validation_scenes=2, epochs=1,
        batch_size=2, width=320, height=192, device="cpu", pretrained=False, workers=1,
    )  # fmt: skip
    model, meta = train_detector(config)
    path = write_training_report(config, meta, config.out / "reports")
    results = json.loads(path.read_text())["results"]
    assert results["config"]["device"] == "cpu"
    assert len(results["history"]) == 1
    assert results["export_check"]["frames"] == 20
    assert results["export_check"]["heatmap_max_difference"] < 1e-3
    return model, config


def test_onnx_matches_pytorch(trained: tuple[CenterNet, TrainConfig]) -> None:
    model, config = trained
    detector = build_detector(DetectorConfig(kind="learned", model=config.out))
    image = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    from lineguard.detection.learned import LearnedDetector, prepare

    assert isinstance(detector, LearnedDetector)
    with torch.no_grad():
        expected = model(torch.from_numpy(prepare(image, 320, 192)))
    for ours, theirs in zip(detector.heatmaps(image), expected, strict=True):
        assert np.abs(ours - theirs.numpy()).max() < 1e-3


def test_comparison_report(trained: tuple[CenterNet, TrainConfig], tmp_path: Path) -> None:
    _, config = trained
    path = run_comparison([config.out], 2, 0, tmp_path)
    results = json.loads(path.read_text())["results"]
    assert set(results["scenarios"]) == {
        "nominal", "half drift", "full drift", "foreign objects",
    }  # fmt: skip
    assert results["scenarios"]["nominal"]["classical"]["recall"] == 1.0
    assert set(results["latency_ms"]) == {"classical", "trained 320x192"}
    with pytest.raises(ValueError, match="different input sizes"):
        run_comparison([config.out, config.out], 1, 0, tmp_path)


def test_model_and_description_must_match(trained: tuple[CenterNet, TrainConfig]) -> None:
    _, config = trained
    detector = DetectorConfig(kind="learned", model=config.out)
    description = config.out / "detector.json"
    original = description.read_text()
    data = json.loads(original) | {"model_sha256": "0"}
    description.write_text(json.dumps(data))
    try:
        with pytest.raises(ValueError, match="does not belong"):
            build_detector(detector)
    finally:
        description.write_text(original)
    with pytest.raises(ValueError, match=r"needs detector\.model"):
        build_detector(DetectorConfig(kind="learned"))
    with pytest.raises(FileNotFoundError, match="detector-train"):
        build_detector(DetectorConfig(kind="learned", model=config.out / "none"))
    assert replace(config, epochs=2).command.endswith("--epochs 2 --input 320x192 --seed 0")
