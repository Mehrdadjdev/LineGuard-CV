"""Acceptance test for milestone M6 (design doc, section 8), with the trained detector.

Needs ``lineguard detector-train`` first. The other M6 criteria are covered by
``tests/detection`` and by the check that every training run makes on its export.
"""

import json
from pathlib import Path

import pytest

from lineguard.config import DetectorConfig
from lineguard.detection import build_detector
from lineguard.tracking.evaluate import evaluate_scenario, scenarios

MODEL = Path("artifacts/detector")

pytestmark = [
    pytest.mark.slow,
    pytest.mark.weights,
    pytest.mark.skipif(not MODEL.is_dir(), reason="run lineguard detector-train first"),
]


def test_nominal_gates_hold_with_the_trained_detector() -> None:
    detector = build_detector(DetectorConfig(kind="learned", model=MODEL))
    result = evaluate_scenario("nominal", scenarios(200, 1)["nominal"], detector=detector)
    assert result.n_parts == 200
    assert result.triggered_ids == result.matched_gt_ids == list(range(200))
    assert result.identity_switches == 0
    assert result.quad_iou_median >= 0.90
    assert result.quad_iou_min >= 0.80
    assert result.angle_error_max_deg <= 2.0


def test_export_was_checked_against_pytorch() -> None:
    check = json.loads((MODEL / "detector.json").read_text())["training"]["export_check"]
    assert check["frames"] == 20
    assert check["heatmap_max_difference"] <= 1e-3
