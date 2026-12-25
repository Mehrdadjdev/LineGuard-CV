"""Acceptance tests for milestone M2 (design doc, section 8)."""

import json
from pathlib import Path

import pytest

from lineguard.tracking.evaluate import run_tracking_report

pytestmark = pytest.mark.slow


def test_tracking_on_three_scenarios_of_200_parts(tmp_path: Path) -> None:
    results = {r.name: r for r in run_tracking_report(200, seed=1, out_dir=tmp_path)}
    assert len(results) == 3
    for result in results.values():
        assert result.n_parts == 200
        assert result.triggered_ids == list(range(200))
        assert result.matched_gt_ids == list(range(200))
        assert result.identity_switches == 0
    nominal = results["nominal"]
    assert nominal.quad_iou_median >= 0.90
    assert nominal.quad_iou_min >= 0.80
    assert nominal.angle_error_max_deg <= 2.0
    report = json.loads((tmp_path / "tracking.json").read_text())
    assert {"detect", "track", "frame_loop"} <= set(report["results"]["latency_ms"])
