import json
from pathlib import Path

import pytest

from lineguard.cli import main
from lineguard.data import scan_category, summarize

CONFIG = """
simulator:
  seed: 2
  duration_s: 1.0
  camera: {width: 320, height: 180, fps: 30.0}
  belt: {speed_px_s: 120.0, pitch_px: 120.0, carrier_size_px: 64, lane_y_px: 90.0}
"""


def test_gen_data_writes_requested_counts(tmp_path: Path) -> None:
    code = main(
        [
            "gen-data",
            "--out",
            str(tmp_path),
            "--n-train",
            "4",
            "--n-test-good",
            "2",
            "--n-test-per-defect",
            "1",
            "--size",
            "64",
        ]
    )
    assert code == 0
    counts = summarize(scan_category(tmp_path, "synthetic_disc"))
    assert counts["train/good"] == 4
    assert counts["test/good"] == 2


def test_gen_data_twice_reports_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = [
        "gen-data",
        "--out",
        str(tmp_path),
        "--n-train",
        "1",
        "--n-test-good",
        "1",
        "--n-test-per-defect",
        "1",
        "--size",
        "64",
    ]
    assert main(args) == 0
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_simulate_is_reproducible(tmp_path: Path) -> None:
    config = tmp_path / "line.yaml"
    config.write_text(CONFIG)
    for name in ("a", "b"):
        code = main(
            ["simulate", "--config", str(config), "--out", str(tmp_path / name), "--no-video"]
        )
        assert code == 0
    first = json.loads((tmp_path / "a" / "summary.json").read_text())
    second = json.loads((tmp_path / "b" / "summary.json").read_text())
    assert first["frames_sha256"] == second["frames_sha256"]
    assert first["n_frames"] == 30
    assert (tmp_path / "a" / "gt.jsonl").read_bytes() == (tmp_path / "b" / "gt.jsonl").read_bytes()


def test_simulate_overrides(tmp_path: Path) -> None:
    config = tmp_path / "line.yaml"
    config.write_text(CONFIG)
    code = main(
        [
            "simulate",
            "--config",
            str(config),
            "--out",
            str(tmp_path / "run"),
            "--duration",
            "0.5",
            "--seed",
            "9",
            "--no-video",
        ]
    )
    assert code == 0
    summary = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert summary["n_frames"] == 15
    assert summary["seed"] == 9


def test_simulate_missing_config_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["simulate", "--config", str(tmp_path / "none.yaml"), "--out", str(tmp_path)])
    assert code == 1
    assert "error:" in capsys.readouterr().err
