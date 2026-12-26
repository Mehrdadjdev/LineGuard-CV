import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

from lineguard.export.input_size import InputSizeConfig, run_input_size_study
from lineguard.simulator import write_synthetic_category


def test_study_writes_a_complete_report(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=5, n_test_good=2, n_test_per_defect=2, size=272)
    config = InputSizeConfig(
        tmp_path, "synthetic_disc", backbones=("resnet18",), sizes=(64, 96), max_bank=40,
        repeats=2, timed_parts=2, warmup=1, pretrained=False,
    )  # fmt: skip
    path = run_input_size_study(config, tmp_path / "reports")
    assert path.name == "input_size_synthetic_synthetic_disc.json"
    rows = json.loads(path.read_text())["results"]["rows"]
    assert [(r["images"], r["input_size"]) for r in rows] == [
        ("belt", 64),
        ("belt", 96),
        ("original", 64),
        ("original", 96),
    ]
    for row in rows:
        assert row["bank_size"] <= 40
        assert 0 <= row["deployed"]["recall"] <= 1
        assert len(row["deployed"]["repetitions"]) == 2
        assert ("latency_ms" in row) == (row["images"] == "belt")
    text = path.with_suffix(".md").read_text()
    assert "compared on the test set" in text
    assert "synthetic" in text
