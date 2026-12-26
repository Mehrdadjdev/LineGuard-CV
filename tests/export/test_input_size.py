import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from lineguard.export.input_size import InputSizeConfig, choose_size, run_input_size_study
from lineguard.simulator import write_synthetic_category


def test_size_is_chosen_without_looking_at_the_evaluation_half() -> None:
    defect_types = ["good"] * 8 + ["dent"] * 8
    labels = np.array([0] * 8 + [1] * 8)
    good = labels.astype(np.float32) + np.linspace(0, 0.1, 16, dtype=np.float32)
    result = choose_size({224: -good, 384: good}, labels, defect_types, repeats=3, seed=0)
    assert result["chosen"] == {"224": 0, "384": 3}
    assert {r for r, label in zip(result["rejected"], labels, strict=True) if label} <= {1.0, None}
    assert result["image_auroc"] == result["recall"] == 1.0
    tie = choose_size({224: good, 384: good}, labels, defect_types, repeats=2, seed=0)
    assert tie["chosen"] == {"224": 2, "384": 0}  # the faster one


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
        assert row["deployed"]["n_splits"] == 2
        assert ("latency_ms" in row) == (row["images"] == "belt")
        assert len(row["scores"]) == 10
    selection = json.loads(path.read_text())["results"]["selection"]
    assert [s["images"] for s in selection] == ["belt", "original"]
    assert sum(selection[0]["chosen"].values()) == 2
    text = path.with_suffix(".md").read_text()
    assert "compared on the test set" in text
    assert "synthetic" in text
