import json
from pathlib import Path

import pytest

pytest.importorskip("torch")

from lineguard.export.bench import BenchConfig, run_bench
from lineguard.simulator import write_synthetic_category


def test_bench_writes_a_complete_report(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    config = BenchConfig(
        tmp_path, "synthetic_disc", backbones=("resnet18",), ratios=(0.02,), threads=(1,),
        parts=2, variant_parts=2, warmup=1, live_parts=1, pretrained=False,
    )  # fmt: skip
    path = run_bench(config, tmp_path / "reports")
    results = json.loads(path.read_text())["results"]
    assert [v["precision"] for v in results["variants"]] == ["fp32", "int8"]
    assert results["pipeline"]["parts_with_result"] == 3
    assert results["pipeline"]["latency_ms"]["score"]["n"] == 2
    assert results["live"]["parts_with_result"] == results["live"]["ground_truth_parts"] == 1
    text = path.with_suffix(".md").read_text()
    assert "INT8 against FP32" in text
    assert "synthetic" in text
