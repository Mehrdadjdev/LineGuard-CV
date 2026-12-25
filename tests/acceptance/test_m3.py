"""Acceptance tests for milestone M3 (design doc, section 8)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.evaluate import EvaluationConfig, build_bank, run_evaluation  # noqa: E402
from lineguard.anomaly.extractor import create_extractor, extract  # noqa: E402
from lineguard.anomaly.scorer import Scorer, score  # noqa: E402
from lineguard.simulator import DEFECT_TYPES, render_part, write_synthetic_category  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.weights]

MVTEC = Path("data/mvtec")


@pytest.fixture(autouse=True)
def block_external_network() -> None:
    """Pretrained weights may have to be downloaded on first use."""


def test_synthetic_category_is_solved(tmp_path: Path) -> None:
    write_synthetic_category(tmp_path / "data", n_train=60, n_test_good=20, n_test_per_defect=8)
    config = EvaluationConfig(
        tmp_path / "data",
        "synthetic_disc",
        backbones=("resnet18",),
        ratios=(0.1,),
        n_resamples=100,
    )
    report = json.loads(run_evaluation(config, tmp_path / "out").read_text())
    result = report["results"]["backbones"]["resnet18"]
    assert result["protocol"]["image_auroc"] >= 0.95
    assert result["inline"]["image_auroc"] >= 0.95
    assert "image_auroc_gap" in result["inline"]


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple MPS")
def test_cpu_and_mps_builds_agree() -> None:
    train = [render_part(i).image for i in range(20)]
    test = [render_part(1000 + i, defect=(None, *DEFECT_TYPES)[i % 5]).image for i in range(20)]
    results = []
    for device in ("cpu", "mps"):
        extractor = create_extractor("resnet18")
        bank = build_bank(extract(extractor, train, device), 0.1, seed=0)
        results.append(score(Scorer(bank), extract(extractor, test, device), device)[0])
    assert np.allclose(results[0], results[1], rtol=1e-3)


@pytest.mark.mvtec
@pytest.mark.skipif(not (MVTEC / "metal_nut").is_dir(), reason="needs MVTec AD metal_nut")
def test_published_result_is_reproduced(tmp_path: Path) -> None:
    config = EvaluationConfig(
        MVTEC, "metal_nut", backbones=("wide_resnet50_2",), ratios=(0.1,), n_resamples=100
    )
    report = json.loads(run_evaluation(config, tmp_path).read_text())
    assert report["data_source"] == "mvtec"
    assert report["results"]["published_comparison"]["passed"] is True
