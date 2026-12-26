import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lineguard.anomaly.evaluate import build_bank  # noqa: E402
from lineguard.anomaly.extractor import create_extractor, extract  # noqa: E402
from lineguard.anomaly.scorer import Scorer, score  # noqa: E402
from lineguard.config import LineConfig, load_config  # noqa: E402
from lineguard.export.build import BuildConfig, build_line_bundle  # noqa: E402
from lineguard.export.onnx_export import export_extractor, export_scorer  # noqa: E402
from lineguard.export.robustness import run_robustness  # noqa: E402
from lineguard.pipeline import run_line  # noqa: E402
from lineguard.runtime import BundleError, BundleInspector, load_bundle, overlay  # noqa: E402
from lineguard.runtime.preprocess import PreprocessSpec, preprocess  # noqa: E402
from lineguard.runtime.session import open_session  # noqa: E402
from lineguard.simulator import DEFECT_TYPES, render_part, write_synthetic_category  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("data")
    write_synthetic_category(root, n_train=8, n_test_good=4, n_test_per_defect=2, size=272)
    return root


@pytest.fixture(scope="module")
def bundles(dataset: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    out = tmp_path_factory.mktemp("bundles")
    for precision in ("fp32", "int8"):
        build_line_bundle(
            BuildConfig(
                dataset,
                "synthetic_disc",
                out / precision,
                ratio=0.05,
                precision=precision,
                pretrained=False,
            )  # type: ignore[arg-type]
        )
    return {p: out / p for p in ("fp32", "int8")}


def test_exported_graphs_match_pytorch(tmp_path: Path) -> None:
    images = [render_part(i, 256, (None, *DEFECT_TYPES)[i % 5]).image for i in range(5)]
    extractor = create_extractor("resnet18", pretrained=False)
    features = extract(extractor, images)
    bank = build_bank(features[:2], 0.1, seed=0)
    export_extractor(extractor, tmp_path / "e.onnx")
    export_scorer(bank, tmp_path / "s.onnx")
    scores, maps = score(Scorer(bank), features)
    e, s = open_session(tmp_path / "e.onnx"), open_session(tmp_path / "s.onnx")
    for i, image in enumerate(images):
        onnx_features = e.run(None, {"image": preprocess([image], PreprocessSpec())})[0]
        onnx_score, onnx_map = s.run(None, {"features": onnx_features})
        assert onnx_score[0] == pytest.approx(scores[i], rel=1e-3, abs=1e-2)
        assert np.abs(onnx_map[0] - maps[i]).max() <= 1e-2 * max(1.0, np.ptp(maps[i]))


def test_bundle_metadata(bundles: dict[str, Path]) -> None:
    bundle = load_bundle(bundles["fp32"])
    assert bundle.meta.data_source == "synthetic"
    assert len(bundle.meta.normal_scores) == 2  # 20% of 8 training images
    assert len(bundle.bundle_hash) == 12
    assert {"recall", "false_reject_rate", "f1"} <= set(bundle.meta.evaluation)
    assert "torch" in bundle.meta.versions


def test_int8_bundle_has_its_own_bank_and_threshold(bundles: dict[str, Path]) -> None:
    fp32, int8 = load_bundle(bundles["fp32"]).meta, load_bundle(bundles["int8"]).meta
    assert fp32.threshold != int8.threshold
    assert fp32.scorer_sha256 != int8.scorer_sha256
    size = {p: (bundles[p] / "extractor.onnx").stat().st_size for p in bundles}
    assert size["int8"] < 0.5 * size["fp32"]


def test_foreign_extractor_is_refused(bundles: dict[str, Path], tmp_path: Path) -> None:
    mixed = tmp_path / "mixed"
    shutil.copytree(bundles["fp32"], mixed)
    shutil.copyfile(bundles["int8"] / "extractor.onnx", mixed / "extractor.onnx")
    with pytest.raises(BundleError, match=r"extractor\.onnx is not the graph"):
        load_bundle(mixed)


def test_changed_threshold_changes_the_hash(bundles: dict[str, Path], tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(bundles["fp32"], copy)
    before = load_bundle(copy).bundle_hash
    assert before == load_bundle(bundles["fp32"]).bundle_hash
    meta = json.loads((copy / "bundle.json").read_text())
    meta["threshold"] += 0.5
    (copy / "bundle.json").write_text(json.dumps(meta))
    assert load_bundle(copy).bundle_hash != before


def test_bundle_remembers_the_pixels_per_part(
    dataset: Path, bundles: dict[str, Path], tmp_path: Path
) -> None:
    stored = json.loads((bundles["fp32"] / "bundle.json").read_text())
    assert "crop_px" not in stored  # so the hashes of older bundles stay as they are
    assert load_bundle(bundles["fp32"]).meta.crop_px == 256
    config = BuildConfig(
        dataset, "synthetic_disc", tmp_path / "b", ratio=0.02, pretrained=False,
        line=Path("configs/line.camera2x.yaml"),
    )  # fmt: skip
    bundle = build_line_bundle(config)
    assert bundle.meta.crop_px == 512
    assert "--config configs/line.camera2x.yaml" in bundle.meta.command
    assert load_bundle(tmp_path / "b").bundle_hash == bundle.bundle_hash
    line = load_config(Path("configs/line.camera2x.yaml"))
    short = line.model_copy(
        update={"simulator": line.simulator.model_copy(update={"duration_s": 2.0})}
    )
    assert sorted(run_line(short, tmp_path / "b").verdicts) == [0]
    with pytest.raises(BundleError, match="512 x 512"):
        run_line(LineConfig(), tmp_path / "b")
    with pytest.raises(BundleError, match="512 x 512"):
        run_robustness(tmp_path / "b", dataset, tmp_path)
    with pytest.raises(BundleError, match="256 x 256"):
        run_line(line, bundles["fp32"])


def test_missing_bundle_and_file(bundles: dict[str, Path], tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="lineguard build"):
        load_bundle(tmp_path)
    copy = tmp_path / "copy"
    shutil.copytree(bundles["fp32"], copy)
    (copy / "scorer.onnx").unlink()
    with pytest.raises(BundleError, match="missing"):
        load_bundle(copy)


def test_inspector_output(bundles: dict[str, Path]) -> None:
    inspector = BundleInspector(load_bundle(bundles["fp32"]))
    image = render_part(3, 256).image
    result = inspector.infer(image)
    assert result.anomaly_map.shape == (224, 224)
    assert result.score > 0
    assert result.extract_ms > 0 and result.score_ms > 0
    assert inspector.infer(image).score == result.score
    assert overlay(image, result.anomaly_map, 1.0).shape == (224, 224, 3)


@pytest.mark.parametrize("precision", ["fp32", "int8"])
def test_bundle_with_another_input_size(dataset: Path, tmp_path: Path, precision: str) -> None:
    config = BuildConfig(
        dataset, "synthetic_disc", tmp_path / "b", ratio=0.05, precision=precision,
        pretrained=False, input_size=320, max_bank=150,
    )  # type: ignore[arg-type]  # fmt: skip
    bundle = build_line_bundle(config)
    assert bundle.spec == PreprocessSpec.for_input(320)
    assert bundle.meta.bank_size == 150
    assert "--input-size 320 --max-bank 150" in bundle.meta.command
    image = render_part(3, 256).image
    result = BundleInspector(bundle).infer(image)
    assert result.anomaly_map.shape == (320, 320)
    assert overlay(image, result.anomaly_map, 1.0).shape == (320, 320, 3)


@pytest.mark.parametrize(
    "change", [{"crop": 200}, {"resize": 300}, {"color": "bgr"}, {"crop": None}]
)
def test_foreign_preprocessing_is_refused(
    bundles: dict[str, Path], tmp_path: Path, change: dict[str, object]
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(bundles["fp32"], copy)
    meta = json.loads((copy / "bundle.json").read_text())
    meta["preprocess"] |= change
    (copy / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(BundleError, match="preprocessing"):
        load_bundle(copy)


def test_runtime_and_pipeline_do_not_import_torch() -> None:
    code = (
        "import sys, lineguard.cli, lineguard.runtime, lineguard.pipeline;"
        "sys.exit('torch' in sys.modules or 'timm' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
