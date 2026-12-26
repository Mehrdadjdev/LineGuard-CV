from dataclasses import replace
from pathlib import Path

import cv2
import pytest

pytest.importorskip("torch")

from lineguard.cli import main
from lineguard.demo import DemoConfig, run_demo
from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.runtime import load_bundle
from lineguard.simulator import write_synthetic_category


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("demo")
    write_synthetic_category(root, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    out = root / "bundle"
    build_line_bundle(BuildConfig(root, "synthetic_disc", out, ratio=0.02, pretrained=False))
    return out


def test_video(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "demo.mp4"
    assert main(["demo", "--bundle", str(bundle), "--out", str(out), "--duration", "3"]) == 0
    video = cv2.VideoCapture(str(out))
    assert int(video.get(cv2.CAP_PROP_FRAME_COUNT)) == 90
    assert video.read()[1].shape == (720, 1280, 3)


def test_gate_counts(bundle: Path, tmp_path: Path) -> None:
    gate = run_demo(DemoConfig(bundle, tmp_path / "demo.mp4", duration_s=4.0))
    assert sum(gate.values()) == 2  # parts triggered at 1.6 s and 2.6 s reach the gate


def test_only_synthetic_parts_are_shown(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = load_bundle(bundle)
    licensed = replace(real, meta=real.meta.model_copy(update={"data_source": "mvtec"}))
    monkeypatch.setattr("lineguard.demo.load_bundle", lambda _: licensed)
    with pytest.raises(ValueError, match="synthetic parts only"):
        run_demo(DemoConfig(bundle, tmp_path / "demo.mp4"))
