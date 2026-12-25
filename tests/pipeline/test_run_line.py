from pathlib import Path

import pytest

pytest.importorskip("torch")

from lineguard.cli import main
from lineguard.config import LineConfig, SimulatorConfig
from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.pipeline import run_line
from lineguard.simulator import write_synthetic_category


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("run")
    write_synthetic_category(root, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    out = root / "bundle"
    build_line_bundle(BuildConfig(root, "synthetic_disc", out, ratio=0.02, pretrained=False))
    return out


def test_offline_run_is_reproducible(bundle: Path) -> None:
    config = LineConfig(simulator=SimulatorConfig(duration_s=4.0))
    first, second = run_line(config, bundle), run_line(config, bundle)
    assert first.verdicts == second.verdicts
    assert sorted(first.verdicts) == sorted(first.true_labels) == [0, 1, 2]
    assert sum(first.confusion.values()) == 3


def test_live_run_gives_every_part_a_result(bundle: Path) -> None:
    config = LineConfig(simulator=SimulatorConfig(duration_s=2.9))
    report = run_line(config, bundle, live=True)
    assert sorted(report.verdicts) == [0, 1]
    assert report.latency_ms["trigger_to_publish"]["p95"] < 500


def test_cli_run(bundle: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(["run", "--bundle", str(bundle), "--duration", "2.0", "--audit-dir", str(tmp_path)])
        == 0
    )
    assert "against ground truth" in capsys.readouterr().out
    assert main(["run", "--bundle", str(bundle / "nothing"), "--duration", "2.0"]) == 1
