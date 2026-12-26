import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("asyncua")

from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.export.robustness import run_robustness, usable_range
from lineguard.export.station_report import DriftScenario, run_station_report
from lineguard.simulator import write_synthetic_category
from tests.plc.helpers import free_url


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("reports")
    write_synthetic_category(root, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    build_line_bundle(
        BuildConfig(root, "synthetic_disc", root / "bundle", ratio=0.02, pretrained=False)
    )
    return root


def test_station_report(root: Path, tmp_path: Path) -> None:
    dark = DriftScenario("dark", gain_end=0.5, parts=15, start_part=3, ramp_parts=3, window=3)
    path = run_station_report(root / "bundle", root, 2, tmp_path, free_url(), [dark])
    results = json.loads(path.read_text())["results"]
    live = results["live"]
    assert live["parts"] == sum(live["gate"].values()) == live["link"]["acknowledged"] == 2
    (drift,) = results["drift"]
    assert [w["window"] for w in drift["windows"]] == [0, 1, 2, 3, 4]
    assert drift["windows"][0]["gain"] == 1.0
    assert drift["windows"][-1]["gain"] == pytest.approx(0.5)
    assert drift["windows"][-1]["brightness"] == pytest.approx(0.5, abs=0.05)
    assert drift["windows"][-1]["sharpness"] == pytest.approx(1.0, abs=0.35)
    assert "brightness" in {e["signal"] for e in drift["events"]}


def test_robustness_report(root: Path, tmp_path: Path) -> None:
    path = run_robustness(root / "bundle", root, tmp_path)
    results = json.loads(path.read_text())["results"]
    nominal = next(r for r in results["sweeps"]["gain"] if r["gain"] == 1.0)
    assert nominal["brightness"] == pytest.approx(1.0)
    assert nominal["acceptable"]
    good = results["by_type"][0]
    assert good["type"] == "good"
    assert sum(t["parts"] for t in results["by_type"]) == results["good"] + results["defective"]
    low, high = results["usable_gain"]
    assert low <= 1.0 <= high


def test_usable_range_stops_at_the_first_bad_level() -> None:
    flags = [True, False, True, True, True, False, True]
    rows = [{"gain": 0.7 + 0.1 * k, "acceptable": ok} for k, ok in enumerate(flags)]
    rows[3]["gain"] = 1.0
    low, high = usable_range(rows, "gain", 1.0)
    assert (low, high) == (pytest.approx(0.9), pytest.approx(1.1))
