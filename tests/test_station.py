"""M5 acceptance: the whole station against the simulated PLC over real OPC UA."""

import json
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("asyncua")
pytest.importorskip("fastapi")

from lineguard.api.app import prometheus_text
from lineguard.audit import read_records
from lineguard.config import (
    ApiConfig,
    AuditConfig,
    DefectConfig,
    DetectorConfig,
    LineConfig,
    SimulatorConfig,
)
from lineguard.detection import ClassicalDetector, Detection
from lineguard.export.build import BuildConfig, build_line_bundle
from lineguard.simulator import ConveyorSimulator, Frame, write_synthetic_category
from lineguard.station import Station
from tests.plc.helpers import eventually, fast_config, free_url


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("station")
    write_synthetic_category(root, n_train=5, n_test_good=2, n_test_per_defect=1, size=272)
    out = root / "bundle"
    build_line_bundle(BuildConfig(root, "synthetic_disc", out, ratio=0.02, pretrained=False))
    return out


def config(tmp_path: Path, parts: int, **changes: Any) -> LineConfig:
    port = int(free_url().rsplit(":", 1)[1].split("/")[0])
    simulator = SimulatorConfig(
        duration_s=1.65 + (parts - 1) + 0.2, defects=DefectConfig(rate=0.4), seed=1
    )
    values = {
        "simulator": simulator,
        "plc": fast_config(),
        "audit": AuditConfig(root=tmp_path),
        "api": ApiConfig(port=port),
    }
    return LineConfig(**(values | changes))


def test_gate_follows_the_published_verdicts(bundle: Path, tmp_path: Path) -> None:
    station = Station(config(tmp_path, 5), bundle, "r", live=True, plc="mock", api=True)
    base = f"http://127.0.0.1:{station.config.api.port}"
    seen: dict[str, Any] = {}

    def look() -> None:
        def ready() -> bool:
            try:
                with urllib.request.urlopen(f"{base}/status", timeout=1) as reply:
                    seen["status"] = json.load(reply)
                return bool(seen["status"]["counters"].get("parts", 0) >= 2)
            except OSError:
                return False

        if eventually(ready, 10.0):
            with urllib.request.urlopen(f"{base}/healthz", timeout=1) as reply:
                seen["health"] = json.load(reply)

    observer = threading.Thread(target=look)
    observer.start()
    report = station.run()
    observer.join()

    assert sorted(report.gate) == sorted(report.run.true_labels) == [0, 1, 2, 3, 4]
    for part_id, passed in report.gate.items():
        assert passed == (report.run.verdicts[part_id] == "OK")
    assert report.plc["no_result_rejects"] == report.plc["unmatched_results"] == 0
    assert report.link["acknowledged"] == 5
    assert report.run.latency_ms["trigger_to_publish"]["p95"] < 500
    records = read_records(tmp_path / "r")
    nok = [k for k, v in report.run.verdicts.items() if v != "OK"]
    assert sorted(r.part_id for r in records) == nok
    assert len((tmp_path / "r" / "index.jsonl").read_text().splitlines()) == len(nok)
    metrics = prometheus_text(station.status()).splitlines()
    for name, value in report.run.counters.items():
        assert f'lineguard_events_total{{event="{name}"}} {float(value)}' in metrics
    assert all(r.delivered and r.bundle_hash and r.config_hash for r in records)
    assert seen["health"] == {"status": "ok", "problems": {}}
    assert seen["status"]["station_state"] == "ready"


class _BlindFor(ClassicalDetector):
    """Does not see the carrier while part ``victim`` crosses the camera view."""

    def __init__(self, victim: int) -> None:
        super().__init__(DetectorConfig())
        self.victim = victim
        self.frame = -1

    def detect(self, image: np.ndarray) -> list[Detection]:
        self.frame += 1
        found = super().detect(image)
        # Centre of part k at frame n, nominal belt: 480 n / 30 - 144 - 480 k.
        x = 16 * self.frame - 144 - 480 * self.victim
        return [d for d in found if abs((d.bbox_xyxy[0] + d.bbox_xyxy[2]) / 2 - x) > 200]


def test_missed_part_is_rejected_and_the_others_are_not_affected(
    bundle: Path, tmp_path: Path
) -> None:
    station = Station(
        config(tmp_path, 4), bundle, "r", live=True, plc="mock", detector=_BlindFor(1)
    )
    report = station.run()
    assert sorted(report.gate) == [0, 1, 2, 3]
    assert report.gate[1] is False
    assert report.plc["no_result_rejects"] == 1
    assert report.run.counters["parts"] == 3
    assert sorted(report.run.verdicts) == [0, 2, 3]
    assert all(report.gate[k] == (v == "OK") for k, v in report.run.verdicts.items())


def test_plc_outage_is_audited_and_the_station_recovers(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Production heartbeat and a short backoff limit: with the short timeouts of the other
    # tests, a busy machine needs too many attempts to connect again.
    plc_config = fast_config(heartbeat_period_s=0.2, heartbeat_timeout_s=1.0, reconnect_max_s=0.5)
    line = config(tmp_path, 60, plc=plc_config)  # upper limit; the belt stops after recovery
    station = Station(line, bundle, "r", live=True, plc="mock")
    plc, client = station.plc, station.client
    assert plc is not None and client is not None
    recovered = threading.Event()

    class BeltUntilRecovery(ConveyorSimulator):
        """How long the simulated PLC takes to start again depends on the machine."""

        def __iter__(self) -> Iterator[Frame]:
            for frame in super().__iter__():
                yield frame
                between_parts = 0.2 <= (frame.t_s - 1.65) % 1.0 <= 0.5
                if recovered.is_set() and between_parts:
                    return

    monkeypatch.setattr("lineguard.pipeline.run.ConveyorSimulator", BeltUntilRecovery)

    def outage() -> None:
        eventually(lambda: station.pipeline.counters.get("parts", 0) >= 2, 15.0)
        time.sleep(0.5)
        plc.stop()
        eventually(lambda: station.pipeline.counters.get("parts", 0) >= 4, 15.0)
        time.sleep(0.5)
        before = client.counters["acknowledged"]
        plc.start()
        eventually(lambda: client.counters["acknowledged"] >= before + 2, 45.0)
        recovered.set()

    thread = threading.Thread(target=outage)
    thread.start()
    report = station.run()
    thread.join()
    records = {r.part_id: r for r in read_records(tmp_path / "r")}
    lost = [k for k, r in records.items() if not r.delivered]
    assert {2, 3} <= set(lost)
    assert lost == list(range(min(lost), max(lost) + 1))  # the whole outage, nothing else
    parts = len(report.run.true_labels)
    assert sorted(report.gate) == list(range(parts))
    assert not any(report.gate[k] for k in lost)
    assert max(lost) < parts - 1  # deliveries resumed
    assert report.link["acknowledged"] == parts - len(lost)
    assert report.run.counters["parts"] == parts  # inspection never stopped


def test_slow_detector_drops_frames_and_says_so(bundle: Path, tmp_path: Path) -> None:
    class Slow(ClassicalDetector):
        def detect(self, image: np.ndarray) -> list[Detection]:
            time.sleep(0.05)
            return super().detect(image)

    station = Station(config(tmp_path, 2), bundle, "r", live=True, detector=Slow(DetectorConfig()))
    report = station.run()
    assert report.run.dropped_frames > 0
    assert station.status()["counters"]["dropped_frames"] == report.run.dropped_frames
    assert report.run.counters["parts"] == 2


def test_unreachable_plc_does_not_stop_the_inspection(
    bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("lineguard.station._READY_TIMEOUT_S", 0.2)
    station = Station(config(tmp_path, 1), bundle, "r", live=True, plc=free_url())
    report = station.run()
    assert report.run.counters["parts"] == 1
    assert [r.delivered for r in read_records(tmp_path / "r")] == [False]
    assert station.health() == {"plc": "fault"}


def test_simulated_time_without_plc(bundle: Path, tmp_path: Path) -> None:
    line = config(tmp_path, 3)
    reports = [Station(line, bundle, name).run() for name in ("a", "b")]
    assert reports[0].run.verdicts == reports[1].run.verdicts
    assert reports[0].audit["errors"] == 0
    with pytest.raises(ValueError, match="real clock"):
        Station(line, bundle, "c", plc="mock")
