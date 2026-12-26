import urllib.request
from typing import Any

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from lineguard.api import ApiServer, create_app
from tests.plc.helpers import eventually, free_url


class FakeStation:
    def __init__(self) -> None:
        self.problems: dict[str, str] = {}
        self.nok: dict[str, Any] | None = None

    def health(self) -> dict[str, str]:
        return self.problems

    def status(self) -> dict[str, Any]:
        return {
            "station_state": "ready",
            "bundle_hash": "abc",
            "config_hash": 'q"uote',
            "counters": {"parts": 3, "OK": 2},
            "latency_ms": {"score": {"p50": 1.0, "p95": 2.0, "p99": 3.0, "n": 3}},
            "monitoring": {"values": {"brightness": 0.9}, "alerts": {"brightness": "warning"}},
        }

    def latest_nok(self) -> dict[str, Any] | None:
        return self.nok


@pytest.fixture
def station() -> FakeStation:
    return FakeStation()


@pytest.fixture
def client(station: FakeStation) -> TestClient:
    return TestClient(create_app(station))


def test_health(client: TestClient, station: FakeStation) -> None:
    assert client.get("/healthz").json() == {"status": "ok", "problems": {}}
    station.problems = {"plc": "fault"}
    response = client.get("/healthz")
    assert response.status_code == 503
    assert response.json()["problems"] == {"plc": "fault"}


def test_status_and_latest_nok(client: TestClient, station: FakeStation) -> None:
    assert client.get("/status").json()["counters"]["parts"] == 3
    assert client.get("/nok/latest").status_code == 404
    station.nok = {"part_id": 7}
    assert client.get("/nok/latest").json() == {"part_id": 7}


def test_metrics_format(client: TestClient) -> None:
    response = client.get("/metrics")
    assert response.headers["content-type"].startswith("text/plain")
    lines = response.text.splitlines()
    assert 'lineguard_events_total{event="parts"} 3.0' in lines
    assert 'lineguard_stage_latency_ms{stage="score",quantile="0.95"} 2.0' in lines
    assert 'lineguard_alert_level{signal="brightness"} 1.0' in lines
    assert "lineguard_station_ready 1.0" in lines
    assert any(r'config_hash="q\"uote"' in line for line in lines)


def test_only_the_documented_paths_exist(client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", ["/healthz", "/status", "/metrics", "/nok/latest"])
def test_api_is_read_only(client: TestClient, path: str) -> None:
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)(path).status_code == 405


def test_server_thread_starts_and_stops(station: FakeStation) -> None:
    port = int(free_url().rsplit(":", 1)[1].split("/")[0])
    server = ApiServer(station, "127.0.0.1", port)
    server.start()

    def answers() -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1) as reply:
                return bool(reply.status == 200)
        except OSError:
            return False

    assert eventually(answers)
    server.stop()
    assert not answers()
