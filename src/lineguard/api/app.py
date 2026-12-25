"""Read-only status API of the station."""

import threading
from collections.abc import Mapping
from typing import Any, Protocol

import uvicorn
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse, PlainTextResponse


class StationView(Protocol):
    """What the API may see. Nothing here can change the station."""

    def health(self) -> dict[str, str]:
        """Problem per component; empty when the station is healthy."""
        ...

    def status(self) -> dict[str, Any]: ...

    def latest_nok(self) -> dict[str, Any] | None: ...


def _escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def prometheus_text(status: Mapping[str, Any]) -> str:
    """Prometheus exposition format, written by hand to save a dependency."""
    lines: list[str] = []

    def metric(name: str, kind: str, samples: list[tuple[dict[str, str], float]]) -> None:
        lines.append(f"# TYPE lineguard_{name} {kind}")
        for labels, value in samples:
            text = ",".join(f'{k}="{_escape(v)}"' for k, v in labels.items())
            suffix = f"{{{text}}}" if text else ""
            lines.append(f"lineguard_{name}{suffix} {value}")

    counters = [({"event": k}, float(v)) for k, v in sorted(status["counters"].items())]
    metric("events_total", "counter", counters)
    metric(
        "stage_latency_ms",
        "gauge",
        [
            ({"stage": stage, "quantile": q}, float(values[p]))
            for stage, values in sorted(status["latency_ms"].items())
            for q, p in (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99"))
        ],
    )
    monitoring = status["monitoring"]
    values = [({"name": k}, float(v)) for k, v in sorted(monitoring["values"].items())]
    metric("monitor_value", "gauge", values)
    alerts = [
        ({"signal": k}, {"warning": 1.0, "critical": 2.0}[v])
        for k, v in sorted(monitoring["alerts"].items())
    ]
    metric("alert_level", "gauge", alerts)
    info = {k: str(status[k]) for k in ("bundle_hash", "config_hash")}
    metric("station_info", "gauge", [(info, 1.0)])
    metric("station_ready", "gauge", [({}, float(status["station_state"] == "ready"))])
    return "\n".join(lines) + "\n"


def create_app(station: StationView) -> FastAPI:
    app = FastAPI(title="LineGuard-CV station status", docs_url=None, redoc_url=None)

    @app.get("/healthz")
    def healthz() -> Response:
        problems = station.health()
        content = {"status": "degraded" if problems else "ok", "problems": problems}
        return JSONResponse(content, status_code=503 if problems else 200)

    @app.get("/status")
    def status() -> dict[str, Any]:
        return station.status()

    @app.get("/metrics")
    def metrics() -> PlainTextResponse:
        text = prometheus_text(station.status())
        return PlainTextResponse(text, media_type="text/plain; version=0.0.4")

    @app.get("/nok/latest")
    def latest_nok() -> dict[str, Any]:
        record = station.latest_nok()
        if record is None:
            raise HTTPException(status_code=404, detail="no NOK part recorded in this run")
        return record

    return app


class ApiServer:
    """uvicorn in a background thread."""

    def __init__(self, station: StationView, host: str, port: int) -> None:
        config = uvicorn.Config(create_app(station), host=host, port=port, log_level="warning")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="api", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5.0)
