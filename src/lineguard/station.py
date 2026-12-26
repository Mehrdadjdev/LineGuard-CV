"""The complete station: pipeline, PLC link, audit log, monitoring and status API."""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lineguard.audit import AuditLog
from lineguard.config import LineConfig
from lineguard.detection import Detector
from lineguard.monitoring import HealthMonitor, Level
from lineguard.pipeline import (
    MemorySink,
    MonotonicClock,
    RunReport,
    SimulatedClock,
    build_pipeline,
    drive,
    line_hash,
)
from lineguard.reporting import percentiles
from lineguard.runtime import load_bundle

if TYPE_CHECKING:
    from lineguard.plc import GateDecision
    from lineguard.plc.client import PlcClient
    from lineguard.plc.mock_server import MockPlc
    from lineguard.plc.photo_eye import RemotePhotoEye

logger = logging.getLogger(__name__)
_READY_TIMEOUT_S = 10.0


@dataclass
class StationReport:
    """Result of a run. The gate columns exist only with the simulated PLC in-process."""

    run: RunReport
    plc: dict[str, int] = field(default_factory=dict)
    link: dict[str, int] = field(default_factory=dict)
    ack_ms: dict[str, float] = field(default_factory=dict)
    trigger_to_ack_ms: dict[str, float] = field(default_factory=dict)
    gate: dict[int, bool] = field(default_factory=dict)  # part_id to passed
    audit: dict[str, int] = field(default_factory=dict)
    alerts: list[str] = field(default_factory=list)

    @property
    def gate_confusion(self) -> dict[str, int]:
        """What physically happened to good and defective parts at the reject gate."""
        table = {"good_passed": 0, "good_rejected": 0, "defect_rejected": 0, "defect_escaped": 0}
        for part_id, passed in self.gate.items():
            if self.run.true_labels[part_id] == 0:
                table["good_passed" if passed else "good_rejected"] += 1
            else:
                table["defect_escaped" if passed else "defect_rejected"] += 1
        return table


class Station:
    """Wires the components for one run and offers the read-only view for the API.

    ``plc`` is ``"none"``, ``"mock"`` for a simulated PLC in this process, or the OPC UA URL
    of a PLC. Runs with a PLC are always in real time.
    """

    def __init__(
        self,
        config: LineConfig,
        bundle_path: Path,
        run_id: str,
        *,
        live: bool = False,
        plc: str = "none",
        api: bool = False,
        detector: Detector | None = None,
    ) -> None:
        if plc != "none" and not live:
            raise ValueError("a run with a PLC needs the real clock: use live mode")
        self.config = config
        self._live = live
        self._bundle = load_bundle(bundle_path)
        self._config_hash = line_hash(config)
        # The system-wide monotonic clock is shared with a simulated PLC on the same host.
        self.clock = MonotonicClock(system=True) if live else SimulatedClock()
        self.plc: MockPlc | None = None
        self.client: PlcClient | None = None
        self._photo_eye: RemotePhotoEye | None = None
        self._api = self._make_api() if api else None
        if plc != "none":
            self._make_plc(plc)
        self.audit = AuditLog(config.audit, run_id, threaded=live)
        meta = self._bundle.meta
        self.monitor = HealthMonitor(
            config.monitoring, meta.normal_scores, meta.threshold, meta.normal_quality
        )
        self.pipeline = build_pipeline(
            config,
            self._bundle,
            self.client or MemorySink(),
            self.clock,
            observers=(self.audit, self.monitor),
            threaded=live,
            detector=detector,
        )

    def _make_api(self) -> Any:
        from lineguard.api import ApiServer

        return ApiServer(self, self.config.api.host, self.config.api.port)

    def _make_plc(self, plc: str) -> None:
        from lineguard.plc.client import PlcClient
        from lineguard.plc.mock_server import MockPlc
        from lineguard.plc.photo_eye import RemotePhotoEye

        plc_config = self.config.plc
        deadline_s = self.config.pipeline.deadline_ms / 1e3
        if plc == "mock":
            self.plc = MockPlc(plc_config, self.clock, deadline_s)
        else:
            plc_config = plc_config.model_copy(update={"url": plc})
            self._photo_eye = RemotePhotoEye(plc)
        self.client = PlcClient(plc_config, self.clock, deadline_s)

    # -- run --------------------------------------------------------------------------

    def run(self, warmup_parts: int = 0) -> StationReport:
        arrivals: dict[float, int] = {}

        def part_at_trigger(part_id: int, t_s: float) -> None:
            arrivals[t_s] = part_id
            if self.plc is not None:
                self.plc.part_present(t_s)
            if self._photo_eye is not None:
                self._photo_eye.part_present(t_s)

        self._start()
        try:
            run = drive(
                self.config,
                self.pipeline,
                self.clock,
                live=self._live,
                on_trigger=part_at_trigger,
                warmup_parts=warmup_parts,
            )
            if self.client is not None:  # let the last parts reach the reject gate
                time.sleep(self.config.plc.gate_delay_s + 0.2)
        finally:
            self._stop()
        report = StationReport(run, audit=self.audit.counters)
        report.alerts = [
            f"window {e.window}: {e.level.name.lower()}: {e.message}" for e in self.monitor.events
        ]
        if self.client is not None:
            report.link = self.client.counters
            if self.client.ack_ms:
                report.ack_ms = percentiles(self.client.ack_ms)
                report.trigger_to_ack_ms = percentiles(self.client.trigger_to_ack_ms)
        if self.plc is not None:
            report.plc = self.plc.counters
            decisions: list[GateDecision] = self.plc.decisions
            # The gate is closed unless an OK opens it. Parts that a restarted PLC has
            # forgotten have no decision and are rejected as well.
            report.gate = dict.fromkeys(arrivals.values(), False)
            report.gate |= {arrivals[d.t_present_s]: d.passed for d in decisions}
        return report

    def _start(self) -> None:
        if self.plc is not None:
            self.plc.start()
        if self.client is not None:
            self.client.start()
            if not self.client.wait_ready(_READY_TIMEOUT_S):
                # The line still runs: every part is audited as undelivered and rejected.
                logger.error("PLC not reachable; the station starts in fault state")
        if self._photo_eye is not None:
            self._photo_eye.start()
        if self._api is not None:
            self._api.start()

    def _stop(self) -> None:
        self.audit.close()
        for part in (self._api, self._photo_eye, self.client, self.plc):
            if part is not None:
                part.stop()

    # -- StationView --------------------------------------------------------------------

    @property
    def state(self) -> str:
        return "ready" if self.client is None else self.client.state.name.lower()

    def health(self) -> dict[str, str]:
        problems = {}
        if self.state != "ready":
            problems["plc"] = self.state
        if errors := self.audit.counters["errors"]:
            problems["audit"] = f"{errors} records could not be written"
        for signal, level in self.monitor.active_alerts.items():
            if level is Level.CRITICAL:
                problems[signal] = "critical"
        return problems

    def status(self) -> dict[str, Any]:
        link = self.client.counters if self.client is not None else {}
        counters = self.pipeline.counters | {f"plc_{k}": v for k, v in link.items()}
        counters |= {f"audit_{k}": v for k, v in self.audit.counters.items()}
        return {
            "station_state": self.state,
            "line_time_s": self.clock.now(),
            "bundle_hash": self._bundle.bundle_hash,
            "config_hash": self._config_hash,
            "threshold": self._bundle.meta.threshold,
            "counters": counters,
            "latency_ms": self.pipeline.profiler.summary(),
            "monitoring": self.monitor.snapshot(),
        }

    def latest_nok(self) -> dict[str, Any] | None:
        record = self.audit.latest_nok
        return None if record is None else record.model_dump(mode="json")
