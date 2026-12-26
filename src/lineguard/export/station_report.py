"""The complete station, measured: live with the simulated PLC, and under slow drift."""

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from lineguard.config import (
    AuditConfig,
    DriftConfig,
    LineConfig,
    MonitoringConfig,
    PartSourceConfig,
    PlcConfig,
)
from lineguard.monitoring import Level
from lineguard.parallel import worker_pool
from lineguard.reporting import markdown_table, write_report
from lineguard.runtime import Bundle, load_bundle
from lineguard.simulator import drift_level
from lineguard.station import Station


@dataclass(frozen=True)
class DriftScenario:
    name: str
    gain_end: float = 1.0
    blur_end: float = 0.0
    parts: int = 700
    start_part: int = 150
    ramp_parts: int = 500
    window: int = 50


SCENARIOS = (
    DriftScenario("lamp ageing", gain_end=0.6),
    DriftScenario("lens out of focus", blur_end=1.5),
    DriftScenario("no drift"),
)


def _duration(config: LineConfig, parts: int) -> float:
    belt = config.simulator.belt
    travel = config.vision.trigger_x_px + belt.carrier_size_px / 2 + (parts - 1) * belt.pitch_px
    return travel / belt.speed_px_s + 0.3


def _config(bundle: Bundle, root: Path, audit: Path, line: LineConfig | None = None) -> LineConfig:
    line = line or LineConfig()
    synthetic = bundle.meta.data_source == "synthetic"
    source = PartSourceConfig(
        kind="synthetic" if synthetic else "dataset",
        root=root,
        category=bundle.meta.category,
        split_seed=bundle.meta.seed,
    )
    return line.model_copy(
        update={
            "simulator": line.simulator.model_copy(update={"parts": source}),
            "audit": AuditConfig(root=audit),
        }
    )


def run_drift(scenario: DriftScenario, bundle_path: Path, root: Path) -> dict[str, Any]:
    """Simulated time, inspection inline: reproducible, and as fast as the CPU allows."""
    cv2.setNumThreads(1)  # the scenarios already run in parallel
    with tempfile.TemporaryDirectory() as folder:
        base = _config(load_bundle(bundle_path), root, Path(folder))
        pitch_s = base.simulator.belt.pitch_px / base.simulator.belt.speed_px_s
        first_s = _duration(base, 1) - 0.3
        drift = DriftConfig(
            start_s=first_s + scenario.start_part * pitch_s,
            ramp_s=scenario.ramp_parts * pitch_s,
            brightness_gain_end=scenario.gain_end,
            blur_sigma_end=scenario.blur_end,
        )
        update = {"duration_s": _duration(base, scenario.parts), "drift": drift}
        config = base.model_copy(
            update={
                "simulator": base.simulator.model_copy(update=update),
                "monitoring": MonitoringConfig(window_parts=scenario.window, horizon_parts=300),
                "pipeline": base.pipeline.model_copy(update={"threads": 2}),
            }
        )
        station = Station(config, bundle_path, "drift")
        report = station.run()
    windows = []
    for k, values in enumerate(station.monitor.history):
        parts = range(k * scenario.window, (k + 1) * scenario.window)
        level = drift_level(first_s + parts[-1] * pitch_s, drift.start_s, drift.ramp_s)
        labels, verdicts = report.run.true_labels, report.run.verdicts
        rejected = [p for p in parts if verdicts.get(p) != "OK"]
        windows.append(
            {
                "window": k,
                "gain": 1 + level * (scenario.gain_end - 1),
                "blur": level * scenario.blur_end,
                "brightness": values.get("brightness"),
                "sharpness": values.get("sharpness"),
                "good_rejected": sum(labels[p] == 0 for p in rejected),
                "good": sum(labels[p] == 0 for p in parts),
                "defects_escaped": sum(labels[p] == 1 and p not in rejected for p in parts),
                "defective": sum(labels[p] == 1 for p in parts),
            }
        )
    events = [
        {"window": e.window, "signal": e.signal, "level": e.level.name, "message": e.message}
        for e in station.monitor.events
    ]
    return {"scenario": scenario.__dict__, "windows": windows, "events": events}


def run_live(
    bundle_path: Path,
    root: Path,
    parts: int,
    url: str | None = None,
    line: LineConfig | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        config = _config(load_bundle(bundle_path), root, Path(folder), line)
        simulator = config.simulator.model_copy(update={"duration_s": _duration(config, parts)})
        plc = PlcConfig(url=url) if url else config.plc
        config = config.model_copy(update={"simulator": simulator, "plc": plc})
        report = Station(config, bundle_path, "live", live=True, plc="mock").run()
    return {
        "parts": len(report.run.true_labels),
        "gate": report.gate_confusion,
        "plc": report.plc,
        "link": report.link,
        "uninspected": report.run.counters.get("UNINSPECTED", 0),
        "dropped_frames": report.run.dropped_frames,
        "ack_ms": report.ack_ms,
        "trigger_to_ack_ms": report.trigger_to_ack_ms,
        "latency_ms": report.run.latency_ms,
        "audit": report.audit,
    }


def run_station_report(
    bundle_path: Path,
    root: Path,
    live_parts: int,
    out_dir: Path,
    url: str | None = None,
    scenarios: Sequence[DriftScenario] = SCENARIOS,
) -> Path:
    meta = load_bundle(bundle_path).meta
    with worker_pool(len(scenarios)) as pool:
        jobs = [pool.submit(run_drift, s, bundle_path, root) for s in scenarios]
        drifts = [job.result() for job in jobs]
    live = run_live(bundle_path, root, live_parts, url)  # timed, so nothing runs next to it
    results = {"bundle": meta.command, "live": live, "drift": drifts}
    return write_report(
        out_dir,
        f"station_{meta.data_source}_{meta.category}",
        title=f"Complete station: {meta.data_source} / {meta.category}",
        data_source=meta.data_source,
        command=f"{meta.command} && lineguard station-report --bundle {bundle_path} --data {root}",
        seed=0,
        results=results,
        body=_body(live, drifts),
    )


def _drift_section(drift: dict[str, Any]) -> str:
    rows = [
        [
            *(w["window"], f"{w['gain']:.2f}", f"{w['blur']:.2f}"),
            *(f"{w[k]:.2f}" for k in ("brightness", "sharpness")),
            f"{w['good_rejected']} / {w['good']}",
            f"{w['defects_escaped']} / {w['defective']}",
        ]
        for w in drift["windows"]
    ]
    header = ["window", "true gain", "true blur", "brightness", "sharpness"]
    header += ["good parts rejected", "defects escaped"]
    raised = [
        f"- Window {e['window']}, {e['level']}: {e['message']}."
        for e in drift["events"]
        if e["level"] != Level.OK.name
    ]
    alerts = "\n".join(raised) or "No alert."
    return (
        f"### {drift['scenario']['name'].capitalize()}\n\n{alerts}\n\n"
        f"{markdown_table(header, rows)}\n"
    )


def _body(live: dict[str, Any], drifts: list[dict[str, Any]]) -> str:
    decision, ack = live["latency_ms"]["trigger_to_publish"], live["ack_ms"]
    rows = [
        ["trigger to decision", *(decision[p] for p in ("p50", "p95", "p99"))],
        ["decision to PLC acknowledgement", *(ack[p] for p in ("p50", "p95", "p99"))],
    ]
    total = live["trigger_to_ack_ms"]
    rows.append(["trigger to PLC acknowledgement", *(total[p] for p in ("p50", "p95", "p99"))])
    met = "met" if total["p95"] <= 150 else "not met"
    sections = "\n".join(_drift_section(d) for d in drifts)
    return f"""
Camera, belt, PLC and reject gate are simulated. The OPC UA communication is real, over
the loopback interface.

## Live run with the simulated PLC

{live["parts"]} parts at 60 parts per minute.

- At the reject gate: {live["gate"]}.
- Results acknowledged by the PLC: {live["link"].get("acknowledged", 0)}.
  UNINSPECTED: {live["uninspected"]}. Rejected without a result:
  {live["plc"]["no_result_rejects"]}. Dropped frames: {live["dropped_frames"]}.
- Design target NFR-02, trigger to acknowledged result p95 at most 150 ms: {met}
  ({total["p95"]:.1f} ms).

{markdown_table(["step (ms)", "p50", "p95", "p99"], rows)}

## Slow drift, seen by the health monitoring

{drifts[0]["scenario"]["parts"]} parts per scenario in simulated time. Drift starts at part
{drifts[0]["scenario"]["start_part"]} and grows for {drifts[0]["scenario"]["ramp_parts"]} parts.
Windows of {drifts[0]["scenario"]["window"]} parts (the default is 200) keep the runs short;
the NOK rate of the first window is the reference. Brightness and sharpness
are relative to the parts the bundle was validated with. True gain and blur are those at
the end of the window.

{sections}
"""
