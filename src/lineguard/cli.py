"""LineGuard-CV command line: simulate the line and work with its data."""

import argparse
import logging
import signal
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lineguard import __version__
from lineguard.config import SimulatorConfig, load_config
from lineguard.data import scan_category, summarize
from lineguard.simulator import write_run, write_synthetic_category


def _gen_data(args: argparse.Namespace) -> int:
    base = write_synthetic_category(
        root=args.out,
        category=args.category,
        n_train=args.n_train,
        n_test_good=args.n_test_good,
        n_test_per_defect=args.n_test_per_defect,
        size=args.size,
        seed=args.seed,
    )
    counts = summarize(scan_category(args.out, args.category))
    print(f"wrote {sum(counts.values())} synthetic images to {base}: {counts}")
    return 0


def _simulator_config(args: argparse.Namespace) -> SimulatorConfig:
    """Load the simulator section and apply command line overrides, with validation."""
    config = load_config(args.config).simulator
    overrides: dict[str, Any] = {}
    if args.duration is not None:
        overrides["duration_s"] = args.duration
    if args.seed is not None:
        overrides["seed"] = args.seed
    return SimulatorConfig.model_validate(config.model_dump() | overrides)


def _simulate(args: argparse.Namespace) -> int:
    summary = write_run(_simulator_config(args), args.out, video=not args.no_video)
    print(
        f"wrote {summary.n_frames} frames, {summary.n_parts} parts "
        f"({summary.n_defective} defective) to {args.out}, "
        f"frames sha256 {summary.frames_sha256[:16]}"
    )
    return 0


def _track_eval(args: argparse.Namespace) -> int:
    from lineguard.tracking.evaluate import run_tracking_report

    results = run_tracking_report(args.parts, args.seed, args.out)
    for r in results:
        print(
            f"{r.name}: {len(r.triggered_ids)}/{r.n_parts} parts triggered, "
            f"{r.identity_switches} identity switches, quad IoU min {r.quad_iou_min:.3f}"
        )
    return 0 if all(r.counts_match for r in results) else 1


def _evaluate(args: argparse.Namespace) -> int:
    from lineguard.anomaly.evaluate import EvaluationConfig, run_evaluation

    config = EvaluationConfig(
        root=args.data,
        category=args.category,
        backbones=tuple(args.backbones),
        seed=args.seed,
        device=args.device,
    )
    path = run_evaluation(config, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _build(args: argparse.Namespace) -> int:
    from lineguard.export.build import BuildConfig, build_line_bundle

    bundle = build_line_bundle(
        BuildConfig(
            root=args.data,
            category=args.category,
            out=args.out,
            backbone=args.backbone,
            ratio=args.ratio,
            precision=args.precision,
            calibration_mode=args.calibration,
            seed=args.seed,
            pretrained=not args.random_weights,
            input_size=args.input_size,
            max_bank=args.max_bank,
            line=args.config,
        )
    )
    metrics = ", ".join(f"{k} {v:.3f}" for k, v in bundle.meta.evaluation.items())
    print(f"wrote bundle {bundle.bundle_hash} to {bundle.path}, {metrics}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from lineguard.station import Station

    config = load_config(args.config)
    updates: dict[str, Any] = {"simulator": _simulator_config(args)}
    if args.audit_dir is not None:
        updates["audit"] = config.audit.model_copy(update={"root": args.audit_dir})
    config = config.model_copy(update=updates)
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    live = args.live or args.plc != "none"
    station = Station(config, args.bundle, run_id, live=live, plc=args.plc, api=args.api)
    report = station.run()
    run = report.run
    print(f"counters: {run.counters}")
    print(f"against ground truth: {run.confusion}, dropped frames: {run.dropped_frames}")
    if args.plc != "none":
        print(f"PLC link: {report.link}, publish to acknowledge (ms): {report.ack_ms}")
    if report.gate:
        print(f"simulated reject gate: {report.gate_confusion}, PLC counters: {report.plc}")
    print(f"audit: {report.audit} in {station.audit.run_dir}")
    for alert in report.alerts:
        print(f"alert: {alert}")
    for stage, values in run.latency_ms.items():
        print(f"{stage:>20}: p50 {values['p50']:8.2f} ms   p95 {values['p95']:8.2f} ms")
    return 0


def _demo(args: argparse.Namespace) -> int:
    from lineguard.demo import DemoConfig, run_demo

    gate = run_demo(DemoConfig(args.bundle, args.out, args.duration, args.seed))
    print(f"wrote {args.out}, simulated reject gate: {gate}")
    return 0


def _plc_mock(args: argparse.Namespace) -> int:
    from lineguard.pipeline import MonotonicClock
    from lineguard.plc.mock_server import MockPlc

    config = load_config(args.config)
    url = config.plc.model_copy(update={"url": args.url} if args.url else {})
    plc = MockPlc(url, MonotonicClock(system=True), config.pipeline.deadline_ms / 1e3)
    plc.start()
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # how containers are stopped
    print(f"simulated PLC at {url.url}, stop with Ctrl+C", flush=True)
    seen = 0
    try:
        while True:
            time.sleep(0.2)
            decisions = plc.decisions
            for decision in decisions[seen:]:
                code = decision.result.code.name if decision.result else "no result"
                action = "pass" if decision.passed else "REJECT"
                print(f"part {decision.index}: {code} -> {action}", flush=True)
            seen = len(decisions)
    except KeyboardInterrupt:
        return 0
    finally:
        plc.stop()


def _robustness(args: argparse.Namespace) -> int:
    from lineguard.export.robustness import run_robustness

    path = run_robustness(args.bundle, args.data, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _bench(args: argparse.Namespace) -> int:
    from lineguard.export.bench import BenchConfig, run_bench

    config = BenchConfig(
        root=args.data,
        category=args.category,
        backbones=tuple(args.backbones),
        parts=args.parts,
        live_parts=args.live_parts,
        seed=args.seed,
    )
    path = run_bench(config, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _input_size(args: argparse.Namespace) -> int:
    from lineguard.export.input_size import InputSizeConfig, run_input_size_study

    config = InputSizeConfig(
        root=args.data,
        category=args.category,
        backbones=tuple(args.backbones),
        sizes=tuple(args.sizes),
        max_bank=args.max_bank,
        seed=args.seed,
    )
    path = run_input_size_study(config, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _camera_study(args: argparse.Namespace) -> int:
    from lineguard.export.camera import CameraStudyConfig, run_camera_study

    config = CameraStudyConfig(
        root=args.data,
        category=args.category,
        backbones=tuple(args.backbones),
        sizes=tuple(args.sizes),
        max_bank=args.max_bank,
        seed=args.seed,
        scales=tuple(args.scales),
        live_parts=args.live_parts,
    )
    path = run_camera_study(config, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _station_report(args: argparse.Namespace) -> int:
    from lineguard.export.station_report import run_station_report

    path = run_station_report(args.bundle, args.data, args.live_parts, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _detector_train(args: argparse.Namespace) -> int:
    from lineguard.detection.train import TrainConfig, train_detector, write_training_report

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("lineguard").setLevel(logging.INFO)
    width, height = args.input
    config = TrainConfig(
        out=args.out,
        width=width,
        height=height,
        seed=args.seed,
        train_scenes=args.scenes,
        epochs=args.epochs,
        device=args.device,
    )
    _, meta = train_detector(config)
    path = write_training_report(config, meta, args.reports)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def _size(text: str) -> tuple[int, int]:
    """Parse ``320x180``."""
    width, height = (int(v) for v in text.split("x"))
    if min(width, height) < 32:
        raise ValueError(text)
    return width, height


def _detector_compare(args: argparse.Namespace) -> int:
    from lineguard.detection.compare import run_comparison

    path = run_comparison(args.model, args.scenes, args.seed, args.out)
    print(path.with_suffix(".md").read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lineguard", description=__doc__)
    parser.add_argument("--version", action="version", version=f"lineguard {__version__}")
    commands = parser.add_subparsers(dest="command")

    gen = commands.add_parser("gen-data", help="write a synthetic dataset in MVTec AD layout")
    gen.add_argument("--out", type=Path, required=True, help="dataset root directory")
    gen.add_argument("--category", default="synthetic_disc")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--n-train", type=int, default=200)
    gen.add_argument("--n-test-good", type=int, default=40)
    gen.add_argument("--n-test-per-defect", type=int, default=25)
    gen.add_argument("--size", type=int, default=288, help="image size in pixels")
    gen.set_defaults(handler=_gen_data)

    sim = commands.add_parser("simulate", help="record a simulated conveyor run")
    sim.add_argument("--config", type=Path, required=True)
    sim.add_argument("--out", type=Path, required=True, help="output directory")
    sim.add_argument("--duration", type=float, help="override duration in seconds")
    sim.add_argument("--seed", type=int, help="override the run seed")
    sim.add_argument("--no-video", action="store_true")
    sim.set_defaults(handler=_simulate)

    track = commands.add_parser("track-eval", help="score tracking against ground truth")
    track.add_argument("--parts", type=int, default=200, help="parts per scenario")
    track.add_argument("--seed", type=int, default=0)
    track.add_argument("--out", type=Path, default=Path("docs/reports"))
    track.set_defaults(handler=_track_eval)

    evaluate = commands.add_parser("evaluate", help="evaluate the anomaly model on a dataset")
    evaluate.add_argument("--data", type=Path, required=True, help="dataset root directory")
    evaluate.add_argument("--category", required=True)
    evaluate.add_argument(
        "--backbones", nargs="+", default=["resnet18", "wide_resnet50_2"], metavar="NAME"
    )
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    evaluate.add_argument("--out", type=Path, default=Path("docs/reports"))
    evaluate.set_defaults(handler=_evaluate)

    build = commands.add_parser("build", help="build the line bundle for the edge runtime")
    build.add_argument("--data", type=Path, required=True, help="dataset root directory")
    build.add_argument("--category", required=True)
    build.add_argument("--out", type=Path, required=True, help="bundle directory")
    build.add_argument("--backbone", default="resnet18")
    build.add_argument("--ratio", type=float, default=0.1, help="coreset ratio")
    build.add_argument("--precision", choices=["fp32", "int8"], default="fp32")
    build.add_argument(
        "--calibration", choices=["recall_target", "normal_quantile"], default="recall_target"
    )
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--input-size", type=int, default=224, help="multiple of 32")
    build.add_argument("--max-bank", type=int, help="upper limit of memory bank entries")
    build.add_argument("--config", type=Path, help="line the bundle is for, default: reference")
    build.add_argument("--random-weights", action="store_true", help="no download; for tests only")
    build.set_defaults(handler=_build)

    run = commands.add_parser("run", help="run the simulated line with a bundle")
    run.add_argument("--config", type=Path, default=Path("configs/line.default.yaml"))
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--duration", type=float, help="override duration in seconds")
    run.add_argument("--seed", type=int, help="override the run seed")
    run.add_argument("--live", action="store_true", help="real time instead of simulated time")
    run.add_argument(
        "--plc",
        default="none",
        help="none, mock (simulated PLC in this process) or the OPC UA URL of a PLC",
    )
    run.add_argument("--api", action="store_true", help="serve the status API during the run")
    run.add_argument("--audit-dir", type=Path, help="override audit.root")
    run.add_argument("--run-id", help="name of the audit folder, default: start time")
    run.set_defaults(handler=_run)

    station = commands.add_parser(
        "station-report", help="live run with the simulated PLC, and drift runs with monitoring"
    )
    station.add_argument("--bundle", type=Path, required=True)
    station.add_argument("--data", type=Path, required=True, help="dataset root of the bundle")
    station.add_argument("--live-parts", type=int, default=120)
    station.add_argument("--out", type=Path, default=Path("docs/reports"))
    station.set_defaults(handler=_station_report)

    train = commands.add_parser("detector-train", help="train the carrier detector")
    train.add_argument("--out", type=Path, default=Path("artifacts/detector"))
    train.add_argument("--scenes", type=int, default=1600)
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--input", type=_size, default=(320, 180), metavar="WxH")
    train.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--reports", type=Path, default=Path("docs/reports"))
    train.set_defaults(handler=_detector_train)

    compare = commands.add_parser("detector-compare", help="classical against trained detector")
    compare.add_argument("--model", type=Path, nargs="+", default=[Path("artifacts/detector")])
    compare.add_argument("--scenes", type=int, default=300, help="scenes per scenario")
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--out", type=Path, default=Path("docs/reports"))
    compare.set_defaults(handler=_detector_compare)

    demo = commands.add_parser("demo", help="write an annotated video of the simulated line")
    demo.add_argument("--bundle", type=Path, required=True)
    demo.add_argument("--out", type=Path, default=Path("artifacts/demo.mp4"))
    demo.add_argument("--duration", type=float, default=14.0)
    demo.add_argument("--seed", type=int, default=1)
    demo.set_defaults(handler=_demo)

    plc = commands.add_parser("plc-mock", help="run the simulated PLC in its own process")
    plc.add_argument("--config", type=Path, default=Path("configs/line.default.yaml"))
    plc.add_argument("--url", help="override plc.url")
    plc.set_defaults(handler=_plc_mock)

    robust = commands.add_parser("robustness", help="sweep lighting and blur against a bundle")
    robust.add_argument("--bundle", type=Path, required=True)
    robust.add_argument("--data", type=Path, required=True, help="dataset root of the bundle")
    robust.add_argument("--out", type=Path, default=Path("docs/reports"))
    robust.set_defaults(handler=_robustness)

    size = commands.add_parser(
        "input-size", help="accuracy and latency by input size; needs an otherwise idle machine"
    )
    size.add_argument("--data", type=Path, required=True, help="dataset root directory")
    size.add_argument("--category", required=True)
    size.add_argument("--backbones", nargs="+", default=["resnet18", "wide_resnet50_2"])
    size.add_argument("--sizes", nargs="+", type=int, default=[224, 320, 384])
    size.add_argument("--max-bank", type=int, default=20_000, help="limit of memory bank entries")
    size.add_argument("--seed", type=int, default=0)
    size.add_argument("--out", type=Path, default=Path("docs/reports"))
    size.set_defaults(handler=_input_size)

    camera = commands.add_parser(
        "camera-study", help="accuracy by pixels per part, live run; needs an idle machine"
    )
    camera.add_argument("--data", type=Path, required=True, help="dataset root directory")
    camera.add_argument("--category", required=True)
    camera.add_argument("--backbones", nargs="+", default=["resnet18", "wide_resnet50_2"])
    camera.add_argument("--sizes", nargs="+", type=int, default=[224, 320, 384])
    camera.add_argument(
        "--scales", nargs="+", type=float, default=[1.0, 1.5, 2.0], help="first is the reference"
    )
    camera.add_argument("--max-bank", type=int, default=20_000)
    camera.add_argument("--live-parts", type=int, default=120)
    camera.add_argument("--seed", type=int, default=0)
    camera.add_argument("--out", type=Path, default=Path("docs/reports"))
    camera.set_defaults(handler=_camera_study)

    bench = commands.add_parser("bench", help="measure latency; needs an otherwise idle machine")
    bench.add_argument("--data", type=Path, required=True, help="dataset root directory")
    bench.add_argument("--category", required=True)
    bench.add_argument("--backbones", nargs="+", default=["resnet18", "wide_resnet50_2"])
    bench.add_argument("--parts", type=int, default=500, help="timed parts per variant")
    bench.add_argument("--live-parts", type=int, default=120, help="parts in the real-time run")
    bench.add_argument("--seed", type=int, default=0)
    bench.add_argument("--out", type=Path, default=Path("docs/reports"))
    bench.set_defaults(handler=_bench)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from lineguard.runtime import BundleError

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage()
        return 2
    try:
        return int(args.handler(args))
    except (FileNotFoundError, FileExistsError, ValidationError, BundleError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
