"""LineGuard-CV command line: simulate the line and work with its data."""

import argparse
import sys
from collections.abc import Sequence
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
        )
    )
    metrics = ", ".join(f"{k} {v:.3f}" for k, v in bundle.meta.evaluation.items())
    print(f"wrote bundle {bundle.bundle_hash} to {bundle.path}, {metrics}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from lineguard.pipeline import run_line

    config = load_config(args.config)
    config = config.model_copy(update={"simulator": _simulator_config(args)})
    report = run_line(config, args.bundle, live=args.live)
    print(f"counters: {report.counters}")
    print(f"against ground truth: {report.confusion}, dropped frames: {report.dropped_frames}")
    for stage, values in report.latency_ms.items():
        print(f"{stage:>20}: p50 {values['p50']:8.2f} ms   p95 {values['p95']:8.2f} ms")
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
    build.add_argument("--random-weights", action="store_true", help="no download; for tests only")
    build.set_defaults(handler=_build)

    run = commands.add_parser("run", help="run the simulated line with a bundle")
    run.add_argument("--config", type=Path, default=Path("configs/line.default.yaml"))
    run.add_argument("--bundle", type=Path, required=True)
    run.add_argument("--duration", type=float, help="override duration in seconds")
    run.add_argument("--seed", type=int, help="override the run seed")
    run.add_argument("--live", action="store_true", help="real time instead of simulated time")
    run.set_defaults(handler=_run)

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
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage()
        return 2
    try:
        return int(args.handler(args))
    except (FileNotFoundError, FileExistsError, ValidationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
