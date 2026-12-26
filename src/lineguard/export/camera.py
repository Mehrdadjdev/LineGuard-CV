"""How many pixels per part does the inspection need? (decision D-036)"""

import logging
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.evaluate import RECALL_TARGET, detect_data_source
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import auroc, fpr_at_recall, paired_difference_interval
from lineguard.config import LineConfig, scale_camera
from lineguard.data import scan_category
from lineguard.export.input_size import (
    ACCURACY_HEADER,
    SELECTION_HEADER,
    InputSizeConfig,
    accuracy_cells,
    build_and_score,
    choose_size,
    judge,
    selection_cells,
)
from lineguard.export.station_report import run_live
from lineguard.parallel import worker_pool
from lineguard.reporting import DataSource, markdown_table, write_report
from lineguard.runtime.preprocess import PreprocessSpec

logger = logging.getLogger(__name__)

_COMPARED = {
    "image_auroc": auroc,
    "fpr_at_95_recall": lambda labels, scores: fpr_at_recall(labels, scores, 0.95),
}


@dataclass(frozen=True)
class CameraStudyConfig(InputSizeConfig):
    """The first scale is the reference; the live run uses the last one."""

    scales: tuple[float, ...] = (1.0, 1.5, 2.0)
    live_parts: int = 120

    @property
    def command(self) -> str:
        return (
            f"lineguard camera-study --data {self.root} --category {self.category} "
            f"--backbones {' '.join(self.backbones)} --sizes {' '.join(map(str, self.sizes))} "
            f"--scales {' '.join(f'{s:g}' for s in self.scales)} "
            f"--max-bank {self.max_bank} --live-parts {self.live_parts} --seed {self.seed}"
        )


def _difference(
    config: CameraStudyConfig, labels: Any, row: dict[str, Any], reference: dict[str, Any]
) -> dict[str, Any]:
    result: dict[str, Any] = {k: row[k] for k in ("backbone", "input_size", "scale")}
    for key, metric in _COMPARED.items():
        low, high = paired_difference_interval(
            metric, labels, row["scores"], reference["scores"], config.n_resamples, config.seed
        )
        result[key] = row[key] - reference[key]
        result[f"{key}_ci95"] = (low, high)
        result[f"{key}_clear"] = low > 0 or high < 0
    return result


def _reject_change(
    config: CameraStudyConfig,
    labels: NDArray[np.int64],
    choice: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Change of the false-reject rate of the whole procedure, on the same good parts."""
    pairs = zip(choice["rejected"], reference["rejected"], labels, strict=True)
    change = np.array([a - b for a, b, y in pairs if y == 0 and a is not None and b is not None])
    rng = np.random.default_rng(config.seed)
    means = [
        rng.choice(change, size=len(change), replace=True).mean() for _ in range(config.n_resamples)
    ]
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "backbone": choice["backbone"],
        "scale": choice["scale"],
        "false_reject_rate": float(change.mean()),
        "false_reject_rate_ci95": (float(low), float(high)),
    }


def analyse(
    config: CameraStudyConfig,
    rows: list[dict[str, Any]],
    labels: NDArray[np.int64],
    defect_types: Sequence[str],
) -> dict[str, Any]:
    """Everything that follows from the scores of the test images."""
    first = config.scales[0]
    index = {(r["backbone"], r["scale"], r["input_size"]): r for r in rows}
    differences = [
        _difference(config, labels, r, index[r["backbone"], first, r["input_size"]])
        for r in rows
        if r["scale"] != first
    ]
    selection: list[dict[str, Any]] = []
    for backbone in config.backbones:
        for scale in config.scales:
            own = {
                s: np.array(index[backbone, scale, s]["scores"], np.float32) for s in config.sizes
            }
            choice = choose_size(own, labels, defect_types, config.repeats, config.seed)
            selection.append({"backbone": backbone, "scale": scale} | choice)
    references = {s["backbone"]: s for s in selection if s["scale"] == first}
    changes = [
        _reject_change(config, labels, s, references[s["backbone"]])
        for s in selection
        if s["scale"] != first
    ]
    return {"differences": differences, "selection": selection, "reject_changes": changes}


def run_camera_study(config: CameraStudyConfig, out_dir: Path, url: str | None = None) -> Path:
    """Build and judge every variant, then run the line live with the best camera."""
    source = detect_data_source(config.root, config.category)
    samples = scan_category(config.root, config.category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    labels = np.array([s.label for s in tests], np.int64)
    defect_types = [s.defect_type for s in tests]
    lines = {scale: scale_camera(LineConfig(), scale) for scale in config.scales}
    variants = [(b, c, s) for b in config.backbones for c in config.scales for s in config.sizes]
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for scale, line in lines.items():
            crops = capture_crops(train + tests, line, config.seed)
            np.save(work / f"{scale}.npy", np.stack(crops))
            logger.info("camera scale %g: %d parts captured", scale, len(crops))
        with worker_pool(2) as pool:
            jobs = [
                pool.submit(
                    build_and_score,
                    config,
                    backbone,
                    size,
                    work / f"{scale}.npy",
                    work / f"{backbone}-{scale}-{size}",
                )
                for backbone, scale, size in variants
            ]
            for (backbone, scale, size), job in zip(variants, jobs, strict=True):
                bank_size, scores = job.result()
                logger.info("%s, camera scale %g, input %d done", backbone, scale, size)
                rows.append(
                    {
                        "backbone": backbone,
                        "scale": scale,
                        "part_px": lines[scale].vision.crop.size_px,
                        "input_size": size,
                        "bank_size": bank_size,
                    }
                    | judge(config, labels, defect_types, scores)
                )
        analysis = analyse(config, rows, labels, defect_types)
        # The live run is timed, so it starts after the pool has ended.
        backbone, scale = config.backbones[0], config.scales[-1]
        chosen = next(
            s["chosen"]
            for s in analysis["selection"]
            if (s["backbone"], s["scale"]) == (backbone, scale)
        )
        size = int(max(chosen, key=chosen.__getitem__))
        bundle = work / f"{backbone}-{scale}-{size}"
        live = run_live(bundle, config.root, config.live_parts, url, lines[scale])
    live |= {"backbone": backbone, "scale": scale, "input_size": size}
    return write_study(config, out_dir, source, rows, labels, analysis, live)


def write_study(
    config: CameraStudyConfig,
    out_dir: Path,
    source: DataSource,
    rows: list[dict[str, Any]],
    labels: NDArray[np.int64],
    analysis: dict[str, Any],
    live: dict[str, Any],
) -> Path:
    results = {"rows": rows, **analysis, "labels": labels.tolist()}
    results |= {"max_bank": config.max_bank, "live": live}
    lines = {scale: scale_camera(LineConfig(), scale) for scale in config.scales}
    return write_report(
        out_dir,
        f"camera_{source}_{config.category}",
        title=f"Pixels per part: {source} / {config.category}",
        data_source=source,
        command=config.command,
        seed=config.seed,
        results=results,
        body=_body(config, results, source, lines),
    )


def _camera(line: LineConfig) -> str:
    camera = line.simulator.camera
    return f"{camera.width} x {camera.height}"


def _camera_table(lines: dict[float, LineConfig], sizes: tuple[int, ...]) -> str:
    header = ["camera scale", "frame", "pixels per part", "enlarged for the inputs"]
    body = []
    for scale, line in lines.items():
        part = line.vision.crop.size_px
        enlarged = [str(s) for s in sizes if PreprocessSpec.for_input(s).resize > part]
        body.append([f"{scale:g}", _camera(line), part, ", ".join(enlarged) or "none"])
    return markdown_table(header, body)


def _accuracy_table(rows: list[dict[str, Any]]) -> str:
    return markdown_table(
        ["backbone", "pixels per part", "input", *ACCURACY_HEADER],
        [[r["backbone"], r["part_px"], r["input_size"], *accuracy_cells(r)] for r in rows],
    )


def _difference_table(differences: list[dict[str, Any]], lines: dict[float, LineConfig]) -> str:
    header = ["backbone", "pixels per part", "input", "AUROC change", "95% interval"]
    header += ["FPR at 95% recall, change", "95% interval", "clear"]
    body = []
    for d in differences:
        cells: list[Any] = [d["backbone"], lines[d["scale"]].vision.crop.size_px, d["input_size"]]
        for key in _COMPARED:
            low, high = d[f"{key}_ci95"]
            cells += [f"{d[key]:+.3f}", f"[{low:+.3f}, {high:+.3f}]"]
        clear = [n for k, n in (("image_auroc", "AUROC"), ("fpr_at_95_recall", "FPR"))
                 if d[f"{k}_clear"]]  # fmt: skip
        body.append([*cells, ", ".join(clear) or "no"])
    return markdown_table(header, body)


def _selection_table(results: dict[str, Any], lines: dict[float, LineConfig]) -> str:
    changes = {(c["backbone"], c["scale"]): c for c in results["reject_changes"]}
    body = []
    for s in results["selection"]:
        cells = [s["backbone"], lines[s["scale"]].vision.crop.size_px, *selection_cells(s)]
        change = changes.get((s["backbone"], s["scale"]))
        if change is None:
            cells += ["", ""]
        else:
            low, high = change["false_reject_rate_ci95"]
            cells += [f"{change['false_reject_rate']:+.3f}", f"[{low:+.3f}, {high:+.3f}]"]
        body.append(cells)
    header = ["backbone", "pixels per part", *SELECTION_HEADER, "change", "95% interval"]
    return markdown_table(header, body)


def _live_section(live: dict[str, Any], line: LineConfig) -> str:
    latency = live["latency_ms"]
    rows = [
        [name, *(values[p] for p in ("p50", "p95", "p99"))]
        for name, values in (
            ("detect (per frame)", latency["detect"]),
            ("frame loop (per frame)", latency["frame_loop"]),
            ("extract", latency["extract"]),
            ("score", latency["score"]),
            ("trigger to decision", latency["trigger_to_publish"]),
            ("trigger to PLC acknowledgement", live["trigger_to_ack_ms"]),
        )
    ]
    total, loop = live["trigger_to_ack_ms"]["p95"], latency["frame_loop"]["p95"]
    complete = not live["uninspected"] and not live["plc"]["no_result_rejects"]
    return f"""{live["parts"]} parts at 60 parts per minute with the simulated PLC.
Camera {_camera(line)} at {line.simulator.camera.fps:g} frames per second,
{live["backbone"]} at {live["input_size"]} pixels. The simulator renders its frames on the same CPU.

- UNINSPECTED: {live["uninspected"]}. Rejected without a result:
  {live["plc"]["no_result_rejects"]}. Dropped frames: {live["dropped_frames"]}.
- NFR-03, every part gets a result: {"met" if complete else "not met"}.
- Design target NFR-02, trigger to acknowledged result p95 at most 150 ms:
  {"met" if total <= 150 else "not met"} ({total:.1f} ms).
- Design target NFR-10, frame loop p95 at most 20 ms:
  {"met" if loop <= 20 else "not met"} ({loop:.1f} ms).

{markdown_table(["step (ms)", "p50", "p95", "p99"], rows)}"""


def _body(
    config: CameraStudyConfig,
    results: dict[str, Any],
    source: DataSource,
    lines: dict[float, LineConfig],
) -> str:
    rows = results["rows"]
    any_run = rows[0]["deployed"]
    n_good = results["labels"].count(0)
    differences = results["differences"]
    clear = sum(d["image_auroc_clear"] or d["fpr_at_95_recall_clear"] for d in differences)
    caveat = (
        "These are generated parts, drawn with 288 pixels. A better camera only enlarges them, so\n"
        "this report shows that the study works and says nothing about accuracy.\n\n"
        if source == "synthetic"
        else ""
    )
    return f"""
{caveat}The simulated camera gets more pixels for the same field of view, belt speed and part rate.
Everything else is the procedure of the input size study: complete bundles from belt crops
({config.ratio:.0%} coreset, at most {config.max_bank} entries), run with ONNX Runtime, threshold
set for {RECALL_TARGET:.0%} recall on one half of the test set and judged on the other half
({any_run["n_evaluation_good"]} good, {any_run["n_evaluation_defective"]} defective): mean of
{config.repeats} random splits and, in brackets, the range of the middle 80% of them.

{_camera_table(lines, config.sizes)}

"Enlarged" means that the camera shows the part with fewer pixels than the network input needs.

**Not simulated:** a real sensor with more pixels on the same area collects less light per
pixel, and the same motion covers more pixels. Noise per pixel is equal here and there is no
motion blur, so the results are an upper limit for the benefit.

## Accuracy

{_accuracy_table(rows)}

## Change against {lines[config.scales[0]].vision.crop.size_px} pixels per part

Same network input, same parts. The intervals come from resampling the {len(results["labels"])}
test parts ({n_good} good) in pairs. "Clear" names the figures whose interval excludes zero:
{clear} of {len(differences)} rows have one. The intervals are not corrected for the number
of rows.

{_difference_table(differences, lines)}

## Input size chosen without the evaluation parts

In every split, the input size with the highest AUROC on the calibration half is used. All
other figures come from the other half (means of {config.repeats} splits).

The two columns on the right compare the false-reject rate with
{lines[config.scales[0]].vision.crop.size_px} pixels per part on the same good parts. This
comparison was added after the first results were seen; it is not part of the rule in D-036.
Its interval covers the choice of the {n_good} good parts only, not that of the defective parts,
which set the threshold.

{_selection_table(results, lines)}

## Live run with the best camera

{_live_section(results["live"], lines[config.scales[-1]])}
"""
