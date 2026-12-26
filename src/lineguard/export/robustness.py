"""How far may lighting and focus drift before the shipped threshold stops working?"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.evaluate import detect_data_source
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import auroc, threshold_metrics
from lineguard.config import DriftConfig, LineConfig, SimulatorConfig
from lineguard.data import Sample, scan_category
from lineguard.data.splits import bank_validation_split, calibration_evaluation_splits
from lineguard.reporting import markdown_table, write_report
from lineguard.runtime import BundleInspector, load_bundle
from lineguard.tracking import image_quality

GAINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
BLURS = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
MAX_RECALL_LOSS = 0.02
MAX_FALSE_REJECT_RISE = 0.05


@dataclass(frozen=True)
class _Set:
    samples: list[Sample]
    labels: NDArray[np.int64]
    types: list[str]


def _evaluation_set(root: Path, category: str, seed: int) -> _Set:
    """Images that influenced neither the bank nor the threshold of the bundle."""
    samples = scan_category(root, category)
    train = [s for s in samples if s.split == "train"]
    tests = [s for s in samples if s.split == "test"]
    _, validation = bank_validation_split(len(train), seed)
    _, evaluation = calibration_evaluation_splits(
        [s.defect_type for s in tests], repeats=1, seed=seed
    )[0]
    chosen = [train[i] for i in validation] + [tests[i] for i in evaluation]
    return _Set(chosen, np.array([s.label for s in chosen]), [s.defect_type for s in chosen])


@dataclass(frozen=True)
class _Level:
    """What the station sees and decides with one constant amount of drift."""

    scores: NDArray[np.float64]
    brightness: float
    sharpness: float


def _observe(
    inspector: BundleInspector, data: _Set, seed: int, gain: float = 1.0, blur: float = 0.0
) -> _Level:
    """Send the parts down the belt. The drift acts before the sensor noise, as in a camera."""
    drift = DriftConfig(ramp_s=1e-6, brightness_gain_end=gain, blur_sigma_end=blur)
    line = LineConfig(simulator=SimulatorConfig(drift=drift))
    crops = capture_crops(data.samples, line, seed)
    quality = [image_quality(crop) for crop in crops]
    return _Level(
        scores=np.array([inspector.infer(crop).score for crop in crops]),
        brightness=float(np.mean([q.brightness for q in quality])),
        sharpness=float(np.mean([q.sharpness for q in quality])),
    )


def _measure(level: _Level, nominal: _Level, data: _Set, threshold: float) -> dict[str, float]:
    metrics = threshold_metrics(data.labels, level.scores, threshold)
    return {
        "image_auroc": auroc(data.labels, level.scores),
        "recall": metrics["recall"],
        "false_reject_rate": metrics["false_reject_rate"],
        "brightness": level.brightness / nominal.brightness,
        "sharpness": level.sharpness / nominal.sharpness,
    }


def _by_type(level: _Level, data: _Set, threshold: float) -> list[dict[str, Any]]:
    """Scores relative to the threshold, per defect type."""
    ratios = level.scores / threshold
    rows = []
    for name in sorted(set(data.types), key=lambda t: (t != "good", t)):
        own = ratios[[t == name for t in data.types]]
        rows.append(
            {
                "type": name,
                "parts": len(own),
                "rejected": int((own >= 1).sum()),
                "lowest": float(own.min()),
                "median": float(np.median(own)),
                "highest": float(own.max()),
            }
        )
    return rows


def acceptable(row: dict[str, float], nominal: dict[str, float]) -> bool:
    return (
        row["recall"] >= nominal["recall"] - MAX_RECALL_LOSS
        and row["false_reject_rate"] <= nominal["false_reject_rate"] + MAX_FALSE_REJECT_RISE
    )


def usable_range(rows: list[dict[str, float]], key: str, nominal: float) -> tuple[float, float]:
    """Widest run of acceptable levels around the nominal one."""
    levels = [r[key] for r in rows]
    start = levels.index(nominal)
    low = high = start
    while low > 0 and rows[low - 1]["acceptable"]:
        low -= 1
    while high < len(rows) - 1 and rows[high + 1]["acceptable"]:
        high += 1
    return levels[low], levels[high]


def run_robustness(bundle_path: Path, root: Path, out_dir: Path) -> Path:
    bundle = load_bundle(bundle_path)
    bundle.require_crop(LineConfig().vision.crop.size_px)  # the sweep uses the reference line
    meta = bundle.meta
    source = detect_data_source(root, meta.category)
    if source != meta.data_source:
        raise ValueError(f"the bundle was built from {meta.data_source} data, not from {source}")
    data = _evaluation_set(root, meta.category, meta.seed)
    inspector = BundleInspector(bundle, threads=3)
    base = _observe(inspector, data, meta.seed)

    def measure(gain: float = 1.0, blur: float = 0.0) -> dict[str, float]:
        same = gain == 1.0 and blur == 0.0
        level = base if same else _observe(inspector, data, meta.seed, gain, blur)
        return _measure(level, base, data, meta.threshold)

    sweeps = {
        "gain": [{"gain": g} | measure(gain=g) for g in GAINS],
        "blur": [{"blur": b} | measure(blur=b) for b in BLURS],
    }
    nominal = next(r for r in sweeps["gain"] if r["gain"] == 1.0)
    for rows in sweeps.values():
        for row in rows:
            row["acceptable"] = acceptable(row, nominal)
    results: dict[str, Any] = {
        "bundle_hash": bundle.bundle_hash,
        "backbone": meta.backbone,
        "threshold": meta.threshold,
        "good": int((data.labels == 0).sum()),
        "defective": int((data.labels == 1).sum()),
        "sweeps": sweeps,
        "by_type": _by_type(base, data, meta.threshold),
        "usable_gain": usable_range(sweeps["gain"], "gain", 1.0),
        "usable_blur": usable_range(sweeps["blur"], "blur", 0.0),
    }
    return write_report(
        out_dir,
        f"robustness_{source}_{meta.category}_{meta.backbone}",
        title=f"Robustness to drift: {source} / {meta.category}, {meta.backbone}",
        data_source=source,
        command=f"{meta.command} && lineguard robustness --bundle {bundle_path} --data {root}",
        seed=meta.seed,
        results=results,
        body=_body(results),
    )


def _table(rows: list[dict[str, Any]], key: str, label: str) -> str:
    columns = ("image_auroc", "recall", "false_reject_rate", "brightness", "sharpness")
    header = [label, "image AUROC", "recall", "false-reject rate"]
    header += ["brightness ratio", "sharpness ratio", "acceptable"]
    body = [[r[key], *(r[c] for c in columns), "yes" if r["acceptable"] else "no"] for r in rows]
    return markdown_table(header, body)


def _body(results: dict[str, Any]) -> str:
    gain, blur = results["usable_gain"], results["usable_blur"]
    types = [list(row.values()) for row in results["by_type"]]
    return f"""
The simulated camera adds a constant lighting gain or Gaussian blur before its noise; the bundle
({results["backbone"]}, threshold {results["threshold"]:.3f}) stays as shipped. The
{results["good"]} good and {results["defective"]} defective parts were used neither for the
memory bank nor for the threshold.

A level is acceptable when recall falls by at most {MAX_RECALL_LOSS:.0%} and the false-reject
rate rises by at most {MAX_FALSE_REJECT_RISE:.0%} (absolute) against gain 1.0.

- Usable gain, among the tested levels: **{gain[0]:g} to {gain[1]:g}**.
- Usable blur, among the tested levels: **sigma {blur[0]:g} to {blur[1]:g} px**.

Brightness and sharpness ratios are what the health monitoring measures on the same crops,
relative to the undisturbed ones. They translate the usable levels into alarm limits.

## Scores by defect type, undisturbed

Score divided by the threshold; 1.0 and above is rejected.

{markdown_table(["type", "parts", "rejected", "lowest", "median", "highest"], types)}

## Brightness

{_table(results["sweeps"]["gain"], "gain", "gain")}

## Focus

{_table(results["sweeps"]["blur"], "blur", "blur sigma (px)")}
"""
