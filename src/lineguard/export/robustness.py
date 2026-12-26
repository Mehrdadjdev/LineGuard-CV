"""How far may lighting and focus drift before the shipped threshold stops working?"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from lineguard.anomaly.evaluate import detect_data_source
from lineguard.anomaly.inline import capture_crops
from lineguard.anomaly.metrics import auroc, threshold_metrics
from lineguard.anomaly.splits import bank_validation_split, calibration_evaluation_splits
from lineguard.config import DriftConfig
from lineguard.data import scan_category
from lineguard.reporting import markdown_table, write_report
from lineguard.runtime import BundleInspector, load_bundle
from lineguard.simulator import apply_disturbance
from lineguard.tracking import image_quality

GAINS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5)
BLURS = (0.0, 0.5, 0.75, 1.0, 1.5, 2.0)
MAX_RECALL_LOSS = 0.02
MAX_FALSE_REJECT_RISE = 0.05


@dataclass(frozen=True)
class _Set:
    crops: list[NDArray[np.uint8]]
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
    return _Set(
        capture_crops(chosen, seed=seed),
        np.array([s.label for s in chosen]),
        [s.defect_type for s in chosen],
    )


def _measure(
    inspector: BundleInspector, data: _Set, drift: DriftConfig, threshold: float
) -> dict[str, float]:
    rng = np.random.default_rng(0)
    images = [apply_disturbance(crop, 1.0, drift, rng) for crop in data.crops]
    scores = np.array([inspector.infer(image).score for image in images])
    before = [image_quality(crop) for crop in data.crops]
    after = [image_quality(image) for image in images]
    metrics = threshold_metrics(data.labels, scores, threshold)
    return {
        "image_auroc": auroc(data.labels, scores),
        "recall": metrics["recall"],
        "false_reject_rate": metrics["false_reject_rate"],
        "brightness": float(
            np.mean([a.brightness for a in after]) / np.mean([b.brightness for b in before])
        ),
        "sharpness": float(
            np.mean([a.sharpness for a in after]) / np.mean([b.sharpness for b in before])
        ),
    }


def _by_type(inspector: BundleInspector, data: _Set, threshold: float) -> list[dict[str, Any]]:
    """Scores relative to the threshold, per defect type, without any disturbance."""
    ratios = np.array([inspector.infer(crop).score for crop in data.crops]) / threshold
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
    meta = bundle.meta
    source = detect_data_source(root, meta.category)
    if source != meta.data_source:
        raise ValueError(f"the bundle was built from {meta.data_source} data, not from {source}")
    data = _evaluation_set(root, meta.category, meta.seed)
    inspector = BundleInspector(bundle, threads=3)
    # Crops come from the simulated camera and already contain its noise.
    sweeps = {
        "gain": [
            {"gain": g}
            | _measure(
                inspector, data, DriftConfig(brightness_gain_end=g, noise_std=0), meta.threshold
            )
            for g in GAINS
        ],
        "blur": [
            {"blur": b}
            | _measure(inspector, data, DriftConfig(blur_sigma_end=b, noise_std=0), meta.threshold)
            for b in BLURS
        ],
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
        "by_type": _by_type(inspector, data, meta.threshold),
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
Synthetic lighting gain and Gaussian blur are applied to belt crops; the bundle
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
