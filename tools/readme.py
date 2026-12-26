"""Fill ``tools/readme.template.md`` with numbers from ``docs/reports`` and write README.md.

No number in the README is typed by hand. ``--check`` compares instead of writing.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools" / "readme.template.md"
README = ROOT / "README.md"

R18, WRN = "resnet18", "wide_resnet50_2"


def _results(name: str) -> dict[str, Any]:
    text = (ROOT / "docs" / "reports" / f"{name}.json").read_text(encoding="utf-8")
    results: dict[str, Any] = json.loads(text)["results"]
    return results


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _anomaly(category: str, prefix: str) -> dict[str, str]:
    results = _results(f"anomaly_mvtec_{category}")
    paper = results["published_comparison"]
    values = {}
    for key, short in (("image_auroc", "img"), ("pixel_auroc", "pix")):
        values[f"{prefix}_pub_{short}"] = f"{paper['published'][key]:.3f}"
        values[f"{prefix}_our_{short}"] = f"{paper['measured'][key]:.3f}"
    for backbone, name in ((R18, "r18"), (WRN, "wrn")):
        run = results["backbones"][backbone]
        deployed = run["deployed_threshold"]
        values[f"{prefix}_{name}_auc"] = f"{run['deployment']['image_auroc']:.3f}"
        values[f"{prefix}_{name}_recall"] = _percent(deployed["recall"])
        values[f"{prefix}_{name}_frr"] = _percent(deployed["false_reject_rate"])
        strict = run["good_only_threshold"][0]
        values[f"{prefix}_{name}_free_recall"] = _percent(strict["recall"])
        values[f"{prefix}_{name}_free_frr"] = _percent(strict["false_reject_rate"])
        values[f"{prefix}_n_good"] = str(deployed["n_evaluation_good"])
        values[f"{prefix}_n_bad"] = str(deployed["n_evaluation_defective"])
    return values


def _benchmark() -> dict[str, str]:
    rows = _results("benchmark_mvtec_metal_nut")["variants"]

    def best_extract(backbone: str, precision: str, ratio: float) -> float:
        return min(
            row["latency_ms"]["extract"]["p50"]
            for row in rows
            if (row["backbone"], row["precision"], row["ratio"]) == (backbone, precision, ratio)
        )

    def auroc(backbone: str, precision: str, ratio: float) -> float:
        return next(
            float(row["evaluation"]["image_auroc_full_test"])
            for row in rows
            if (row["backbone"], row["precision"], row["ratio"]) == (backbone, precision, ratio)
        )

    builds = sorted({(row["backbone"], row["ratio"]) for row in rows})
    speed = [best_extract(b, "fp32", r) / best_extract(b, "int8", r) for b, r in builds]
    change = max(abs(auroc(b, "int8", r) - auroc(b, "fp32", r)) for b, r in builds)
    values = {
        "int8_speed": f"{min(speed):.2f} to {max(speed):.2f} times",
        "int8_auc": f"{change:.3f}",
    }
    for backbone, name in ((R18, "r18"), (WRN, "wrn")):
        total = next(
            row["latency_ms"]["total"]["p50"]
            for row in rows
            if (row["backbone"], row["precision"], row["ratio"], row["threads"])
            == (backbone, "fp32", 0.1, 4)
        )
        values[f"{name}_ms"] = f"{total:.0f}"
    return values


def _station() -> dict[str, str]:
    station = _results("station_synthetic_synthetic_disc")
    live = station["live"]
    runs = {run["scenario"]["name"]: run for run in station["drift"]}
    if any(event["level"] != "OK" for event in runs["no drift"]["events"]):
        raise SystemExit("the README says that the run without drift raised no alert; it did")
    focus = runs["lens out of focus"]
    alert = min(e["window"] for e in focus["events"] if e["level"] != "OK")
    reject = min(w["window"] for w in focus["windows"] if w["good_rejected"])
    if reject <= alert:
        raise SystemExit("the README says that the alert comes before the first false reject")
    tracking = _results("tracking")["scenarios"]
    return {
        "lead": str((reject - alert - 1) * focus["scenario"]["window"]),
        "ack_total": f"{live['trigger_to_ack_ms']['p95']:.0f}",
        "loop": f"{live['latency_ms']['frame_loop']['p95']:.1f}",
        "live_parts": str(live["parts"]),
        "live_noresult": str(live["uninspected"] + live["plc"]["no_result_rejects"]),
        "live_dropped": str(live["dropped_frames"]),
        "tracked": str(sum(len(set(s["matched_gt_ids"])) for s in tracking)),
        "track_total": str(sum(s["n_parts"] for s in tracking)),
        "switches": str(sum(s["identity_switches"] for s in tracking)),
    }


def _others() -> dict[str, str]:
    robustness = _results("robustness_mvtec_metal_nut_wide_resnet50_2")
    detectors = _results("detector_comparison")
    trained = next(name for name in detectors["latency_ms"] if "320" in name)
    foreign = detectors["scenarios"]["foreign objects"]
    return {
        "gain_lo": str(robustness["usable_gain"][0]),
        "gain_hi": str(robustness["usable_gain"][1]),
        "blur_hi": str(robustness["usable_blur"][1]),
        "cls_ms": f"{detectors['latency_ms']['classical']['p50']:.0f}",
        "trn_ms": f"{detectors['latency_ms'][trained]['p50']:.0f}",
        "cls_foreign": f"{foreign['classical']['recall']:.2f}",
        "trn_foreign": f"{foreign[trained]['recall']:.2f}",
    }


def _input_size(category: str, prefix: str) -> dict[str, str]:
    values = {}
    names = {R18: "r18", WRN: "wrn"}
    results = _results(f"input_size_mvtec_{category}")
    for choice in results["selection"]:
        key = f"{prefix}_{choice['images']}_{names[choice['backbone']]}_chosen"
        values[f"{key}_recall"] = _percent(choice["recall"])
        values[f"{key}_frr"] = _percent(choice["false_reject_rate"])
    for row in results["rows"]:
        key = f"{prefix}_{row['images']}_{names[row['backbone']]}_{row['input_size']}"
        values[f"{key}_auc"] = f"{row['image_auroc']:.3f}"
        values[f"{key}_fpr"] = _percent(row["fpr_at_95_recall"])
        values[f"{key}_recall"] = _percent(row["deployed"]["recall"])
        values[f"{key}_frr"] = _percent(row["deployed"]["false_reject_rate"])
        if "latency_ms" in row:
            values[f"{key}_ms"] = f"{row['latency_ms']['total']['p50']:.0f}"
    return values


def _camera(category: str, prefix: str) -> dict[str, str]:
    results = _results(f"camera_mvtec_{category}")
    names = {R18: "r18", WRN: "wrn"}
    part_px = {row["scale"]: row["part_px"] for row in results["rows"]}
    values = {}
    for row in results["rows"]:
        key = f"{prefix}_cam{row['part_px']}_{names[row['backbone']]}_{row['input_size']}"
        values[f"{key}_auc"] = f"{row['image_auroc']:.3f}"
        values[f"{key}_fpr"] = _percent(row["fpr_at_95_recall"])
    for choice in results["selection"]:
        key = f"{prefix}_cam{part_px[choice['scale']]}_{names[choice['backbone']]}_chosen"
        values[f"{key}_recall"] = _percent(choice["recall"])
        values[f"{key}_frr"] = _percent(choice["false_reject_rate"])
    for metric in ("image_auroc", "fpr_at_95_recall"):
        clear = [d for d in results["differences"] if d[f"{metric}_clear"]]
        values[f"{prefix}_cam_clear_{metric}"] = str(len(clear))
    values[f"{prefix}_cam_rows"] = str(len(results["differences"]))
    live = results["live"]
    values[f"{prefix}_cam_live_parts"] = str(live["parts"])
    values[f"{prefix}_cam_live_input"] = str(live["input_size"])
    values[f"{prefix}_cam_live_ack"] = f"{live['trigger_to_ack_ms']['p95']:.0f}"
    values[f"{prefix}_cam_live_loop"] = f"{live['latency_ms']['frame_loop']['p95']:.1f}"
    values[f"{prefix}_cam_live_dropped"] = str(live["dropped_frames"])
    return values


def render() -> str:
    values = (
        _anomaly("metal_nut", "nut")
        | _anomaly("screw", "screw")
        | _benchmark()
        | _station()
        | _others()
        | _input_size("metal_nut", "nut")
        | _input_size("screw", "screw")
        | _camera("metal_nut", "nut")
        | _camera("screw", "screw")
    )
    template = TEMPLATE.read_text(encoding="utf-8")
    return re.sub(r"\{\{(\w+)\}\}", lambda match: values[match[1]], template)


def main() -> int:
    text = render()
    if "--check" in sys.argv[1:]:
        current = README.read_text(encoding="utf-8") == text
        print("README.md is up to date" if current else "README.md is stale; run: make readme")
        return 0 if current else 1
    README.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
