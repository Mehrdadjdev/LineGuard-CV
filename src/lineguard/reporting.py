"""Reports with provenance: every number says where it came from and how to get it again."""

import json
import platform
import subprocess
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

DataSource = Literal["synthetic", "mvtec"]

_PACKAGES = (
    "numpy",
    "opencv-python-headless",
    "scipy",
    "torch",
    "timm",
    "onnx",
    "onnxruntime",
    "scikit-learn",
    "asyncua",
)


def library_versions() -> dict[str, str]:
    """Versions of the libraries that influence results; missing ones are left out."""
    versions = {"python": platform.python_version()}
    for name in _PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _cpu_name() -> str:
    try:
        if platform.system() == "Darwin":
            command = ["sysctl", "-n", "machdep.cpu.brand_string"]
            return subprocess.run(
                command, capture_output=True, text=True, check=True
            ).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or "unknown"


def hardware() -> dict[str, str]:
    return {"cpu": _cpu_name(), "machine": platform.machine(), "system": platform.system()}


def percentiles(values: Sequence[float]) -> dict[str, float]:
    p50, p95, p99 = np.percentile(np.asarray(values, dtype=np.float64), [50, 95, 99])
    return {"p50": round(float(p50), 4), "p95": round(float(p95), 4), "p99": round(float(p99), 4)}


def _cell(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = [f"| {' | '.join(header)} |", "|" + "---|" * len(header)]
    lines += [f"| {' | '.join(_cell(v) for v in row)} |" for row in rows]
    return "\n".join(lines)


def write_report(
    out_dir: Path,
    name: str,
    *,
    title: str,
    data_source: DataSource,
    command: str,
    seed: int,
    results: dict[str, Any],
    body: str,
) -> Path:
    """Write ``<name>.json`` (complete) and ``<name>.md`` (readable). Returns the JSON path."""
    if data_source not in get_args(DataSource):
        raise ValueError(f"data_source must be one of {get_args(DataSource)}, got {data_source!r}")
    record = {
        "title": title,
        "data_source": data_source,
        "command": command,
        "seed": seed,
        "versions": library_versions(),
        "hardware": hardware(),
        "results": results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{name}.json"
    json_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    versions = ", ".join(f"{k} {v}" for k, v in record["versions"].items())  # type: ignore[attr-defined]
    text = f"""# {title}

> Generated file, do not edit. Data source: **{data_source}**.
> Command: `{command}` · seed {seed}
> Hardware: {hardware()["cpu"]}, {hardware()["system"]} {hardware()["machine"]}
> Versions: {versions}

{body.strip()}
"""
    (out_dir / f"{name}.md").write_text(text, encoding="utf-8")
    return json_path
