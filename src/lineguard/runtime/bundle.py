"""Model bundle: two ONNX graphs and the metadata that makes a decision traceable."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from lineguard.runtime.preprocess import PreprocessSpec

EXTRACTOR_FILE = "extractor.onnx"
SCORER_FILE = "scorer.onnx"
META_FILE = "bundle.json"
_DEFAULT_CROP_PX = 256


class BundleError(RuntimeError):
    """The bundle is incomplete, altered, or does not fit this runtime."""


class BundleMeta(BaseModel):
    """Everything needed to interpret and reproduce a bundle."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: Literal[1] = 1
    backbone: str
    precision: Literal["fp32", "int8"]
    coreset_ratio: float
    bank_size: int
    preprocess: dict[str, Any]
    crop_px: int = Field(
        default=_DEFAULT_CROP_PX, description="side of the part images the bundle was built from"
    )
    threshold: float
    calibration_mode: Literal["recall_target", "normal_quantile"]
    calibration_target: float
    normal_scores: list[float] = Field(description="validation scores, reference for drift")
    normal_quality: dict[str, list[float]] = Field(
        description="brightness and sharpness of the same parts, reference for drift"
    )
    extractor_sha256: str
    scorer_sha256: str
    data_source: Literal["synthetic", "mvtec"]
    category: str
    seed: int
    command: str
    versions: dict[str, str]
    evaluation: dict[str, float] = Field(description="metrics on the evaluation half")


@dataclass(frozen=True)
class Bundle:
    path: Path
    meta: BundleMeta
    bundle_hash: str

    @property
    def spec(self) -> PreprocessSpec:
        """The preprocessing this bundle was built with."""
        return _read_spec(self.meta.preprocess)

    def require_crop(self, size_px: int) -> None:
        """Refuse a line whose camera shows the parts with another number of pixels."""
        expected = self.meta.crop_px
        if size_px != expected:
            raise BundleError(
                f"the bundle was built from {expected} x {expected} pixel part images, but this "
                f"line cuts out {size_px} x {size_px}; build it with: lineguard build --config LINE"
            )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spec_to_dict(spec: PreprocessSpec) -> dict[str, Any]:
    return {
        "resize": spec.resize,
        "crop": spec.crop,
        "mean": list(spec.mean),
        "std": list(spec.std),
        "color": "rgb",
    }


def _read_spec(stored: dict[str, Any]) -> PreprocessSpec:
    """Only the input size may differ between bundles; everything else is fixed in code."""
    try:
        spec = PreprocessSpec.for_input(stored["crop"])
    except (KeyError, TypeError, ValueError) as error:
        raise BundleError(f"bundle has no usable preprocessing: {error}") from error
    if stored != spec_to_dict(spec):
        raise BundleError("bundle was built with a different preprocessing than this runtime")
    return spec


def _meta_to_dict(meta: BundleMeta) -> dict[str, Any]:
    """What is stored and hashed. The default crop size is left out: older bundles, whose
    hashes are in audit records and reports, do not have the field."""
    stored = meta.model_dump(mode="json")
    if meta.crop_px == _DEFAULT_CROP_PX:
        del stored["crop_px"]
    return stored


def write_meta(path: Path, meta: BundleMeta) -> None:
    text = json.dumps(_meta_to_dict(meta), indent=2, sort_keys=True)
    (path / META_FILE).write_text(text + "\n", encoding="utf-8")


def load_bundle(path: Path) -> Bundle:
    """Read and verify a bundle. The memory bank only fits the extractor it was built with."""
    meta_path = path / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"no model bundle at {path}; create one with: lineguard build")
    meta = BundleMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    for name, expected in (
        (EXTRACTOR_FILE, meta.extractor_sha256),
        (SCORER_FILE, meta.scorer_sha256),
    ):
        file = path / name
        if not file.is_file():
            raise BundleError(f"bundle file missing: {file}")
        if file_sha256(file) != expected:
            raise BundleError(f"{file} is not the graph this bundle was built with")
    _read_spec(meta.preprocess)
    canonical = json.dumps(_meta_to_dict(meta), sort_keys=True, separators=(",", ":"))
    return Bundle(path, meta, hashlib.sha256(canonical.encode()).hexdigest()[:12])
