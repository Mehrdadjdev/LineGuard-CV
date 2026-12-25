"""Validated, immutable configuration models. Unknown keys are errors."""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CameraConfig(_Model):
    width: int = Field(default=1280, gt=0)
    height: int = Field(default=720, gt=0)
    fps: float = Field(default=30.0, gt=0)
    jitter_px: float = Field(default=0.0, ge=0, description="std of per-frame camera shake")


class BeltConfig(_Model):
    speed_px_s: float = Field(default=480.0, gt=0)
    pitch_px: float = Field(default=480.0, gt=0, description="distance between carrier centres")
    carrier_size_px: int = Field(default=288, gt=0, description="outer size, frame included")
    carrier_frame_px: int = Field(default=8, ge=0, description="light frame around the part image")
    lane_y_px: float = 360.0
    pos_jitter_px: float = Field(default=4.0, ge=0, description="lateral offset, uniform +/-")
    rot_jitter_deg: float = Field(default=3.0, ge=0, description="part rotation, uniform +/-")


class DefectConfig(_Model):
    rate: float = Field(default=0.1, ge=0.0, le=1.0)


class DriftConfig(_Model):
    start_s: float = Field(default=0.0, ge=0)
    ramp_s: float = Field(default=60.0, gt=0)
    brightness_gain_end: float = Field(default=1.0, gt=0)
    blur_sigma_end: float = Field(default=0.0, ge=0)
    noise_std: float = Field(default=2.0, ge=0)


class PartSourceConfig(_Model):
    kind: Literal["synthetic", "dataset"] = "synthetic"
    root: Path = Path("data/synthetic")
    category: str = "synthetic_disc"


class SimulatorConfig(_Model):
    seed: int = 0
    duration_s: float = Field(default=20.0, gt=0)
    camera: CameraConfig = CameraConfig()
    belt: BeltConfig = BeltConfig()
    defects: DefectConfig = DefectConfig()
    drift: DriftConfig = DriftConfig()
    parts: PartSourceConfig = PartSourceConfig()

    @property
    def n_frames(self) -> int:
        return round(self.duration_s * self.camera.fps)

    @model_validator(mode="after")
    def _check_geometry(self) -> Self:
        belt = self.belt
        if belt.carrier_size_px >= self.camera.height:
            raise ValueError("belt.carrier_size_px must be smaller than camera.height")
        if belt.pitch_px < belt.carrier_size_px:
            raise ValueError("belt.pitch_px must be at least belt.carrier_size_px")
        if 2 * belt.carrier_frame_px >= belt.carrier_size_px:
            raise ValueError("belt.carrier_frame_px leaves no room for the part image")
        return self


class DetectorConfig(_Model):
    kind: Literal["classical"] = "classical"
    carrier_size_px: float = Field(default=288.0, gt=0, description="expected outer side length")
    size_tolerance: float = Field(default=0.1, gt=0, lt=1, description="relative, per side")


class TrackerConfig(_Model):
    min_hits: int = Field(default=3, ge=1)
    max_age: int = Field(default=5, ge=0, description="missed frames before a track is dropped")
    iou_gate: float = Field(default=0.3, ge=0, le=1)


class CropConfig(_Model):
    size_px: int = Field(default=256, gt=0)
    frame_ratio: float = Field(
        default=8 / 288, ge=0, lt=0.5, description="carrier frame width / carrier size"
    )


class VisionConfig(_Model):
    """Commissioning parameters of the vision station, independent of the simulator."""

    detector: DetectorConfig = DetectorConfig()
    tracker: TrackerConfig = TrackerConfig()
    trigger_x_px: float = 640.0
    crop: CropConfig = CropConfig()


class PipelineConfig(_Model):
    deadline_ms: float = Field(default=500.0, gt=0, description="trigger to published result")
    queue_size: int = Field(default=2, ge=1, description="crops waiting for inspection")
    close_timeout_s: float = Field(default=2.0, gt=0, description="wait for a late result")
    threads: int = Field(default=0, ge=0, description="ONNX Runtime threads, 0 for automatic")


class LineConfig(_Model):
    simulator: SimulatorConfig = SimulatorConfig()
    vision: VisionConfig = VisionConfig()
    pipeline: PipelineConfig = PipelineConfig()
