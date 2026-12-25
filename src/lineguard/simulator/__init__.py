"""Software test bench: synthetic parts, conveyor scene, disturbances and recording."""

from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.disturbance import apply_disturbance, drift_level
from lineguard.simulator.parts import DEFECT_TYPES, PartSample, render_part
from lineguard.simulator.providers import (
    DatasetPartProvider,
    PartProvider,
    SyntheticPartProvider,
)
from lineguard.simulator.recorder import RunSummary, build_provider, write_run
from lineguard.simulator.scene import ConveyorSimulator, Frame, PartGT

__all__ = [
    "DEFECT_TYPES",
    "ConveyorSimulator",
    "DatasetPartProvider",
    "Frame",
    "PartGT",
    "PartProvider",
    "PartSample",
    "RunSummary",
    "SyntheticPartProvider",
    "apply_disturbance",
    "build_provider",
    "drift_level",
    "render_part",
    "write_run",
    "write_synthetic_category",
]
