"""Software test bench: synthetic parts, conveyor scene, disturbances and recording."""

from lineguard.simulator.dataset import write_synthetic_category
from lineguard.simulator.parts import DEFECT_TYPES, PartSample, render_part

__all__ = ["DEFECT_TYPES", "PartSample", "render_part", "write_synthetic_category"]
