"""Real-time inspection pipeline. Nothing in this package may import torch."""

from lineguard.pipeline.clock import Clock, MonotonicClock, SimulatedClock
from lineguard.pipeline.contracts import (
    CameraFrame,
    InspectionResult,
    Inspector,
    MemorySink,
    PartObserver,
    PartRecord,
    Reason,
    ResultSink,
    Verdict,
)
from lineguard.pipeline.orchestrator import InspectionPipeline
from lineguard.pipeline.profiler import StageProfiler
from lineguard.pipeline.run import RunReport, build_pipeline, drive, line_hash, run_line
from lineguard.pipeline.source import LiveFrameSource

__all__ = [
    "CameraFrame",
    "Clock",
    "InspectionPipeline",
    "InspectionResult",
    "Inspector",
    "LiveFrameSource",
    "MemorySink",
    "MonotonicClock",
    "PartObserver",
    "PartRecord",
    "Reason",
    "ResultSink",
    "RunReport",
    "SimulatedClock",
    "StageProfiler",
    "Verdict",
    "build_pipeline",
    "drive",
    "line_hash",
    "run_line",
]
