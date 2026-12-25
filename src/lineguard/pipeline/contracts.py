"""Data that crosses the pipeline boundary."""

from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from lineguard.runtime import Inference
from lineguard.tracking import PartCrop


@dataclass(frozen=True)
class CameraFrame:
    """What a camera delivers: pixels and a time stamp, no ground truth."""

    index: int
    t_s: float
    image: NDArray[np.uint8]


class Verdict(Enum):
    OK = "OK"
    NOK = "NOK"
    UNINSPECTED = "UNINSPECTED"


class Reason(Enum):
    """Why a part was not inspected."""

    DEADLINE = "deadline"
    QUEUE_FULL = "queue_full"
    INSPECTION_ERROR = "inspection_error"


@dataclass(frozen=True)
class InspectionResult:
    """The one message about a part that leaves the vision station."""

    part_id: int
    verdict: Verdict
    score: float | None
    threshold: float
    t_trigger_s: float
    t_decision_s: float
    bundle_hash: str
    config_hash: str
    reason: Reason | None = None


@dataclass(frozen=True)
class PartRecord:
    """Everything known about a part once it is closed."""

    result: InspectionResult
    crop: PartCrop
    inference: Inference | None  # present for a late result too
    delivered: bool


class Inspector(Protocol):
    def infer(self, image: NDArray[np.uint8]) -> Inference: ...


class ResultSink(Protocol):
    """Receives results, for example a PLC client."""

    def publish(self, result: InspectionResult) -> "Future[bool]":
        """Send a result. The future tells whether the receiver acknowledged it."""
        ...


class PartObserver(Protocol):
    """Gets every closed part, for example the audit log."""

    def on_part_closed(self, record: PartRecord) -> None: ...


class MemorySink:
    """Keeps results in a list and acknowledges at once."""

    def __init__(self) -> None:
        self.results: list[InspectionResult] = []

    def publish(self, result: InspectionResult) -> "Future[bool]":
        self.results.append(result)
        future: Future[bool] = Future()
        future.set_result(True)
        return future
