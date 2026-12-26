"""Values exchanged with the PLC, independent of OPC UA."""

from dataclasses import dataclass
from enum import IntEnum


class ResultCode(IntEnum):
    NONE = 0
    OK = 1
    NOK = 2
    UNINSPECTED = 3


class StationState(IntEnum):
    INIT = 0
    READY = 1
    FAULT = 2


@dataclass(frozen=True)
class PlcResult:
    """The four result fields as they travel over OPC UA."""

    part_id: int
    code: ResultCode
    score: float
    trigger_time_ms: int
