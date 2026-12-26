"""PLC integration.

``client`` (vision side) and ``mock_server`` (simulated PLC) need asyncua and are imported
from their modules. What is exported here works with the core dependencies.
"""

from lineguard.plc.logic import GateDecision, HeartbeatWatch, LatchOutcome, LineLogic
from lineguard.plc.types import PlcResult, ResultCode, StationState

__all__ = [
    "GateDecision",
    "HeartbeatWatch",
    "LatchOutcome",
    "LineLogic",
    "PlcResult",
    "ResultCode",
    "StationState",
]
