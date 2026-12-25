"""PLC integration over OPC UA: vision-side client and simulated PLC."""

from lineguard.plc.client import PlcClient
from lineguard.plc.logic import GateDecision, HeartbeatWatch, LatchOutcome, LineLogic
from lineguard.plc.mock_server import MockPlc
from lineguard.plc.nodes import PlcResult, ResultCode, StationState

__all__ = [
    "GateDecision",
    "HeartbeatWatch",
    "LatchOutcome",
    "LineLogic",
    "MockPlc",
    "PlcClient",
    "PlcResult",
    "ResultCode",
    "StationState",
]
