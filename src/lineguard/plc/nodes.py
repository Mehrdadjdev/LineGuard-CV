"""OPC UA interface between the vision station and the PLC (design doc, section 4.7)."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Any

from asyncua import ua
from asyncua.client.client import Client
from asyncua.common.node import Node

NAMESPACE = "urn:lineguard-cv"
STATION = "LineGuard.Station1"
TEST_BENCH = "LineGuard.TestBench"
UINT32 = 2**32

_T = ua.VariantType
STATION_NODES: dict[str, ua.VariantType] = {
    # written by the vision station
    "VisionHeartbeat": _T.UInt32,
    "PartId": _T.UInt32,
    "Result": _T.Byte,
    "Score": _T.Float,
    "TriggerTimeMs": _T.UInt64,
    "ResultSeq": _T.UInt32,
    "StationState": _T.Byte,
    # written by the PLC
    "PlcHeartbeat": _T.UInt32,
    "AckSeq": _T.UInt32,
    "PlcAlarm": _T.Byte,
    "NoResultRejects": _T.UInt32,
    "UnmatchedResults": _T.UInt32,
}
VISION_WRITES = frozenset(list(STATION_NODES)[:7])
RESULT_FIELDS = ("PartId", "Result", "Score", "TriggerTimeMs")
# Stands in for the photo-eye wiring when the PLC runs in another process.
TEST_BENCH_NODES: dict[str, ua.VariantType] = {"PhotoEyeTimeMs": _T.UInt64}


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


def node_id(name: str, namespace: int, parent: str = STATION) -> ua.NodeId:
    return ua.NodeId(f"{parent}.{name}", namespace)


def data_value(name: str, value: Any) -> ua.DataValue:
    """Typed value for a node. A wrong OPC UA type would be refused by the server."""
    kind = STATION_NODES.get(name) or TEST_BENCH_NODES[name]
    return ua.DataValue(ua.Variant(value, kind))


async def client_nodes(client: Client) -> dict[str, Node]:
    namespace = await client.get_namespace_index(NAMESPACE)
    return {name: client.get_node(node_id(name, namespace)) for name in STATION_NODES}
