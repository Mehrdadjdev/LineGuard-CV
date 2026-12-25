"""Shared set-up for tests that run the simulated PLC in this process."""

import socket
import time
from collections.abc import Callable

from lineguard.config import PlcConfig
from lineguard.pipeline import InspectionResult, Verdict

DEADLINE_S = 0.5


def free_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"opc.tcp://127.0.0.1:{s.getsockname()[1]}/lineguard"


def fast_config(**changes: object) -> PlcConfig:
    """Production timing with a shorter heartbeat, to keep the tests short."""
    values = {"url": free_url(), "heartbeat_period_s": 0.05, "heartbeat_timeout_s": 0.3}
    return PlcConfig.model_validate(values | changes)


def result(part_id: int, t_s: float, verdict: Verdict = Verdict.OK) -> InspectionResult:
    score = None if verdict is Verdict.UNINSPECTED else 1.0
    return InspectionResult(part_id, verdict, score, 2.0, t_s, t_s + 0.05, "b", "c")


def eventually(condition: Callable[[], bool], timeout_s: float = 5.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return condition()
