"""PLC program of the simulated line: shift register, reject gate, heartbeat alarm.

Free of OPC UA and of any clock, so that every rule can be tested with plain numbers. The
gate rule is the safety rule of the whole system: a part passes only when an OK result
for it was latched in time.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum

from lineguard.config import PlcConfig
from lineguard.plc.types import PlcResult, ResultCode


class LatchOutcome(Enum):
    LATCHED = "latched"
    TOO_LATE = "too_late"
    UNMATCHED = "unmatched"


@dataclass
class _Slot:
    index: int
    t_present_s: float
    result: PlcResult | None = None


@dataclass(frozen=True)
class GateDecision:
    """What happened to one part at the reject gate."""

    index: int  # position in the order in which the photo-eye saw the parts
    t_present_s: float
    passed: bool
    result: PlcResult | None


class LineLogic:
    def __init__(self, config: PlcConfig, deadline_s: float) -> None:
        self._config = config
        self._latest_ok_s = deadline_s + config.late_tolerance_s
        self._slots: deque[_Slot] = deque()
        self._count = 0
        self.no_result_rejects = 0
        self.unmatched_results = 0
        self.late_results = 0

    def part_present(self, t_s: float) -> None:
        """Photo-eye signal: a part is at the trigger line."""
        self._slots.append(_Slot(self._count, t_s))
        self._count += 1

    def latch(self, result: PlcResult, now_s: float) -> LatchOutcome:
        """Store a result in the slot of its part, once, and never a late OK."""
        t_trigger = result.trigger_time_ms / 1e3
        near = [
            s
            for s in self._slots
            if s.result is None and abs(s.t_present_s - t_trigger) <= self._config.match_window_s
        ]
        if not near or result.code is ResultCode.NONE:
            self.unmatched_results += 1
            return LatchOutcome.UNMATCHED
        slot = min(near, key=lambda s: abs(s.t_present_s - t_trigger))
        if result.code is ResultCode.OK and now_s > slot.t_present_s + self._latest_ok_s:
            self.late_results += 1
            return LatchOutcome.TOO_LATE
        slot.result = result
        return LatchOutcome.LATCHED

    def gate(self, now_s: float) -> list[GateDecision]:
        """Decide every part that has reached the reject gate."""
        decisions = []
        while self._slots and now_s >= self._slots[0].t_present_s + self._config.gate_delay_s:
            slot = self._slots.popleft()
            if slot.result is None:
                self.no_result_rejects += 1
            passed = slot.result is not None and slot.result.code is ResultCode.OK
            decisions.append(GateDecision(slot.index, slot.t_present_s, passed, slot.result))
        return decisions


class HeartbeatWatch:
    """Tells whether a counter written by the other side still changes."""

    def __init__(self, timeout_s: float, now_s: float) -> None:
        self._timeout_s = timeout_s
        self._last_change_s = now_s
        self._value: int | None = None
        self.seen = False

    def update(self, value: int, now_s: float) -> bool:
        """Feed the current counter. Returns True while the other side is alive."""
        if self._value is None:
            self._value = value  # the first reading is a level, not yet a change
        elif value != self._value:
            self._value = value
            self._last_change_s = now_s
            self.seen = True
        return now_s - self._last_change_s <= self._timeout_s
