"""Clocks. Pipeline logic never reads the system time directly."""

import threading
import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float:
        """Seconds on the line clock."""
        ...


class MonotonicClock:
    """Real time, starting at zero.

    With ``system=True`` it is the raw monotonic clock of the machine. Linux and macOS count
    it from boot, so processes on one host can compare their times.
    """

    def __init__(self, system: bool = False) -> None:
        self._start = 0.0 if system else time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self._start


class SimulatedClock:
    """Time that only moves when told to; makes runs reproducible."""

    def __init__(self) -> None:
        self._now = 0.0
        self._lock = threading.Lock()

    def now(self) -> float:
        with self._lock:
            return self._now

    def advance(self, seconds: float) -> None:
        with self._lock:
            self._now += seconds

    def advance_to(self, t_s: float) -> None:
        """Move forward to ``t_s``; time never goes back."""
        with self._lock:
            self._now = max(self._now, t_s)
