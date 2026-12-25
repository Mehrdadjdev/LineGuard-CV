"""Alert states with hysteresis."""

from dataclasses import dataclass
from enum import IntEnum


class Level(IntEnum):
    OK = 0
    WARNING = 1
    CRITICAL = 2


@dataclass(frozen=True)
class AlertEvent:
    """A change of one signal's alert level."""

    signal: str
    level: Level
    window: int
    message: str


class AlertManager:
    """A level is taken over only when two consecutive windows support it."""

    def __init__(self) -> None:
        self._previous: dict[str, Level] = {}
        self._active: dict[str, Level] = {}
        self.events: list[AlertEvent] = []

    def update(self, signal: str, level: Level, window: int, message: str) -> None:
        previous = self._previous.get(signal, Level.OK)
        active = self._active.get(signal, Level.OK)
        self._previous[signal] = level
        low, high = min(previous, level), max(previous, level)
        # Rise to what both windows reach; fall to what neither window exceeds.
        new = low if low > active else high if high < active else active
        if new != active:
            self._active[signal] = new
            self.events.append(AlertEvent(signal, new, window, message))

    @property
    def active(self) -> dict[str, Level]:
        return {signal: level for signal, level in self._active.items() if level > Level.OK}
