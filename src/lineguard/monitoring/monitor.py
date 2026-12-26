"""Health monitoring of the station, evaluated on windows of parts."""

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from lineguard.config import MonitoringConfig
from lineguard.monitoring.alerts import AlertEvent, AlertManager, Level
from lineguard.monitoring.charts import (
    EwmaChart,
    p_chart_upper_limit,
    parts_to_limit,
    smoothed_rate,
)
from lineguard.monitoring.drift import ks_p_value, psi
from lineguard.pipeline.contracts import PartRecord, Verdict

_KS_WARNING = 0.01
_PSI_CRITICAL = 0.25
_HISTORY = 1000
_MIN_SCORES = 20  # fewer scores than this say nothing about a distribution


@dataclass
class _Window:
    brightness: list[float] = field(default_factory=list)
    sharpness: list[float] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    inspected: int = 0
    nok: int = 0

    def __len__(self) -> int:
        return len(self.brightness)


class _QualitySignal:
    """Brightness or sharpness, relative to its value at commissioning."""

    def __init__(self, first: list[float], limits: tuple[float, float], weight: float) -> None:
        self._scale = max(float(np.mean(first)), 1e-9)
        self._limits = limits
        sigma = float(np.std(first, ddof=1)) / self._scale if len(first) > 1 else 0.0
        self._chart = EwmaChart(1.0, sigma, weight)
        self._state = 1.0
        self.means = [1.0]

    def update(self, values: list[float]) -> tuple[Level, float]:
        relative = [v / self._scale for v in values]
        self._state = self._chart.advance(self._state, relative)
        self.means.append(float(np.mean(relative)))
        deviation = self._chart.deviation(self._state)
        outside = not self._limits[0] <= self.means[-1] <= self._limits[1]
        if outside or deviation > 5:
            return Level.CRITICAL, deviation
        return (Level.WARNING if deviation > 3 else Level.OK), deviation


class HealthMonitor:
    """Pipeline observer. The first window after the start is the commissioning reference."""

    def __init__(
        self, config: MonitoringConfig, reference_scores: list[float], threshold: float
    ) -> None:
        self._config = config
        self._threshold = threshold
        self._reference = [s for s in reference_scores if s < threshold]
        self._lock = threading.Lock()
        self._window = _Window()
        self._windows = 0
        self._quality: dict[str, _QualitySignal] = {}
        self._nok_rate: float | None = config.expected_nok_rate
        self._alerts = AlertManager()
        self._values: dict[str, float] = {}
        self._history: deque[dict[str, float]] = deque(maxlen=_HISTORY)

    def on_part_closed(self, record: PartRecord) -> None:
        with self._lock:
            window, result = self._window, record.result
            window.brightness.append(record.crop.quality.brightness)
            window.sharpness.append(record.crop.quality.sharpness)
            if result.verdict is not Verdict.UNINSPECTED and result.score is not None:
                window.inspected += 1
                window.nok += result.verdict is Verdict.NOK
                if result.score < self._threshold:
                    window.scores.append(result.score)
            if len(window) == self._config.window_parts:
                self._evaluate(window)
                self._history.append(dict(self._values))
                self._windows += 1
                self._window = _Window()

    @property
    def events(self) -> list[AlertEvent]:
        with self._lock:
            return list(self._alerts.events)

    @property
    def history(self) -> list[dict[str, float]]:
        """Measured values of the latest windows."""
        with self._lock:
            return list(self._history)

    @property
    def active_alerts(self) -> dict[str, Level]:
        with self._lock:
            return self._alerts.active

    def snapshot(self) -> dict[str, object]:
        """Current values and active alerts, ready for JSON."""
        with self._lock:
            return {
                "windows": self._windows,
                "parts_in_window": len(self._window),
                "values": dict(self._values),
                "alerts": {s: level.name.lower() for s, level in self._alerts.active.items()},
            }

    # -- evaluation, called with the lock held ---------------------------------------

    def _evaluate(self, window: _Window) -> None:
        self._score_shift(window)
        if self._windows == 0:
            self._commission(window)
            return
        self._nok(window)
        config = self._config
        for name, values, limits in (
            ("brightness", window.brightness, config.brightness_range),
            ("sharpness", window.sharpness, config.sharpness_range),
        ):
            signal = self._quality[name]
            level, deviation = signal.update(values)
            mean = signal.means[-1]
            self._values[name] = mean
            self._raise(name, level, f"{name} at {mean:.2f} of commissioning ({deviation:.1f} s)")
            left = parts_to_limit(signal.means, config.window_parts, *limits)
            key = f"{name}_parts_to_limit"
            self._values.pop(key, None)
            if left is not None:
                self._values[key] = left
            soon = left is not None and left < config.horizon_parts
            message = f"{name} leaves its validated range in about {left or 0:.0f} parts"
            self._raise(key, Level.WARNING if soon else Level.OK, message)

    def _commission(self, window: _Window) -> None:
        config = self._config
        for name, values, limits in (
            ("brightness", window.brightness, config.brightness_range),
            ("sharpness", window.sharpness, config.sharpness_range),
        ):
            self._quality[name] = _QualitySignal(values, limits, config.ewma_weight)
            self._values[name] = 1.0
        if self._nok_rate is None and window.inspected:
            self._nok_rate = smoothed_rate(window.nok, window.inspected)

    def _score_shift(self, window: _Window) -> None:
        if min(len(window.scores), len(self._reference)) < _MIN_SCORES:
            return
        p_value = ks_p_value(self._reference, window.scores)
        index = psi(self._reference, window.scores)
        self._values |= {"score_ks_p_value": p_value, "score_psi": index}
        level = Level.OK
        if p_value < _KS_WARNING:
            level = Level.CRITICAL if index > _PSI_CRITICAL else Level.WARNING
        self._raise("score", level, f"scores of good parts moved: p {p_value:.1e}, PSI {index:.2f}")

    def _nok(self, window: _Window) -> None:
        if not window.inspected or self._nok_rate is None:
            return
        rate = window.nok / window.inspected
        limit = p_chart_upper_limit(self._nok_rate, window.inspected)
        self._values |= {"nok_rate": rate, "nok_rate_limit": limit}
        level = Level.OK
        if rate > limit:
            level = Level.CRITICAL if rate > 2 * limit else Level.WARNING
        self._raise("nok_rate", level, f"NOK rate {rate:.1%}, limit {limit:.1%}")

    def _raise(self, signal: str, level: Level, message: str) -> None:
        self._alerts.update(signal, level, self._windows, message)
