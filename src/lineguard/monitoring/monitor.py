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
from lineguard.monitoring.drift import ks_p_value, psi, psi_noise_limit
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

    def __init__(self, known: list[float], limits: tuple[float, float], weight: float) -> None:
        self._scale = max(float(np.mean(known)), 1e-9)
        self._limits = limits
        sigma = float(np.std(known, ddof=1)) / self._scale if len(known) > 1 else 0.0
        self._chart = EwmaChart(1.0, sigma, weight)
        self._state = 1.0
        self.means: list[float] = []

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
    """Pipeline observer.

    ``reference_quality`` holds the brightness and sharpness of the parts the bundle was
    built with. Without it the first window becomes the reference, and a drift that is
    already there at the start stays unseen.
    """

    def __init__(
        self,
        config: MonitoringConfig,
        reference_scores: list[float],
        threshold: float,
        reference_quality: dict[str, list[float]] | None = None,
    ) -> None:
        self._config = config
        self._threshold = threshold
        self._reference = [s for s in reference_scores if s < threshold]
        # The usual limit of 0.25 assumes large samples; small ones exceed it by chance.
        self._psi_critical = _PSI_CRITICAL
        if len(self._reference) >= _MIN_SCORES:
            noise = psi_noise_limit(len(self._reference), config.window_parts)
            self._psi_critical = max(_PSI_CRITICAL, noise)
        self._lock = threading.Lock()
        self._window = _Window()
        self._windows = 0
        self._limits = {
            "brightness": config.brightness_range,
            "sharpness": config.sharpness_range,
        }
        self._quality: dict[str, _QualitySignal] = {}
        if reference_quality is not None:
            self._set_reference(reference_quality)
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
        measured = {"brightness": window.brightness, "sharpness": window.sharpness}
        if not self._quality:
            self._set_reference(measured)
        self._score_shift(window)
        self._nok(window)
        config = self._config
        for name, values in measured.items():
            signal = self._quality[name]
            level, deviation = signal.update(values)
            mean = signal.means[-1]
            self._values[name] = mean
            self._raise(name, level, f"{name} at {mean:.2f} of commissioning ({deviation:.1f} s)")
            left = parts_to_limit(signal.means, config.window_parts, *self._limits[name])
            key = f"{name}_parts_to_limit"
            self._values.pop(key, None)
            if left is not None:
                self._values[key] = left
            soon = left is not None and left < config.horizon_parts
            message = f"{name} leaves its validated range in about {left or 0:.0f} parts"
            self._raise(key, Level.WARNING if soon else Level.OK, message)

    def _set_reference(self, quality: dict[str, list[float]]) -> None:
        for name, limits in self._limits.items():
            self._quality[name] = _QualitySignal(quality[name], limits, self._config.ewma_weight)

    def _score_shift(self, window: _Window) -> None:
        if min(len(window.scores), len(self._reference)) < _MIN_SCORES:
            return
        p_value = ks_p_value(self._reference, window.scores)
        index = psi(self._reference, window.scores)
        self._values |= {"score_ks_p_value": p_value, "score_psi": index}
        level = Level.OK
        if p_value < _KS_WARNING:
            level = Level.CRITICAL if index > self._psi_critical else Level.WARNING
        self._raise("score", level, f"scores of good parts moved: p {p_value:.1e}, PSI {index:.2f}")

    def _nok(self, window: _Window) -> None:
        if not window.inspected:
            return
        if self._nok_rate is None:  # the first window with inspected parts is the reference
            self._nok_rate = smoothed_rate(window.nok, window.inspected)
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
