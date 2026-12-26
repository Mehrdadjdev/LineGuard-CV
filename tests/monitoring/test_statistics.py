import numpy as np
import pytest

from lineguard.monitoring import AlertManager, Level
from lineguard.monitoring.charts import (
    EwmaChart,
    p_chart_upper_limit,
    parts_to_limit,
    smoothed_rate,
)
from lineguard.monitoring.drift import ks_p_value, psi, psi_noise_limit


def test_psi_separates_noise_from_shift() -> None:
    rng = np.random.default_rng(0)
    reference = rng.normal(size=40)  # the size of a real normal-validation set
    same = [psi(reference, rng.normal(size=200)) for _ in range(200)]
    moved = [psi(reference, rng.normal(1.0, 1.0, 200)) for _ in range(200)]
    assert np.mean(np.array(same) > 0.25) < 0.1
    assert np.mean(np.array(moved) > 0.25) > 0.95


def test_psi_of_identical_samples_is_almost_zero_and_empty_bins_are_finite() -> None:
    values = np.linspace(0, 1, 200)
    assert psi(values, values) == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(psi(values, values + 10))


def test_psi_limit_covers_the_noise_of_small_samples() -> None:
    limit = psi_noise_limit(40, 50)
    rng = np.random.default_rng(5)
    values = [psi(rng.normal(size=40), rng.normal(size=50)) for _ in range(400)]
    assert np.mean(np.array(values) > limit) < 0.03
    assert limit > 0.25 > psi_noise_limit(2000, 2000)


def test_ks_p_value() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(size=100)
    assert ks_p_value(reference, rng.normal(size=200)) > 0.01
    assert ks_p_value(reference, rng.normal(1.0, 1.0, 200)) < 1e-6


def test_ewma_by_hand() -> None:
    chart = EwmaChart(centre=10.0, sigma=3.0, weight=0.2)
    state = chart.advance(10.0, [15.0, 10.0])
    assert state == pytest.approx(10.8)  # 11.0, then 0.2 * 10 + 0.8 * 11
    assert chart.deviation(state) == pytest.approx(0.8)  # sigma of the average is 1


def test_p_chart_limit_and_rate() -> None:
    assert p_chart_upper_limit(0.1, 200) == pytest.approx(0.1636, abs=1e-4)
    assert smoothed_rate(0, 198) == pytest.approx(1 / 200)


def test_parts_to_limit() -> None:
    falling = [1.0, 0.98, 0.96, 0.94, 0.92]
    # Six windows from the centre of the last window, so five and a half from its end.
    assert parts_to_limit(falling, 200, 0.8, 1.2) == pytest.approx(5.5 * 200)
    rising = [1.0, 1.02, 1.04, 1.06, 1.08]
    assert parts_to_limit(rising, 200, 0.8, 1.2) == pytest.approx(5.5 * 200)
    almost = [0.84, 0.832, 0.824, 0.816, 0.808]
    assert parts_to_limit(almost, 200, 0.805, 1.2) == 0.0
    assert parts_to_limit(falling[:4], 200, 0.8, 1.2) is None  # not enough points
    assert parts_to_limit([1.0, 1.01, 0.99, 1.01, 1.0], 200, 0.8, 1.2) is None  # no trend
    assert parts_to_limit([0.79] * 5, 200, 0.8, 1.2) == 0.0


def test_alerts_need_two_windows_to_rise_and_to_fall() -> None:
    alerts = AlertManager()
    levels = [
        (Level.WARNING, Level.OK),  # one window is not enough
        (Level.OK, Level.OK),
        (Level.WARNING, Level.OK),
        (Level.CRITICAL, Level.WARNING),  # both windows support at least a warning
        (Level.CRITICAL, Level.CRITICAL),
        (Level.OK, Level.CRITICAL),
        (Level.WARNING, Level.WARNING),
        (Level.OK, Level.WARNING),
        (Level.OK, Level.OK),
    ]
    for window, (level, expected) in enumerate(levels):
        alerts.update("x", level, window, "m")
        assert alerts.active.get("x", Level.OK) is expected, window
    assert [e.level for e in alerts.events] == [
        Level.WARNING, Level.CRITICAL, Level.WARNING, Level.OK,
    ]  # fmt: skip
