import numpy as np
import pytest

from lineguard.tracking import KalmanBox

DT = 1 / 30


def test_learns_constant_velocity() -> None:
    box = KalmanBox(100.0, 50.0, 288.0, 288.0)
    for i in range(1, 31):
        box.predict(DT)
        box.update(100.0 + 16.0 * i, 50.0, 288.0, 288.0)
    assert box.velocity == pytest.approx((480.0, 0.0), abs=2.0)
    assert box.centre == pytest.approx((580.0, 50.0), abs=0.5)
    assert box.size == pytest.approx((288.0, 288.0), abs=0.1)


def test_coasts_through_missing_measurements() -> None:
    box = KalmanBox(100.0, 50.0, 288.0, 288.0)
    for i in range(1, 31):
        box.predict(DT)
        box.update(100.0 + 16.0 * i, 50.0, 288.0, 288.0)
    for _ in range(5):
        box.predict(DT)
    assert box.centre[0] == pytest.approx(580.0 + 80.0, abs=2.0)


def test_supports_a_variable_time_step() -> None:
    box = KalmanBox(0.0, 0.0, 10.0, 10.0)
    t = 0.0
    for dt in [DT, 2 * DT, DT, 3 * DT] * 8:
        t += dt
        box.predict(dt)
        box.update(300.0 * t, 0.0, 10.0, 10.0)
    assert box.velocity[0] == pytest.approx(300.0, abs=2.0)


def test_smooths_measurement_noise() -> None:
    rng = np.random.default_rng(0)
    box = KalmanBox(0.0, 0.0, 288.0, 288.0)
    raw, filtered = [], []
    for i in range(1, 201):
        truth = 16.0 * i
        measured = truth + rng.normal(0.0, 3.0)
        box.predict(DT)
        box.update(measured, 0.0, 288.0, 288.0)
        if i > 50:
            raw.append(measured - truth)
            filtered.append(box.centre[0] - truth)
    assert np.std(filtered) < 0.9 * np.std(raw)
