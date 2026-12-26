"""M5 acceptance checks for monitoring, on seeded streams with known drift."""

from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from lineguard.config import DriftConfig, MonitoringConfig
from lineguard.monitoring import HealthMonitor, Level
from lineguard.pipeline import InspectionResult, PartRecord, Reason, Verdict
from lineguard.runtime import Inference
from lineguard.simulator import apply_disturbance, render_part
from lineguard.tracking import PartCrop, image_quality

THRESHOLD, MEAN, STD = 5.0, 3.0, 0.4
WINDOW = MonitoringConfig().window_parts
MAP, QUAD = np.zeros((224, 224), np.float32), np.zeros((4, 2))


def zero(_: int) -> float:
    return 0.0


@lru_cache
def _parts() -> list[np.ndarray]:
    return [render_part(50_000 + k, 256).image for k in range(150)]


def reference(seed: int) -> list[float]:
    return [float(s) for s in np.random.default_rng([seed, 9]).normal(MEAN, STD, 40)]


def test_nok_rate_is_learned_from_the_first_window_with_inspected_parts() -> None:
    monitor = run(1400, nok_rate=lambda k: 0.1 if k < 600 else 0.6, uninspected_until=200)
    assert first(monitor, "nok_rate") in (3, 4)


def test_drift_that_was_there_before_the_start_is_seen() -> None:
    """With the reference of the bundle, a restart does not declare a dim lamp normal."""
    rng = np.random.default_rng(3)
    camera = DriftConfig()  # the reference parts went through the same noisy camera
    quality = [image_quality(apply_disturbance(p, 0.0, camera, rng)) for p in _parts()[:40]]
    known = {
        "brightness": [q.brightness for q in quality],
        "sharpness": [q.sharpness for q in quality],
    }
    dim = DriftConfig(brightness_gain_end=0.7)
    monitor = run(600, dim, level=lambda _: 1.0, quality=known)
    assert first(monitor, "brightness", Level.CRITICAL) == 1
    assert monitor.history[0]["brightness"] == pytest.approx(0.7, abs=0.02)
    assert run(2000, quality=known).events == []


def run(
    parts: int,
    drift: DriftConfig | None = None,
    level: Callable[[int], float] = zero,
    score_shift: Callable[[int], float] = zero,
    nok_rate: Callable[[int], float] = lambda _: 0.1,
    seed: int = 0,
    uninspected_until: int = 0,
    quality: dict[str, list[float]] | None = None,
) -> HealthMonitor:
    monitor = HealthMonitor(MonitoringConfig(), reference(seed), THRESHOLD, quality)
    rng = np.random.default_rng(seed)
    config = drift or DriftConfig()
    for k in range(parts):
        image = _parts()[int(rng.integers(len(_parts())))]
        image = apply_disturbance(image, level(k), config, rng)
        nok = rng.random() < nok_rate(k)
        score = 8.0 if nok else min(float(rng.normal(MEAN + score_shift(k), STD)), 4.99)
        crop = PartCrop(k, k, float(k), image, image_quality(image), QUAD)
        verdict = Verdict.NOK if nok else Verdict.OK
        result = InspectionResult(k, verdict, score, THRESHOLD, k, k + 0.1, "b", "c")
        if k < uninspected_until:
            result = replace(result, verdict=Verdict.UNINSPECTED, score=None)
        monitor.on_part_closed(PartRecord(result, crop, Inference(score, MAP, 1, 1), True))
    return monitor


def first(monitor: HealthMonitor, signal: str, level: Level = Level.WARNING) -> int:
    """Window in which the signal first reached the level."""
    return next(e.window for e in monitor.events if e.signal == signal and e.level >= level)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_alert_without_drift(seed: int) -> None:
    monitor = run(2000, seed=seed)
    assert monitor.events == []
    assert monitor.snapshot()["windows"] == 10


def test_brightness_ramp() -> None:
    """Gain falls to 0.6 between part 400 and part 4400; the limit 0.8 is passed at 2400."""
    drift = DriftConfig(brightness_gain_end=0.6)

    def level(k: int) -> float:
        return min(1.0, max(0.0, (k - 400) / 4000))

    monitor = run(3000, drift, level)
    first_outside = 2400 // WINDOW
    assert first(monitor, "brightness", Level.CRITICAL) <= first_outside + 2
    assert first(monitor, "brightness") < first_outside  # the chart warns earlier

    halfway = 1400  # gain 0.9
    estimate = run(halfway, drift, level).snapshot()["values"]
    assert isinstance(estimate, dict)
    assert estimate["brightness_parts_to_limit"] == pytest.approx(2400 - halfway, rel=0.3)
    assert first(monitor, "brightness_parts_to_limit") < first_outside


def test_blur_ramp_raises_the_sharpness_alert() -> None:
    drift = DriftConfig(blur_sigma_end=2.0)
    monitor = run(2000, drift, lambda k: min(1.0, max(0.0, (k - 400) / 1000)))
    means = [
        np.mean([image_quality(apply_disturbance(i, level, drift, np.random.default_rng(0)))
                 .sharpness for i in _parts()[:40]])
        for level in np.linspace(0, 1, 11)
    ]  # fmt: skip
    lower = MonitoringConfig().sharpness_range[0]
    outside = next(k for k, m in enumerate(means) if m < lower * means[0])
    first_outside = (400 + 100 * outside) // WINDOW
    assert first(monitor, "sharpness") <= first_outside + 2


def test_score_shift_of_one_sigma() -> None:
    monitor = run(2000, score_shift=lambda k: STD if k >= 1000 else 0.0)
    assert 1000 // WINDOW <= first(monitor, "score") < 1000 // WINDOW + 2


def test_nok_rate_step() -> None:
    monitor = run(2000, nok_rate=lambda k: 0.3 if k >= 1000 else 0.1)
    assert 1000 // WINDOW <= first(monitor, "nok_rate") < 1000 // WINDOW + 2


def test_uninspected_parts_do_not_count_as_nok() -> None:
    monitor = HealthMonitor(MonitoringConfig(window_parts=10), reference(0), THRESHOLD)
    image = _parts()[0]
    crop = PartCrop(0, 0, 0.0, image, image_quality(image), QUAD)
    result = InspectionResult(
        0, Verdict.UNINSPECTED, None, THRESHOLD, 0.0, 0.5, "b", "c", Reason.DEADLINE
    )
    for _ in range(30):
        monitor.on_part_closed(PartRecord(result, crop, None, True))
    assert monitor.snapshot() == {
        "windows": 3,
        "parts_in_window": 0,
        "values": pytest.approx({"brightness": 1.0, "sharpness": 1.0}),
        "alerts": {},
    }
