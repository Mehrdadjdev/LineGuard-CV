"""Fakes for pipeline tests."""

import threading
from collections.abc import Callable

import numpy as np

from lineguard.config import DriftConfig, SimulatorConfig
from lineguard.pipeline import CameraFrame, PartRecord
from lineguard.runtime import Inference
from lineguard.simulator import ConveyorSimulator, SyntheticPartProvider


class FakeInspector:
    """Scores a crop by its brightness; ``before`` runs first, to inject delays."""

    def __init__(self, before: Callable[[int], None] | None = None) -> None:
        self.before = before
        self.calls = 0

    def infer(self, image: np.ndarray) -> Inference:
        call = self.calls
        self.calls += 1
        if self.before is not None:
            self.before(call)
        return Inference(float(image.mean()), np.zeros((224, 224), np.float32), 1.0, 1.0)


class Recorder:
    def __init__(self) -> None:
        self.records: list[PartRecord] = []
        self.changed = threading.Condition()

    def on_part_closed(self, record: PartRecord) -> None:
        with self.changed:
            self.records.append(record)
            self.changed.notify_all()

    def wait_for(self, count: int, timeout: float = 5.0) -> None:
        with self.changed:
            assert self.changed.wait_for(lambda: len(self.records) >= count, timeout)


def belt(n_parts: int, seed: int = 0) -> list[CameraFrame]:
    """Every third frame of a run that triggers ``n_parts`` parts."""
    config = SimulatorConfig(
        seed=seed, duration_s=1.65 + (n_parts - 1) + 0.2, drift=DriftConfig(noise_std=0.0)
    )
    simulator = ConveyorSimulator(config, SyntheticPartProvider(seed, 0.3, 272))
    return [CameraFrame(f.index, f.t_s, f.image) for f in simulator if f.index % 3 == 0]
