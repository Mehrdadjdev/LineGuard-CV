"""Latency samples per pipeline stage."""

import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager

from lineguard.reporting import percentiles


class StageProfiler:
    """Collects milliseconds per stage; safe to use from several threads."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def record(self, stage: str, milliseconds: float) -> None:
        with self._lock:
            self._samples[stage].append(milliseconds)

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter() - start) * 1e3)

    def samples(self, stage: str) -> list[float]:
        with self._lock:
            return list(self._samples.get(stage, []))

    def summary(self, warmup: dict[str, int] | None = None) -> dict[str, dict[str, float]]:
        """p50, p95 and p99 per stage, without the first ``warmup[stage]`` samples."""
        warmup = warmup or {}
        with self._lock:
            kept = {k: v[warmup.get(k, 0) :] for k, v in self._samples.items()}
        return {k: percentiles(v) | {"n": len(v)} for k, v in kept.items() if v}
