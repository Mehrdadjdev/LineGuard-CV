"""Latency samples per pipeline stage."""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import contextmanager

from lineguard.reporting import percentiles


class StageProfiler:
    """Collects milliseconds per stage; safe to use from several threads.

    Only the latest ``max_samples`` per stage are kept, so a long run cannot fill the memory.
    """

    def __init__(self, max_samples: int = 50_000) -> None:
        self._samples: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=max_samples))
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
            kept = {k: list(v)[warmup.get(k, 0) :] for k, v in self._samples.items()}
        return {k: percentiles(v) | {"n": len(v)} for k, v in kept.items() if v}
