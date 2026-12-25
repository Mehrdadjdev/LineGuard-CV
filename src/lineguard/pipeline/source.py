"""Frame sources: simulator frames with the ground truth removed, optionally in real time."""

import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from lineguard.pipeline.clock import Clock
from lineguard.pipeline.contracts import CameraFrame
from lineguard.simulator import Frame


def camera_frames(
    frames: Iterable[Frame], on_truth: Callable[[Frame], None] | None = None
) -> Iterator[CameraFrame]:
    """Strip the ground truth. ``on_truth`` sees the full frame, for the simulated PLC only."""
    for frame in frames:
        if on_truth is not None:
            on_truth(frame)
        yield CameraFrame(frame.index, frame.t_s, frame.image)


class LiveFrameSource:
    """Delivers frames at their time stamps, like a free-running camera.

    A producer thread waits for each frame's time and offers it to the frame loop. If the
    loop is still busy with earlier frames, the new frame is dropped and counted.
    """

    def __init__(self, frames: Iterable[CameraFrame], clock: Clock) -> None:
        self._frames = frames
        self._clock = clock
        self._slot: queue.Queue[CameraFrame | None] = queue.Queue(maxsize=1)
        self.dropped = 0

    def __iter__(self) -> Iterator[CameraFrame]:
        threading.Thread(target=self._produce, name="camera", daemon=True).start()
        while (frame := self._slot.get()) is not None:
            yield frame

    def _produce(self) -> None:
        offset: float | None = None
        for frame in self._frames:
            if offset is None:
                offset = self._clock.now() - frame.t_s
            due = frame.t_s + offset
            wait = due - self._clock.now()
            if wait > 0:
                time.sleep(wait)
            try:
                self._slot.put_nowait(CameraFrame(frame.index, due, frame.image))
            except queue.Full:
                self.dropped += 1
        self._slot.put(None)
