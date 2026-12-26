"""Frame sources: simulator frames with the ground truth removed, optionally in real time."""

import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator

from lineguard.pipeline.clock import Clock
from lineguard.pipeline.contracts import CameraFrame
from lineguard.simulator import Frame


class LiveFrameSource:
    """Delivers frames at their time stamps, like a free-running camera.

    A producer thread waits for each frame's time and offers it to the frame loop. If the
    loop is still busy with earlier frames, the new frame is dropped and counted.
    ``on_truth`` gets every frame at its time, dropped or not: sensors other than the camera
    do not depend on the vision station. ``on_drop`` is called for every dropped frame.
    An error of the camera ends the iteration and is raised in the frame loop.
    """

    def __init__(
        self,
        frames: Iterable[Frame],
        clock: Clock,
        on_truth: Callable[[Frame, float], None] | None = None,
        on_drop: Callable[[], None] | None = None,
    ) -> None:
        self._frames = frames
        self._on_truth = on_truth
        self._on_drop = on_drop
        self._error: Exception | None = None
        self._clock = clock
        self._slot: queue.Queue[CameraFrame | None] = queue.Queue(maxsize=1)
        self.dropped = 0

    def __iter__(self) -> Iterator[CameraFrame]:
        threading.Thread(target=self._produce, name="camera", daemon=True).start()
        while (frame := self._slot.get()) is not None:
            yield frame
        if self._error is not None:
            raise self._error

    def _produce(self) -> None:
        try:
            self._deliver()
        except Exception as error:
            self._error = error
        finally:
            self._slot.put(None)

    def _deliver(self) -> None:
        offset: float | None = None
        for frame in self._frames:
            if offset is None:
                offset = self._clock.now() - frame.t_s
            due = frame.t_s + offset
            wait = due - self._clock.now()
            if wait > 0:
                time.sleep(wait)
            if self._on_truth is not None:
                self._on_truth(frame, due)
            try:
                self._slot.put_nowait(CameraFrame(frame.index, due, frame.image))
            except queue.Full:
                self.dropped += 1
                if self._on_drop is not None:
                    self._on_drop()
