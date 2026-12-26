"""Vision side of the PLC interface. All asyncio code stays in this adapter's thread."""

import asyncio
import contextlib
import logging
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import Future

from asyncua.client.client import Client
from asyncua.common.node import Node

from lineguard.config import PlcConfig
from lineguard.pipeline.clock import Clock
from lineguard.pipeline.contracts import InspectionResult, Verdict
from lineguard.plc.logic import HeartbeatWatch
from lineguard.plc.nodes import (
    RESULT_FIELDS,
    UINT32,
    client_nodes,
    data_value,
)
from lineguard.plc.types import ResultCode, StationState

logger = logging.getLogger(__name__)
_CODES = {
    Verdict.OK: ResultCode.OK,
    Verdict.NOK: ResultCode.NOK,
    Verdict.UNINSPECTED: ResultCode.UNINSPECTED,
}
_POLL_S = 0.005

_Item = tuple[InspectionResult, "Future[bool]", float]


class PlcClient:
    """``ResultSink`` that writes results to the PLC and waits for the acknowledgement."""

    def __init__(self, config: PlcConfig, clock: Clock, deadline_s: float) -> None:
        self._config = config
        self._clock = clock
        self._deadline_s = deadline_s
        self._state = StationState.INIT
        self._counts: Counter[str] = Counter()
        self._ack_ms: deque[float] = deque(maxlen=10_000)
        self._trigger_to_ack_ms: deque[float] = deque(maxlen=10_000)
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._queue: asyncio.Queue[_Item] = asyncio.Queue()
        self._stopping = False
        self._main: asyncio.Task[None] | None = None
        self._thread = threading.Thread(target=self._run, name="plc-client", daemon=True)

    # -- called from other threads --------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Stop writing. The PLC then loses the heartbeat and rejects what has no OK."""
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._cancel)
            self._thread.join(timeout=10.0)

    def publish(self, result: InspectionResult) -> "Future[bool]":
        """Queue a result. The future is True only if the PLC has latched it."""
        future: Future[bool] = Future()
        item = (result, future, time.perf_counter())
        try:
            self._loop.call_soon_threadsafe(self._accept, item)
        except RuntimeError:  # the loop is closed
            self._resolve(item, False, "undeliverable")
        return future

    def wait_ready(self, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while self.state is not StationState.READY:
            if time.monotonic() > end:
                return False
            time.sleep(0.01)
        return True

    @property
    def state(self) -> StationState:
        return self._state

    @property
    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    @property
    def url(self) -> str:
        return self._config.url

    @property
    def ack_ms(self) -> list[float]:
        """Time from ``publish`` to the acknowledgement, per delivered result."""
        with self._lock:
            return list(self._ack_ms)

    @property
    def trigger_to_ack_ms(self) -> list[float]:
        """Time from the trigger to the acknowledgement, per delivered result."""
        with self._lock:
            return list(self._trigger_to_ack_ms)

    # -- adapter thread -------------------------------------------------------------

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        try:
            self._main = self._loop.create_task(self._connect_forever())
            with contextlib.suppress(asyncio.CancelledError):
                self._loop.run_until_complete(self._main)
        finally:
            self._stopping = True
            self._state = StationState.FAULT
            self._loop.run_until_complete(asyncio.sleep(0))  # accept what was still on its way
            self._fail_pending()
            self._loop.close()

    def _cancel(self) -> None:
        self._stopping = True
        if self._main is not None:
            self._main.cancel()

    def _accept(self, item: _Item) -> None:
        if self._state is StationState.READY and not self._stopping:
            self._queue.put_nowait(item)
        else:
            self._resolve(item, False, "undeliverable")

    def _resolve(self, item: _Item, delivered: bool, counter: str) -> None:
        with self._lock:
            self._counts[counter] += 1
            if delivered:
                self._ack_ms.append((time.perf_counter() - item[2]) * 1e3)
                elapsed = self._clock.now() - item[0].t_trigger_s
                self._trigger_to_ack_ms.append(elapsed * 1e3)
        item[1].set_result(delivered)

    def _fail_pending(self) -> None:
        while not self._queue.empty():
            self._resolve(self._queue.get_nowait(), False, "undeliverable")

    async def _connect_forever(self) -> None:
        delay = self._config.reconnect_min_s
        while True:
            client = Client(self._config.url, timeout=self._config.heartbeat_timeout_s)
            try:
                await client.connect()
                nodes = await client_nodes(client)
                delay = self._config.reconnect_min_s
                await self._session(client, nodes)
            except Exception as error:
                logger.warning("PLC connection failed: %s", error or type(error).__name__)
            finally:
                if self._state is not StationState.INIT:
                    self._state = StationState.FAULT
                self._fail_pending()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(client.disconnect(), 1.0)
            with self._lock:
                self._counts["connection_failures"] += 1
            await asyncio.sleep(delay)
            delay = min(2 * delay, self._config.reconnect_max_s)

    async def _session(self, client: Client, nodes: dict[str, Node]) -> None:
        """Runs until something fails; the first failing task ends the others."""
        async with asyncio.TaskGroup() as group:
            group.create_task(self._heartbeat(client, nodes))
            group.create_task(self._deliver(client, nodes))

    async def _heartbeat(self, client: Client, nodes: dict[str, Node]) -> None:
        """Write our heartbeat, watch the PLC's, and derive the station state."""
        watch = HeartbeatWatch(self._config.heartbeat_timeout_s, self._clock.now())
        beat = int(await nodes["VisionHeartbeat"].read_value())
        while True:
            alive = watch.update(int(await nodes["PlcHeartbeat"].read_value()), self._clock.now())
            if not alive:
                self._state = StationState.FAULT
                self._fail_pending()
            elif watch.seen:
                self._state = StationState.READY
            beat = (beat + 1) % UINT32
            values = {"VisionHeartbeat": beat, "StationState": int(self._state)}
            await self._write(client, nodes, values)
            await asyncio.sleep(self._config.heartbeat_period_s)

    async def _deliver(self, client: Client, nodes: dict[str, Node]) -> None:
        # Continue from the server's sequence number, whoever restarted.
        seq = int(await nodes["ResultSeq"].read_value())
        seq += seq % 2
        while True:
            item = await self._queue.get()
            result = item[0]
            too_late = self._clock.now() > result.t_trigger_s + self._deadline_s
            if result.verdict is Verdict.OK and too_late:
                self._resolve(item, False, "expired")
                continue
            try:
                seq = await self._write_result(client, nodes, result, seq)
                acknowledged = await self._wait_ack(nodes, seq)
            except BaseException:
                self._resolve(item, False, "undeliverable")
                raise
            self._resolve(item, acknowledged, "acknowledged" if acknowledged else "ack_timeouts")

    async def _write_result(
        self, client: Client, nodes: dict[str, Node], result: InspectionResult, seq: int
    ) -> int:
        """Odd sequence number, fields, even sequence number: the reader can detect a tear."""
        fields = (
            result.part_id % UINT32,
            int(_CODES[result.verdict]),
            result.score if result.score is not None else 0.0,
            round(result.t_trigger_s * 1e3),
        )
        await self._write(client, nodes, {"ResultSeq": (seq + 1) % UINT32})
        await self._write(client, nodes, dict(zip(RESULT_FIELDS, fields, strict=True)))
        seq = (seq + 2) % UINT32
        await self._write(client, nodes, {"ResultSeq": seq})
        return seq

    async def _wait_ack(self, nodes: dict[str, Node], seq: int) -> bool:
        end = time.monotonic() + self._config.ack_timeout_s
        while time.monotonic() < end:
            if int(await nodes["AckSeq"].read_value()) == seq:
                return True
            await asyncio.sleep(_POLL_S)
        return False

    @staticmethod
    async def _write(client: Client, nodes: dict[str, Node], values: Mapping[str, float]) -> None:
        await client.write_data_values(
            [nodes[name] for name in values],
            [data_value(name, value) for name, value in values.items()],
        )
