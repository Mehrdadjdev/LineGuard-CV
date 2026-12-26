"""Simulated PLC: an OPC UA server around ``LineLogic``, scanned at a fixed cycle."""

import asyncio
import logging
import threading
from collections.abc import Awaitable, Callable
from typing import Any

from asyncua import ua
from asyncua.server.server import Server

from lineguard.config import PlcConfig
from lineguard.pipeline.clock import Clock
from lineguard.plc.logic import GateDecision, HeartbeatWatch, LatchOutcome, LineLogic
from lineguard.plc.nodes import (
    NAMESPACE,
    RESULT_FIELDS,
    STATION,
    STATION_NODES,
    TEST_BENCH,
    TEST_BENCH_NODES,
    UINT32,
    VISION_WRITES,
    data_value,
    node_id,
)
from lineguard.plc.types import PlcResult, ResultCode

logger = logging.getLogger(__name__)
_START_TIMEOUT_S = 10.0


async def read_result(
    read: Callable[[str], Awaitable[Any]], last_seq: int
) -> tuple[int, PlcResult] | None:
    """Sequence-lock read of the result fields.

    Returns None when nothing new is there or when the vision station is writing. An odd
    sequence number means "write in progress"; a number that changed while the fields were
    read means the read may be torn. The next scan tries again.
    """
    seq = int(await read("ResultSeq"))
    if seq == last_seq or seq % 2 == 1:
        return None
    part_id, code, score, trigger = [await read(name) for name in RESULT_FIELDS]
    if int(await read("ResultSeq")) != seq:
        return None
    try:
        result = PlcResult(int(part_id), ResultCode(code), float(score), int(trigger))
    except ValueError:  # unknown result code: treated as "no result", never as OK
        result = PlcResult(int(part_id), ResultCode.NONE, float(score), int(trigger))
    return seq, result


class MockPlc:
    """Runs the server and the scan cycle in its own thread."""

    def __init__(self, config: PlcConfig, clock: Clock, deadline_s: float) -> None:
        self._config = config
        self._clock = clock
        self._deadline_s = deadline_s
        self._lock = threading.Lock()
        self._photo_eye: list[float] = []
        self._decisions: list[GateDecision] = []
        self._alarm = False
        self._logic = LineLogic(config, deadline_s)
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._stop = threading.Event()
        self._error: BaseException | None = None

    # -- called from other threads --------------------------------------------------

    def start(self) -> None:
        """Start, or start again after ``stop``. A restart begins with an empty register."""
        self._logic = LineLogic(self._config, self._deadline_s)
        with self._lock:
            self._photo_eye.clear()  # a PLC that is off does not see any part
        self._started.clear()
        self._stop.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run, name="mock-plc", daemon=True)
        self._thread.start()
        if not self._started.wait(_START_TIMEOUT_S) or self._error is not None:
            raise RuntimeError(f"mock PLC did not start at {self._config.url}") from self._error

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_START_TIMEOUT_S)
            self._thread = None

    def part_present(self, t_s: float) -> None:
        """Photo-eye input, driven by the simulator's ground truth."""
        with self._lock:
            self._photo_eye.append(t_s)

    @property
    def decisions(self) -> list[GateDecision]:
        with self._lock:
            return list(self._decisions)

    @property
    def alarm(self) -> bool:
        return self._alarm

    @property
    def counters(self) -> dict[str, int]:
        logic = self._logic
        return {
            "no_result_rejects": logic.no_result_rejects,
            "unmatched_results": logic.unmatched_results,
            "late_results": logic.late_results,
        }

    # -- server thread --------------------------------------------------------------

    def _run(self) -> None:
        try:
            asyncio.run(self._serve())
        except BaseException as error:
            logger.exception("mock PLC stopped with an error")
            self._error = error
        finally:
            self._started.set()

    async def _serve(self) -> None:
        server = Server()
        await server.init()
        server.set_endpoint(self._config.url)
        server.set_security_policy([ua.SecurityPolicyType.NoSecurity])
        server.set_server_name("LineGuard-CV simulated PLC")
        namespace = await server.register_namespace(NAMESPACE)
        for parent, names in ((STATION, STATION_NODES), (TEST_BENCH, TEST_BENCH_NODES)):
            folder = await server.nodes.objects.add_object_with_id(
                ua.NodeId(parent, namespace),
                ua.QualifiedName(parent.rsplit(".", 1)[-1], namespace),
            )
            for name, kind in names.items():
                zero = 0.0 if kind is ua.VariantType.Float else 0
                node = await folder.add_variable_with_id(
                    node_id(name, namespace, parent),
                    ua.QualifiedName(name, namespace),
                    ua.Variant(zero, kind),
                )
                if name in VISION_WRITES or parent == TEST_BENCH:
                    await node.set_writable()

        async def read(name: str, parent: str = STATION) -> Any:
            value = server.read_attribute_value(node_id(name, namespace, parent)).Value
            return 0 if value is None else value.Value

        async def write(name: str, value: int) -> None:
            await server.write_attribute_value(node_id(name, namespace), data_value(name, value))

        async with server:
            self._started.set()
            await self._scan_loop(read, write)

    async def _scan_loop(
        self, read: Callable[..., Awaitable[Any]], write: Callable[[str, int], Awaitable[None]]
    ) -> None:
        config, logic = self._config, self._logic
        watch = HeartbeatWatch(config.heartbeat_timeout_s, self._clock.now())
        last_seq, beat, next_beat, bench_time = 0, 0, self._clock.now(), 0
        while not self._stop.is_set():
            now = self._clock.now()
            with self._lock:
                arrivals, self._photo_eye = self._photo_eye, []
            bench = int(await read("PhotoEyeTimeMs", TEST_BENCH))
            if bench != bench_time:
                bench_time = bench
                arrivals.append(bench / 1e3)
            for t_s in arrivals:
                logic.part_present(t_s)

            if (new := await read_result(read, last_seq)) is not None:
                last_seq, result = new
                # Acknowledged means latched: a refused result must not look delivered.
                if logic.latch(result, now) is LatchOutcome.LATCHED:
                    await write("AckSeq", last_seq)
                await write("UnmatchedResults", logic.unmatched_results)

            decisions = logic.gate(now)
            if decisions:
                with self._lock:
                    self._decisions += decisions
                await write("NoResultRejects", logic.no_result_rejects)

            alarm = not watch.update(int(await read("VisionHeartbeat")), now)
            if alarm != self._alarm:
                self._alarm = alarm
                await write("PlcAlarm", int(alarm))
            if now >= next_beat:
                beat = (beat + 1) % UINT32
                next_beat = now + config.heartbeat_period_s
                await write("PlcHeartbeat", beat)
            await asyncio.sleep(config.scan_cycle_s)
