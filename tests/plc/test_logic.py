import asyncio

import pytest

from lineguard.config import PlcConfig
from lineguard.plc import HeartbeatWatch, LatchOutcome, LineLogic, PlcResult, ResultCode

pytest.importorskip("asyncua")

from lineguard.plc.mock_server import read_result
from lineguard.plc.nodes import RESULT_FIELDS


def ok(part_id: int, t_ms: int) -> PlcResult:
    return PlcResult(part_id, ResultCode.OK, 0.5, t_ms)


def line() -> LineLogic:
    return LineLogic(PlcConfig(), deadline_s=0.5)


@pytest.mark.parametrize(
    ("code", "passes"),
    [(ResultCode.OK, True), (ResultCode.NOK, False), (ResultCode.UNINSPECTED, False)],
)
def test_only_ok_passes_the_gate(code: ResultCode, passes: bool) -> None:
    logic = line()
    logic.part_present(10.0)
    assert logic.latch(PlcResult(0, code, 0.5, 10_020), 10.1) is LatchOutcome.LATCHED
    assert logic.gate(10.99) == []
    decisions = logic.gate(11.0)
    assert [d.passed for d in decisions] == [passes]
    assert logic.no_result_rejects == 0


def test_part_without_result_is_rejected_and_counted() -> None:
    logic = line()
    for t in (1.0, 2.0, 3.0):
        logic.part_present(t)
    logic.latch(ok(0, 1000), 1.1)
    logic.latch(ok(2, 3000), 3.1)
    assert [d.passed for d in logic.gate(4.0)] == [True, False, True]
    assert logic.no_result_rejects == 1


def test_late_ok_is_refused_but_a_late_reject_is_kept() -> None:
    logic = line()
    logic.part_present(1.0)
    assert logic.latch(ok(0, 1000), 1.0 + 0.5 + 0.1 + 0.001) is LatchOutcome.TOO_LATE
    late_nok = PlcResult(0, ResultCode.NOK, 3.0, 1000)
    assert logic.latch(late_nok, 1.7) is LatchOutcome.LATCHED
    assert [d.passed for d in logic.gate(2.0)] == [False]
    assert logic.late_results == 1


def test_result_must_match_an_open_slot() -> None:
    logic = line()
    logic.part_present(1.0)
    assert logic.latch(ok(0, 1200), 1.25) is LatchOutcome.UNMATCHED  # 200 ms away
    assert logic.latch(ok(0, 1000), 1.25) is LatchOutcome.LATCHED
    # A second result cannot turn a decision around.
    assert logic.latch(ok(0, 1000), 1.3) is LatchOutcome.UNMATCHED
    none = PlcResult(0, ResultCode.NONE, 0.0, 1000)
    assert logic.latch(none, 1.3) is LatchOutcome.UNMATCHED
    assert logic.unmatched_results == 3


def test_heartbeat_watch() -> None:
    watch = HeartbeatWatch(1.0, now_s=0.0)
    assert watch.update(5, 0.1)
    assert not watch.seen  # a constant value is not a heartbeat
    assert watch.update(6, 0.5)
    assert watch.seen
    assert watch.update(6, 1.5)
    assert not watch.update(6, 1.51)
    assert watch.update(7, 9.0)


class _Station:
    """Nodes that a writer changes one at a time, as an unlucky network schedule would."""

    def __init__(self) -> None:
        self.values: dict[str, float] = dict.fromkeys(("ResultSeq", *RESULT_FIELDS), 0)

    async def read(self, name: str) -> float:
        value = self.values[name]
        await asyncio.sleep(0)
        return value

    async def write_record(self, k: int) -> None:
        async def put(name: str, value: float) -> None:
            self.values[name] = value
            await asyncio.sleep(0)

        await put("ResultSeq", 2 * k - 1)
        for name, value in zip(RESULT_FIELDS, record(k), strict=True):
            await put(name, value)
        await put("ResultSeq", 2 * k)


def record(k: int) -> tuple[int, int, float, int]:
    return k, 1 + k % 3, k / 4, 1000 * k


@pytest.mark.parametrize("pause", range(12))
def test_interleaved_writes_are_never_read_torn(pause: int) -> None:
    """The writer does not wait for acknowledgements here, the worst case for the reader."""

    async def scenario() -> list[PlcResult]:
        station, seen, last = _Station(), [], 0
        done = asyncio.Event()

        async def write() -> None:
            for k in range(1, 60):
                await station.write_record(k)
                for _ in range((k * pause) % 12):
                    await asyncio.sleep(0)
            done.set()

        async def scan() -> None:
            nonlocal last
            while not done.is_set() or station.values["ResultSeq"] != last:
                if (new := await read_result(station.read, last)) is not None:
                    last = new[0]
                    seen.append(new[1])
                await asyncio.sleep(0)

        await asyncio.gather(write(), scan())
        return seen

    seen = asyncio.run(scenario())
    assert seen
    written = {k: PlcResult(k, ResultCode(1 + k % 3), k / 4, 1000 * k) for k in range(1, 60)}
    assert all(r == written[r.part_id] for r in seen)


def test_unknown_result_code_is_not_ok() -> None:
    station = _Station()
    station.values |= {"ResultSeq": 2, "Result": 77}
    new = asyncio.run(read_result(station.read, 0))
    assert new is not None
    assert new[1].code is ResultCode.NONE
