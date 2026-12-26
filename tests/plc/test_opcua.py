"""Vision client and simulated PLC over real OPC UA on the loopback interface."""

import asyncio
import time
from collections.abc import Iterator

import pytest

pytest.importorskip("asyncua")

from asyncua.client.client import Client

from lineguard.pipeline import MonotonicClock, Verdict
from lineguard.plc import StationState
from lineguard.plc.client import PlcClient
from lineguard.plc.mock_server import MockPlc
from lineguard.plc.nodes import client_nodes
from lineguard.plc.photo_eye import RemotePhotoEye
from tests.plc.helpers import DEADLINE_S, eventually, fast_config, result

Line = tuple[MockPlc, PlcClient, MonotonicClock]


@pytest.fixture
def line() -> Iterator[Line]:
    clock, config = MonotonicClock(), fast_config()
    plc, client = MockPlc(config, clock, DEADLINE_S), PlcClient(config, clock, DEADLINE_S)
    plc.start()
    client.start()
    assert client.wait_ready(5.0)
    yield plc, client, clock
    client.stop()
    plc.stop()


def test_results_are_acknowledged_and_drive_the_gate(line: Line) -> None:
    plc, client, clock = line
    verdicts = [Verdict.OK, Verdict.NOK, Verdict.UNINSPECTED, None, Verdict.OK]
    for part_id, verdict in enumerate(verdicts):
        now = clock.now()
        plc.part_present(now)
        if verdict is not None:
            assert client.publish(result(part_id, now, verdict)).result(timeout=2.0) is True
        time.sleep(0.32)  # more than twice the matching window
    assert eventually(lambda: len(plc.decisions) == 5)
    assert [d.passed for d in plc.decisions] == [True, False, False, False, True]
    latched = [d.result.part_id if d.result else None for d in plc.decisions]
    assert latched == [0, 1, 2, None, 4]
    for decision in plc.decisions:
        if decision.result is not None:
            assert decision.result.trigger_time_ms == round(decision.t_present_s * 1e3)
    assert plc.counters == {"no_result_rejects": 1, "unmatched_results": 0, "late_results": 0}
    assert client.counters["acknowledged"] == 4
    assert max(client.ack_ms) < 200


def test_refused_result_is_not_reported_as_delivered(line: Line) -> None:
    plc, client, clock = line
    assert client.publish(result(0, clock.now())).result(timeout=2.0) is False  # no part there
    assert plc.counters["unmatched_results"] == 1
    assert client.counters["ack_timeouts"] == 1


def test_expired_ok_is_not_sent(line: Line) -> None:
    plc, client, clock = line
    stale = clock.now() - 0.6
    plc.part_present(stale)
    assert client.publish(result(0, stale)).result(timeout=2.0) is False
    assert client.counters == {"expired": 1}
    assert plc.counters["late_results"] == 0


def test_plc_refuses_a_late_ok_from_a_client_with_a_wrong_deadline() -> None:
    clock, config = MonotonicClock(), fast_config()
    plc, client = MockPlc(config, clock, DEADLINE_S), PlcClient(config, clock, deadline_s=60.0)
    plc.start()
    client.start()
    try:
        assert client.wait_ready(5.0)
        start = clock.now()
        plc.part_present(start)
        time.sleep(0.65)
        assert client.publish(result(0, start)).result(timeout=2.0) is False
        assert eventually(lambda: len(plc.decisions) == 1)
        assert not plc.decisions[0].passed
        assert plc.counters["late_results"] == 1
    finally:
        client.stop()
        plc.stop()


def test_stopped_vision_station_raises_the_alarm_and_parts_are_rejected(line: Line) -> None:
    plc, client, clock = line
    assert eventually(lambda: not plc.alarm)
    first = clock.now()
    plc.part_present(first)
    assert client.publish(result(0, first)).result(timeout=2.0)
    client.stop()
    stopped = time.monotonic()
    second = clock.now()
    plc.part_present(second)
    assert client.publish(result(1, second)).result(timeout=1.0) is False
    assert eventually(lambda: plc.alarm, 2.0)
    assert time.monotonic() - stopped <= 0.3 + 0.05 + 0.1  # timeout, one period, scheduling

    async def alarm_node() -> int:
        async with Client(client.url) as reader:
            return int(await (await client_nodes(reader))["PlcAlarm"].read_value())

    assert eventually(lambda: asyncio.run(alarm_node()) == 1)
    assert eventually(lambda: len(plc.decisions) == 2)
    assert [d.passed for d in plc.decisions] == [True, False]


def test_plc_outage_and_restart(line: Line) -> None:
    plc, client, clock = line
    now = clock.now()
    plc.part_present(now)
    assert client.publish(result(0, now)).result(timeout=2.0)
    plc.stop()
    stopped = time.monotonic()
    assert eventually(lambda: client.state is StationState.FAULT, 2.0)
    assert time.monotonic() - stopped <= 0.3 + 0.05 + 0.1
    assert client.publish(result(1, clock.now())).result(timeout=1.0) is False
    plc.start()
    assert client.wait_ready(5.0)
    now = clock.now()
    plc.part_present(now)
    assert client.publish(result(2, now)).result(timeout=2.0) is True


def test_client_starts_before_the_plc() -> None:
    clock, config = MonotonicClock(), fast_config(reconnect_min_s=0.1)
    plc, client = MockPlc(config, clock, DEADLINE_S), PlcClient(config, clock, DEADLINE_S)
    client.start()
    try:
        assert client.publish(result(0, 0.0)).result(timeout=1.0) is False
        assert not client.wait_ready(0.3)
        plc.start()
        assert client.wait_ready(5.0)
    finally:
        client.stop()
        plc.stop()
    assert client.publish(result(1, 0.0)).result(timeout=1.0) is False  # after the shutdown


def test_remote_photo_eye_survives_a_plc_restart() -> None:
    config, clock = fast_config(), MonotonicClock(system=True)
    plc = MockPlc(config, clock, DEADLINE_S)
    eye = RemotePhotoEye(config.url)
    plc.start()
    eye.start()
    try:
        assert eventually(lambda: eye.connected)
        eye.part_present(clock.now())
        assert eventually(lambda: len(plc.decisions) == 1)
        plc.stop()
        eye.part_present(clock.now())  # nobody sees this part
        assert eventually(lambda: not eye.connected)
        plc.start()
        assert eventually(lambda: eye.connected)
        eye.part_present(clock.now())
        assert eventually(lambda: len(plc.decisions) == 2)
        time.sleep(0.1)
        assert len(plc.decisions) == 2
    finally:
        eye.stop()
        plc.stop()
