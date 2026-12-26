"""The simulated PLC and the station in separate processes, as in the container demo."""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("asyncua")

from lineguard.pipeline import MonotonicClock
from lineguard.plc.client import PlcClient
from lineguard.plc.photo_eye import RemotePhotoEye
from tests.plc.helpers import DEADLINE_S, fast_config, result


@pytest.mark.parametrize("stop", [signal.SIGINT, signal.SIGTERM])
def test_plc_in_another_process(stop: signal.Signals) -> None:
    config, clock = fast_config(), MonotonicClock(system=True)
    root = Path(__file__).parents[1]
    command = [sys.executable, "-m", "lineguard", "plc-mock", "--url", config.url]
    plc = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, text=True)
    assert plc.stdout is not None
    client, eye = PlcClient(config, clock, DEADLINE_S), RemotePhotoEye(config.url)
    try:
        assert "simulated PLC at" in plc.stdout.readline()
        client.start()
        eye.start()
        assert client.wait_ready(5.0)
        now = clock.now()
        eye.part_present(now)
        assert plc.poll() is None
        # The photo-eye travels over its own connection; allow for the order of arrival.
        delivered = client.publish(result(0, now)).result(timeout=2.0)
        if not delivered:
            delivered = client.publish(result(0, now)).result(timeout=2.0)
        assert delivered
        assert plc.stdout.readline().strip() == "part 0: OK -> pass"
    finally:
        client.stop()
        eye.stop()
        plc.send_signal(stop)
        assert plc.wait(timeout=10) == 0
