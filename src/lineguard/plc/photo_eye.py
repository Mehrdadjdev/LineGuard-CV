"""Test-bench link to a simulated PLC in another process.

On a real line the photo-eye is wired to the PLC. When the simulated PLC runs in the same
process the simulator calls it directly; otherwise this class writes the time of each part
to a node of the ``TestBench`` object. It is not part of the vision / PLC interface.
"""

import asyncio
import logging
import threading

from asyncua.client.client import Client

from lineguard.plc.nodes import NAMESPACE, TEST_BENCH, data_value, node_id

logger = logging.getLogger(__name__)


class RemotePhotoEye:
    def __init__(self, url: str) -> None:
        self._url = url
        self._loop = asyncio.new_event_loop()
        self._times: asyncio.Queue[float | None] = asyncio.Queue()
        self._thread = threading.Thread(target=self._run, name="photo-eye", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def part_present(self, t_s: float) -> None:
        self._loop.call_soon_threadsafe(self._times.put_nowait, t_s)

    def stop(self) -> None:
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._times.put_nowait, None)
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        try:
            self._loop.run_until_complete(self._forward())
        except Exception:
            logger.exception("photo-eye link to the simulated PLC failed")

    async def _forward(self) -> None:
        async with Client(self._url) as client:
            namespace = await client.get_namespace_index(NAMESPACE)
            node = client.get_node(node_id("PhotoEyeTimeMs", namespace, TEST_BENCH))
            while (t_s := await self._times.get()) is not None:
                value = data_value("PhotoEyeTimeMs", round(t_s * 1e3))
                await client.write_data_values([node], [value])
