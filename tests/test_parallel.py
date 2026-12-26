"""Worker processes must not inherit the state of the running process."""

from lineguard.parallel import worker_pool


def test_workers_are_fresh_processes() -> None:
    with worker_pool(2) as pool:
        assert pool._mp_context.get_start_method() == "spawn"  # type: ignore[attr-defined]
        assert list(pool.map(abs, [-1, 2])) == [1, 2]
