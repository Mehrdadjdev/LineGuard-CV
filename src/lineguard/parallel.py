"""Worker processes for offline work."""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor


def worker_pool(workers: int) -> ProcessPoolExecutor:
    """Pool of freshly started processes.

    Linux copies the running process by default. A copy of a process whose libraries hold
    threads and locks (PyTorch, ONNX Runtime, OpenCV) can wait forever.
    """
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
