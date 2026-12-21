"""Pluggable parallel map over shards: Ray, a local process pool, or serial.

Tasks receive *paths*, not audio, so only small arguments cross process boundaries; each worker
reads its own input shard and writes its own output shard. That is what lets the same code scale
from a laptop process pool to a Ray cluster reading from object storage.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from typing import Any

log = logging.getLogger(__name__)


def ray_available() -> bool:
    try:
        import ray  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_executor(name: str, num_workers: int) -> str:
    if name == "auto":
        if num_workers <= 1:
            return "serial"
        return "ray" if ray_available() else "process"
    if name == "ray" and not ray_available():
        log.warning("ray not installed (uv sync --extra ray); falling back to process pool")
        return "process"
    return name


def _init_worker() -> None:
    # One BLAS/torch thread per worker: parallelism comes from processes, not threads.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def map_tasks(
    fn: Callable[..., Any],
    tasks: Iterable[tuple],
    executor: str,
    num_workers: int,
    gpu: bool = False,
) -> Iterator[Any]:
    """Yield ``fn(*task)`` results as they complete (order not guaranteed)."""
    tasks = list(tasks)
    if not tasks:
        return
    kind = resolve_executor(executor, num_workers)
    if gpu and kind == "process":
        # A single GPU: run in-process so the model is loaded once and CUDA is never forked.
        kind = "serial"

    if kind == "serial":
        for t in tasks:
            yield fn(*t)
    elif kind == "process":
        with ProcessPoolExecutor(
            max_workers=min(num_workers, len(tasks)),
            mp_context=get_context("spawn"),
            initializer=_init_worker,
        ) as pool:
            futures = [pool.submit(fn, *t) for t in tasks]
            for fut in as_completed(futures):
                yield fut.result()
    elif kind == "ray":
        yield from _ray_map(fn, tasks, num_workers, gpu)
    else:
        raise ValueError(f"unknown executor {kind!r}")


def _ray_map(fn, tasks, num_workers, gpu):
    import ray

    if not ray.is_initialized():
        ray.init(
            num_cpus=num_workers,
            include_dashboard=False,
            log_to_driver=False,
            configure_logging=False,
            runtime_env={"env_vars": {"OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}},
        )
    num_gpus = 1 if gpu and ray.cluster_resources().get("GPU", 0) >= 1 else 0
    remote = ray.remote(num_cpus=1 if not num_gpus else 0, num_gpus=num_gpus, max_retries=2)(
        _ray_wrapper
    )
    pending = [remote.remote(fn, *t) for t in tasks]
    while pending:
        done, pending = ray.wait(pending, num_returns=1)
        yield ray.get(done[0])


def _ray_wrapper(fn, *args):
    _init_worker()
    return fn(*args)


def shutdown() -> None:
    if ray_available():
        import ray

        if ray.is_initialized():
            ray.shutdown()
