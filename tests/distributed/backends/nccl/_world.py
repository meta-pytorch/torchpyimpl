# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import torch.distributed as dist


BACKEND: str = os.environ.get("TORCHPYIMPL_TEST_BACKEND", "pynccl")

FLOAT8: tuple[torch.dtype, ...] = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
)


def world_size() -> int:
    return torch.cuda.device_count()


def wait(work: dist.Work | None) -> None:
    if work is not None:
        work.wait()


def held_elsewhere(lock: Any) -> bool:
    def probe() -> bool:
        if not lock.acquire(blocking=False):
            return True
        lock.release()
        return False

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(probe).result()


def py_work_overrides() -> bool:
    class _Probe(dist.Work):
        def is_completed(self) -> bool:
            return True

    return dist.Work.is_completed(_Probe())


_NCCL_OPS = frozenset(
    {
        "allgather",
        "allreduce",
        "alltoall",
        "broadcast",
        "recv",
        "reduce",
        "reduce_scatter",
        "resume",
        "send",
        "shrink",
        "split",
        "suspend",
    }
)


class _Recorder:
    def __init__(self, comm: object, calls: list[str]) -> None:
        self._comm = comm
        self._calls = calls

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._comm, name)
        if name not in _NCCL_OPS:
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            self._calls.append(name)
            return attr(*args, **kwargs)

        return call


def nccl_calls(group: dist.ProcessGroup | None = None) -> list[str]:
    backend = dist.get_backend_impl(group)
    calls: list[str] = []
    backend._comm = _Recorder(backend._comm, calls)
    return calls
