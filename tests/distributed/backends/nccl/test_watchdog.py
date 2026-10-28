# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, free_port
from tests.distributed.backends.nccl._world import BACKEND, world_size
from torch._C._distributed_c10d import ErrorType

from torchpyimpl.distributed.backends.nccl._watchdog import Failure


def test_failure_records_first_error_and_aborts_once() -> None:
    aborts: list[int] = []
    failure = Failure(lambda: aborts.append(1))
    failure.check()
    failure.fail(ErrorType.TIMEOUT, "first")
    failure.fail(ErrorType.COMM_ERROR, "second")
    assert failure.kind == ErrorType.TIMEOUT and aborts == [1]
    with pytest.raises(dist.DistBackendError, match="first"):
        failure.check()


@dist_worker(backend=BACKEND)
def _hung_collective(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl", timeout=timedelta(seconds=2))
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    assert backend.get_error() == ErrorType.SUCCESS
    if rank == 0:
        work = dist.all_reduce(t, group=pg, async_op=True)
        deadline = time.monotonic() + 30
        while backend.comm_ptr != 0:
            assert time.monotonic() < deadline, "watchdog did not abort"
            time.sleep(0.05)
        assert backend.get_error() == ErrorType.TIMEOUT
        torch.cuda.synchronize()
        with pytest.raises(
            dist.DistBackendError, match=r"allreduce #2 on rank 0 .* within 0:00:02"
        ):
            work.wait()
        with pytest.raises(dist.DistBackendError, match="did not complete"):
            dist.all_reduce(t, group=pg)
    else:
        backend.abort()
    dist.barrier()
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _per_op_timeout_overrides_group(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    dist.set_timeout(timedelta(seconds=7), pg)
    assert backend.options._timeout == timedelta(seconds=7)
    dist.all_reduce(torch.ones(4, device="cuda"), group=pg)
    assert backend.get_error() == ErrorType.SUCCESS
    dist.destroy_process_group(pg)


@pytest.mark.multi_gpu
def test_hung_collective_aborts_and_raises() -> None:
    ws = world_size()
    mp.spawn(_hung_collective, args=(ws, free_port()), nprocs=ws)


@pytest.mark.multi_gpu
def test_set_timeout() -> None:
    ws = world_size()
    mp.spawn(_per_op_timeout_overrides_group, args=(ws, free_port()), nprocs=ws)
