# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import signal
import threading
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed.backends.pyccl import _backend_world as W

from torchpyimpl.distributed.backends.pyccl import PycclOptions, register
from torchpyimpl.distributed.backends.pyccl._backend import (
    ERROR_HANDLING_ENV,
    SHRINK_ABORT,
    SHRINK_DEFAULT,
)
from torchpyimpl.distributed.comms.pyccl import PycclError


SHORT = timedelta(seconds=2)
LONG = timedelta(seconds=60)
ABORT_AFTER_S = 0.5


def _init(rank: int, size: int, port: int, timeout: timedelta) -> torch.device:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        WORLD_SIZE=str(size),
        LOCAL_RANK=str(rank),
    )
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    register()
    dist.init_process_group(
        "pyccl", rank=rank, world_size=size, device_id=device, timeout=timeout
    )
    return device


def _abort_group_worker(rank: int, size: int, port: int) -> None:
    device = _init(rank, size, port, LONG)
    store = dist.distributed_c10d._get_default_store()
    backend = dist.group.WORLD._get_backend(device)
    if rank != 0:
        store.wait(["aborted"], LONG)
        dist.destroy_process_group()
        store.set("closed", "1")
        return
    timer = threading.Timer(ABORT_AFTER_S, dist.distributed_c10d._abort_process_group)
    timer.start()
    dist.all_reduce(torch.ones(1 << 21, device=device))
    torch.cuda.synchronize()
    timer.join()
    error = backend.communicator.error()
    assert error is not None
    assert "the communicator was aborted" in str(error)
    assert torch.full((8,), 2.0, device=device).sum().item() == 16.0
    store.set("aborted", "1")
    store.wait(["closed"], LONG)


@pytest.mark.multi_gpu
def test_abort_process_group_stops_a_waiting_collective() -> None:
    mp.spawn(_abort_group_worker, args=(2, W._free_port()), nprocs=2, join=True)


def _watchdog_worker(rank: int, size: int, port: int, teardown: bool) -> None:
    if not teardown:
        os.environ[ERROR_HANDLING_ENV] = "0"
    device = _init(rank, size, port, SHORT)
    store = dist.distributed_c10d._get_default_store()
    if rank != 0 and teardown:
        threading.Event().wait(LONG.total_seconds())
    if rank != 0:
        store.wait(["failed"], LONG)
        dist.destroy_process_group()
        store.set("closed", "1")
        return
    dist.all_reduce(torch.ones(1024, device=device))
    torch.cuda.synchronize()
    threading.Event().wait(10 * SHORT.total_seconds() if teardown else 0)
    with pytest.raises(PycclError, match="waited 2 s for a signal from rank 1"):
        dist.all_reduce(torch.ones(1024, device=device))
    store.set("failed", "1")
    dist.destroy_process_group()
    store.wait(["closed"], LONG)


@pytest.mark.multi_gpu
def test_the_watchdog_stops_the_process(capfd: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(mp.ProcessExitedException) as info:
        mp.spawn(_watchdog_worker, args=(2, W._free_port(), True), nprocs=2, join=True)
    assert info.value.error_index == 0
    assert info.value.exit_code == -signal.SIGABRT
    err = capfd.readouterr().err
    assert "rank 0: waited 2 s for a signal from rank 1" in err
    assert "the watchdog stops the process" in err


@pytest.mark.multi_gpu
def test_without_teardown_the_next_call_raises() -> None:
    mp.spawn(_watchdog_worker, args=(2, W._free_port(), False), nprocs=2, join=True)


def _shrink_worker(rank: int, size: int, port: int, flags: int) -> None:
    device = _init(rank, size, port, LONG)
    store = dist.distributed_c10d._get_default_store()
    if rank != 0:
        if flags == SHRINK_DEFAULT:
            dist.destroy_process_group()
        store.wait(["shrunk"], LONG)
        if flags == SHRINK_ABORT:
            dist.distributed_c10d._abort_process_group()
        store.set("closed", "1")
        return
    if flags == SHRINK_ABORT:
        dist.all_reduce(torch.ones(1 << 20, device=device))
    with pytest.raises(ValueError, match="scratch_bytes=1048576 .parent 268435456"):
        dist.shrink_group(
            [1], shrink_flags=flags, pg_options=PycclOptions(scratch_bytes=1 << 20)
        )
    group = dist.shrink_group([1], shrink_flags=flags, pg_options=PycclOptions())
    assert group._get_backend(device).options.settings() == PycclOptions().settings()
    assert group.size() == 1
    assert dist.get_world_size() == 1
    x = torch.arange(7.0, device=device)
    dist.all_reduce(x)
    assert torch.equal(x.cpu(), torch.arange(7.0))
    store.set("shrunk", "1")
    store.wait(["closed"], LONG)
    dist.destroy_process_group()


@pytest.mark.multi_gpu
@pytest.mark.parametrize("flags", [SHRINK_DEFAULT, SHRINK_ABORT])
def test_shrink_group_leaves_out_a_rank(flags: int) -> None:
    mp.spawn(_shrink_worker, args=(2, W._free_port(), flags), nprocs=2, join=True)


def _any_source_deadline_worker(rank: int, size: int, port: int) -> None:
    device = _init(rank, size, port, SHORT)
    store = dist.distributed_c10d._get_default_store()
    if rank == 0:
        start = time.monotonic()
        with pytest.raises(PycclError, match="rank 0: waited 2 s for a send from any"):
            dist.recv(torch.empty(64, device=device))
        assert time.monotonic() - start < 5 * SHORT.total_seconds()
        store.set("timed_out", "1")
    else:
        store.wait(["timed_out"], LONG)
    x = torch.full((64,), float(rank + 1), device=device)
    dist.all_reduce(x)
    assert torch.equal(x.cpu(), torch.full((64,), 3.0))
    dist.destroy_process_group()


@pytest.mark.multi_gpu
def test_a_receive_from_any_source_stops_at_the_deadline() -> None:
    mp.spawn(_any_source_deadline_worker, args=(2, W._free_port()), nprocs=2, join=True)
