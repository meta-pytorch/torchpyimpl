# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import driver as cuda_driver

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed.backends.pyccl.kernels import _launch, _sync


if TYPE_CHECKING:
    from torchpyimpl.distributed.backends.pyccl._buffers import Workspace


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


def _workspace() -> Workspace:
    ws = dist.get_backend_impl().workspace()
    assert ws is not None
    return ws


def _copy(dst: int, src: int, nbytes: int) -> None:
    stream = torch.cuda.current_stream().cuda_stream
    (err,) = cuda_driver.cuMemcpyDtoDAsync(dst, src, nbytes, stream)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS, err


def _barrier(ws: Workspace, timeout_ns: int = 10**10) -> None:
    rank, size = dist.get_rank(), dist.get_world_size()
    _sync.barrier(
        ws.counters.data_ptr(),
        ws.mc_pad,
        ws.pad,
        ws.abort_flag.data_ptr(),
        rank,
        size,
        torch.cuda.current_device(),
        torch.cuda.current_stream().cuda_stream,
        timeout_ns,
    )


def _check_barrier_orders_writes(rank: int, n: int) -> None:
    ws = _workspace()
    mine = torch.empty(1, dtype=torch.int32, device="cuda")
    seen = torch.empty(n, dtype=torch.int32, device="cuda")
    for i in range(1, 9):
        if rank == i % n:
            torch.cuda._sleep(20_000_000)
        mine.fill_(i * n + rank)
        _copy(ws.data, mine.data_ptr(), 4)
        _barrier(ws)
        for peer in range(n):
            _copy(seen[peer].data_ptr(), ws.peer_data(peer), 4)
        _barrier(ws)
        expected = torch.arange(n, dtype=torch.int32, device="cuda") + i * n
        assert torch.equal(seen, expected), (i, seen.tolist())


@dist_worker(backend="pyccl")
def _barrier_orders_writes(rank: int, n: int) -> None:
    _check_barrier_orders_writes(rank, n)


@dist_worker(backend="pyccl")
def _without_tvm_ffi(rank: int, n: int) -> None:
    _launch._TVM_FFI = False
    _sync._barrier.cache_clear()
    _check_barrier_orders_writes(rank, n)


@dist_worker(backend="pyccl")
def _abort_releases_barrier(rank: int, n: int) -> None:
    ws = _workspace()
    if rank != 0:
        _barrier(ws, timeout_ns=0)
        time.sleep(0.5)
        done = torch.cuda.Event()
        done.record()
        assert not done.query()
        ws.abort()
        done.synchronize()
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()


@dist_worker(backend="pyccl")
def _skip_barrier(rank: int, n: int) -> None:
    ws = _workspace()
    if rank == 0:
        return
    _barrier(ws, timeout_ns=2 * 10**9)
    torch.cuda.synchronize()


def test_barrier_orders_writes() -> None:
    ws = world_size()
    mp.spawn(_barrier_orders_writes, args=(ws, store_path()), nprocs=ws)


def test_barrier_without_tvm_ffi() -> None:
    ws = world_size()
    mp.spawn(_without_tvm_ffi, args=(ws, store_path()), nprocs=ws)


def test_abort_releases_barrier() -> None:
    ws = world_size()
    mp.spawn(_abort_releases_barrier, args=(ws, store_path()), nprocs=ws)


def test_barrier_traps_after_timeout() -> None:
    ws = world_size()
    with pytest.raises(mp.ProcessRaisedException, match="CUDA error"):
        mp.spawn(_skip_barrier, args=(ws, store_path()), nprocs=ws)
