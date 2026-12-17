# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import driver as cuda_driver

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed.backends.pyccl import _buffers
from torchpyimpl.distributed.backends.pyccl._buffers import PAD_ROWS
from torchpyimpl.distributed.symmetric_memory import _symm_mem


if TYPE_CHECKING:
    from torchpyimpl.distributed import PyCCLBackend


pytestmark = pytest.mark.multi_gpu


def _copy(dst: int, src: int, nbytes: int) -> None:
    stream = torch.cuda.current_stream().cuda_stream
    (err,) = cuda_driver.cuMemcpyDtoDAsync(dst, src, nbytes, stream)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS, err


def _check_addresses(backend: PyCCLBackend, n: int) -> None:
    ws = backend.workspace()
    assert ws is not None
    assert ws is backend.workspace()
    assert type(_symm_mem.allocator_for(ws.pad)).__name__ == "CUDAIPCAllocator"
    assert ws.pad and ws.mc_pad and ws.data and ws.mc_data
    assert ws.data - ws.pad == ws.mc_data - ws.mc_pad
    assert ws.ll == ws.data + ws.nbytes and ws.mc_ll == ws.mc_data + ws.nbytes
    assert (ws.data - ws.pad) % 4096 == 0
    pad = torch.ones(PAD_ROWS * n, dtype=torch.int32, device="cuda")
    _copy(pad.data_ptr(), ws.pad, pad.numel() * 4)
    assert torch.all(pad == 0)
    peers = [ws.peer_data(r) for r in range(n)]
    assert all(peers) and len(set(peers)) == n
    assert ws.abort_flag.is_pinned() and ws.abort_flag.item() == 0


@dist_worker(backend="pyccl")
def _addresses(rank: int, n: int) -> None:
    _check_addresses(dist.get_backend_impl(), n)


@dist_worker(backend="pynccl")
def _no_multicast(rank: int, n: int) -> None:
    _buffers.cu_device_supports_multicast = lambda _device: False  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="share no multicast memory"):
        dist.new_group(backend="pyccl")


@dist_worker(backend="pyccl")
def _after_a_gloo_group(rank: int, n: int) -> None:
    gloo = dist.new_group(backend="gloo")
    _check_addresses(dist.get_backend_impl(), n)
    dist.destroy_process_group(gloo)


@dist_worker(backend="pyccl")
def _failed_allocation(rank: int, n: int) -> None:
    def fail(*args: object) -> None:
        raise torch.OutOfMemoryError("injected")

    if rank == 0:
        _buffers.Workspace.__init__ = fail  # type: ignore[method-assign]
        with pytest.raises(torch.OutOfMemoryError, match="injected"):
            dist.new_group(backend="pyccl")
    else:
        with pytest.raises(RuntimeError, match="a peer rank could not allocate"):
            dist.new_group(backend="pyccl")
    assert dist.get_backend_impl().workspace() is not None


@dist_worker(backend="pyccl")
def _failed_multicast_query(rank: int, n: int) -> None:
    def fail(*args: object) -> bool:
        raise RuntimeError("injected query failure")

    if rank == 0:
        _buffers.cu_device_supports_multicast = fail  # type: ignore[assignment]
        with pytest.raises(RuntimeError, match="injected query failure"):
            dist.new_group(backend="pyccl")
    else:
        with pytest.raises(RuntimeError, match="a peer rank could not allocate"):
            dist.new_group(backend="pyccl")


@dist_worker(backend="pyccl")
def _workspace_released(rank: int, n: int) -> None:
    for _ in range(3):
        pg = dist.new_group(backend="pyccl")
        ws = dist.get_backend_impl(pg).workspace()
        assert ws is not None
        rec, _ = _symm_mem.find_covering(ws.pad)
        assert rec is not None and len(rec.per_comm) == 1
        dist.destroy_process_group(pg)
        assert rec.per_comm == {} and rec.handles == {}


@dist_worker(backend="pyccl")
def _created_with_the_group(rank: int, n: int) -> None:
    pg = dist.new_group(backend="pyccl")
    ws = dist.get_backend_impl(pg).workspace()
    assert ws is not None and ws.multicast
    dist.destroy_process_group(pg)


@pytest.mark.multicast
def test_workspace_addresses() -> None:
    ws = world_size()
    mp.spawn(_addresses, args=(ws, store_path()), nprocs=ws)


def test_no_multicast_raises() -> None:
    ws = world_size()
    mp.spawn(_no_multicast, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_created_with_the_group() -> None:
    ws = world_size()
    mp.spawn(_created_with_the_group, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_workspace_after_a_gloo_group() -> None:
    ws = world_size()
    mp.spawn(_after_a_gloo_group, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_failed_allocation_raises_on_every_rank() -> None:
    ws = world_size()
    mp.spawn(_failed_allocation, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_failed_multicast_query_raises_on_every_rank() -> None:
    ws = world_size()
    mp.spawn(_failed_multicast_query, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_shutdown_releases_the_workspace() -> None:
    ws = world_size()
    mp.spawn(_workspace_released, args=(ws, store_path()), nprocs=ws)
