# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import driver as cuda_driver

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed import NVLSOptions
from torchpyimpl.distributed.backends.nvls import _backend as nvls, _buffers
from torchpyimpl.distributed.backends.nvls._buffers import PAD_ROWS
from torchpyimpl.distributed.symmetric_memory import _symm_mem


pytestmark = pytest.mark.multi_gpu


def _copy(dst: int, src: int, nbytes: int) -> None:
    stream = torch.cuda.current_stream().cuda_stream
    (err,) = cuda_driver.cuMemcpyDtoDAsync(dst, src, nbytes, stream)
    assert err == cuda_driver.CUresult.CUDA_SUCCESS, err


_OWNERS = {"cuda": "CUDAIPCAllocator", "nccl": "NCCLAllocator"}


def _check_addresses(backend: nvls.NVLSBackend, n: int) -> None:
    ws = backend.workspace()
    assert ws is not None
    assert ws is backend.workspace()
    assert type(_symm_mem.allocator_for(ws.pad)).__name__ == _OWNERS[backend.provider]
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


@dist_worker(backend="nvls")
def _addresses(rank: int, n: int) -> None:
    backend = dist.get_backend_impl()
    assert backend.provider == "cuda"
    _check_addresses(backend, n)


@dist_worker(backend="nvls")
def _provider_addresses(rank: int, n: int, provider: str) -> None:
    pg = dist.new_group(backend="nvls", pg_options=NVLSOptions(provider=provider))
    backend = dist.get_backend_impl(pg)
    assert backend.provider == provider
    _check_addresses(backend, n)
    assert _symm_mem.get_active_backend() == "CUDA"
    dist.destroy_process_group(pg)


@dist_worker(backend="nvls")
def _no_multicast(rank: int, n: int) -> None:
    options = NVLSOptions(provider="nccl")
    pg = dist.new_group(backend="nvls", pg_options=options)
    assert dist.get_backend_impl(pg).workspace() is None
    assert nvls._warned_no_multicast
    t = torch.full((8,), rank + 1.0, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == n * (n + 1) / 2)
    dist.destroy_process_group(pg)


@dist_worker(backend="nvls")
def _after_a_gloo_group(rank: int, n: int) -> None:
    gloo = dist.new_group(backend="gloo")
    _check_addresses(dist.get_backend_impl(), n)
    dist.destroy_process_group(gloo)


@dist_worker(backend="nvls")
def _failed_allocation(rank: int, n: int) -> None:
    def fail(*args: object) -> None:
        raise torch.OutOfMemoryError("injected")

    if rank == 0:
        _buffers.Workspace.__init__ = fail  # type: ignore[method-assign]
        with pytest.raises(torch.OutOfMemoryError, match="injected"):
            dist.get_backend_impl().workspace()
    else:
        with pytest.raises(RuntimeError, match="a peer rank could not allocate"):
            dist.get_backend_impl().workspace()
    t = torch.full((8,), rank + 1.0, device="cuda")
    dist.all_reduce(t)
    assert torch.all(t == n * (n + 1) / 2)


@dist_worker(backend="nvls", bind_device=False, pg_options=NVLSOptions(provider="nccl"))
def _unsplit_subgroup_provider(rank: int, n: int) -> None:
    torch.cuda.set_device(rank)
    assert dist.get_backend_impl().provider == "nccl"
    pg = dist.new_group(backend="nvls")
    assert dist.get_backend_impl(pg).provider == "nccl"
    dist.destroy_process_group(pg)


@dist_worker(backend="nvls")
def _not_during_capture(rank: int, n: int) -> None:
    backend = dist.get_backend_impl()
    graph = torch.cuda.CUDAGraph()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.cuda.graph(graph, stream=side):
        assert backend.workspace() is None
    assert backend._workspace_state == "unset"
    backend.workspace()
    assert backend._workspace_state == "ready"


@pytest.mark.multicast
def test_workspace_addresses() -> None:
    ws = world_size()
    mp.spawn(_addresses, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
@pytest.mark.parametrize("provider", ["cuda", "nccl"])
def test_workspace_on_each_provider(provider: str) -> None:
    ws = world_size()
    mp.spawn(_provider_addresses, args=(ws, store_path(), provider), nprocs=ws)


def test_no_multicast_runs_as_pynccl(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "0")
    ws = world_size()
    mp.spawn(_no_multicast, args=(ws, store_path()), nprocs=ws)


def test_not_created_during_graph_capture() -> None:
    ws = world_size()
    mp.spawn(_not_during_capture, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_workspace_after_a_gloo_group() -> None:
    ws = world_size()
    mp.spawn(_after_a_gloo_group, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_failed_allocation_raises_on_every_rank() -> None:
    ws = world_size()
    mp.spawn(_failed_allocation, args=(ws, store_path()), nprocs=ws)


def test_unsplit_subgroup_gets_the_default_provider() -> None:
    ws = world_size()
    mp.spawn(_unsplit_subgroup_provider, args=(ws, store_path()), nprocs=ws)
