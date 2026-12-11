# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import (
    BACKEND,
    held_elsewhere,
    nccl_calls,
    world_size,
)
from torch._C import _distributed_c10d as c10d


pytestmark = pytest.mark.multi_gpu


@dist_worker(backend=BACKEND)
def _manager_fast_paths(rank: int, ws: int) -> None:
    device = torch.device("cuda", rank)
    a, b = torch.full((7,), rank + 1.0, device=device), torch.ones(5, device=device)
    with dist._coalescing_manager(device=device, async_ops=True) as cm:
        dist.all_reduce(a)
        dist.all_reduce(b)
    cm.wait()
    assert torch.all(a == ws * (ws + 1) / 2) and torch.all(b == ws)

    shards = [torch.full((3,), float(rank + i), device=device) for i in range(2)]
    fulls = [torch.empty(3 * ws, device=device) for _ in range(2)]
    with dist._coalescing_manager(device=device):
        for full, shard in zip(fulls, shards):
            dist.all_gather_into_tensor(full, shard)
    for i, full in enumerate(fulls):
        assert torch.equal(full.view(ws, 3)[:, 0].cpu(), torch.arange(ws) + float(i))

    outs = [torch.empty(3, device=device) for _ in range(2)]
    with dist._coalescing_manager(device=device):
        for out in outs:
            dist.reduce_scatter_tensor(out, torch.ones(3 * ws, device=device))
    assert all(torch.all(out == ws) for out in outs)


@dist_worker(backend=BACKEND)
def _all_reduce_coalesced(rank: int, ws: int) -> None:
    ts = [torch.full((n,), rank + 1.0, device="cuda") for n in (1, 8, 1000)]
    dist.all_reduce_coalesced(ts)
    assert all(torch.all(t == ws * (ws + 1) / 2) for t in ts)


@dist_worker(backend=BACKEND)
def _allgather_coalesced(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    inputs = [torch.full((4,), float(10 * i + rank), device="cuda") for i in range(3)]
    outputs = [[torch.zeros(4, device="cuda") for _ in range(ws)] for _ in inputs]
    backend.allgather_coalesced(outputs, inputs, c10d.AllgatherOptions()).wait()
    for i, outs in enumerate(outputs):
        for r, out in enumerate(outs):
            assert torch.all(out == 10 * i + r), (i, r, out)


@dist_worker(backend=BACKEND)
def _all_reduce_coalesced_sync_stream(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    comm = backend._comm
    streams: list[int] = []

    class _Spy:
        def __getattr__(self, name: str) -> Any:
            return getattr(comm, name)

        def allreduce(self, *args: Any, **kwargs: Any) -> None:
            streams.append(kwargs["stream"])
            comm.allreduce(*args, **kwargs)

    backend._comm = _Spy()
    ts = [torch.full((8,), rank + 1.0, device="cuda") for _ in range(2)]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    opts = c10d.AllreduceCoalescedOptions()
    opts.asyncOp = False
    with torch.cuda.stream(side):
        backend.allreduce_coalesced(ts, opts).wait()
    side.synchronize()
    backend._comm = comm
    assert streams == [side.cuda_stream] * 2
    assert all(torch.all(t == ws * (ws + 1) / 2) for t in ts)


@dist_worker(backend=BACKEND)
def _empty_coalesced_in_batch(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    t = torch.ones(4, device="cuda")
    backend.start_coalescing()
    empty = backend.allreduce_coalesced([], c10d.AllreduceCoalescedOptions())
    backend.allreduce([t], c10d.AllreduceOptions())
    backend.end_coalescing().wait()
    empty.wait()
    assert empty.result() == [] and torch.all(t == ws)


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    ts = [torch.ones(3, dtype=torch.int64, device="cuda") for _ in range(2)]
    dist.all_reduce_coalesced(ts)
    with dist._coalescing_manager():
        for t in ts:
            dist.all_gather_into_tensor(
                torch.empty(3 * ws, dtype=torch.int64, device="cuda"), t
            )
    with dist._coalescing_manager():
        for t in ts:
            dist.reduce_scatter_tensor(
                t, torch.ones(3 * ws, dtype=torch.int64, device="cuda")
            )
    assert calls == ["allreduce"] * 2 + ["allgather"] * 2 + ["reduce_scatter"] * 2


@dist_worker(backend=BACKEND)
def _invalid_coalesced_call_ends_its_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    inputs = [torch.full((4,), float(rank), device="cuda") for _ in range(2)]
    outputs = [
        [torch.zeros(4, device="cuda") for _ in range(ws)],
        [torch.zeros(4, device="cuda")],
    ]
    with pytest.raises(ValueError, match="expects one list"):
        backend.allgather_coalesced(outputs, inputs, c10d.AllgatherOptions())
    assert backend._batch is None and not held_elsewhere(backend._comm_lock)
    torch.cuda.synchronize()
    assert all(torch.all(out == r) for r, out in enumerate(outputs[0]))
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


def test_coalescing_manager_fast_paths() -> None:
    ws = world_size()
    mp.spawn(_manager_fast_paths, args=(ws, store_path()), nprocs=ws)


def test_all_reduce_coalesced() -> None:
    ws = world_size()
    mp.spawn(_all_reduce_coalesced, args=(ws, store_path()), nprocs=ws)


def test_allgather_coalesced_copies_after_launch() -> None:
    ws = world_size()
    mp.spawn(_allgather_coalesced, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)


def test_all_reduce_coalesced_sync_runs_on_the_caller_stream() -> None:
    ws = world_size()
    mp.spawn(_all_reduce_coalesced_sync_stream, args=(ws, store_path()), nprocs=ws)


def test_empty_coalesced_in_batch() -> None:
    ws = world_size()
    mp.spawn(_empty_coalesced_in_batch, args=(ws, store_path()), nprocs=ws)


def test_invalid_coalesced_call_ends_its_batch() -> None:
    ws = world_size()
    mp.spawn(_invalid_coalesced_call_ends_its_batch, args=(ws, store_path()), nprocs=ws)
