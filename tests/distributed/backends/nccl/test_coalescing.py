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

from tests.distributed._dist_worker import dist_worker, free_port
from tests.distributed.backends.nccl._world import BACKEND, world_size
from torch._C import _distributed_c10d as c10d
from torch._C._distributed_c10d import ErrorType


if TYPE_CHECKING:
    from collections.abc import Callable


pytestmark = pytest.mark.multi_gpu


@dist_worker(backend=BACKEND)
def _ring(rank: int, ws: int) -> None:
    n = 1 << 22
    send = torch.full((n,), float(rank), device="cuda")
    recv = torch.empty(n, device="cuda")
    ops = [
        dist.P2POp(dist.isend, send, (rank + 1) % ws),
        dist.P2POp(dist.irecv, recv, (rank - 1) % ws),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    assert torch.all(recv == (rank - 1) % ws)


@dist_worker(backend=BACKEND)
def _allgather_in_batch(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    inputs = [torch.full((4,), float(10 * i + rank), device="cuda") for i in range(3)]
    outputs = [[torch.zeros(4, device="cuda") for _ in range(ws)] for _ in inputs]
    backend.start_coalescing()
    for outs, inp in zip(outputs, inputs):
        backend.allgather([outs], [inp], c10d.AllgatherOptions())
    backend.end_coalescing().wait()
    for i, outs in enumerate(outputs):
        for r, out in enumerate(outs):
            assert torch.all(out == 10 * i + r), (i, r, out)


@dist_worker(backend=BACKEND)
def _reduce_scatter_in_batch(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    n = 1 << 16
    outputs = [torch.zeros(n, device="cuda") for _ in range(3)]
    inputs = [
        [
            torch.full((n,), float(100 * i + peer + rank), device="cuda")
            for peer in range(ws)
        ]
        for i in range(3)
    ]
    backend.start_coalescing()
    for out, inp in zip(outputs, inputs):
        backend.reduce_scatter([out], [inp], c10d.ReduceScatterOptions())
    backend.end_coalescing().wait()
    for i, out in enumerate(outputs):
        want = sum(100 * i + rank + src for src in range(ws))
        assert torch.all(out == want), (i, out[:4], want)


@dist_worker(backend=BACKEND)
def _coalesced_future_in_batch(rank: int, ws: int) -> None:
    pg = dist.distributed_c10d._get_default_group()
    device = torch.device("cuda", rank)
    tensors = [torch.full((4,), float(rank + i), device="cuda") for i in range(2)]
    pg._start_coalescing(device)
    fut = dist.all_reduce_coalesced(tensors, async_op=True)
    assert fut is not None
    pg._end_coalescing(device).wait()
    for i, t in enumerate(fut.wait()):
        assert torch.all(t == sum(r + i for r in range(ws)))


@dist_worker(backend=BACKEND)
def _manual_batch(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    a = torch.full((16,), rank + 1.0, device="cuda")
    b = torch.full((16,), float(rank), device="cuda")
    c = torch.full((16,), rank + 1.0, device="cuda")
    premul = c10d.AllreduceOptions()
    premul.reduceOp = dist._make_nccl_premul_sum(torch.tensor([0.5], device="cuda"))
    bcast = c10d.BroadcastOptions()
    bcast.rootRank = ws - 1

    backend.start_coalescing()
    inner = backend.allreduce([a], c10d.AllreduceOptions())
    backend.broadcast([b], bcast)
    backend.allreduce([c], premul)
    with pytest.raises(RuntimeError, match="open coalescing batch"):
        inner.wait()
    with pytest.raises(RuntimeError, match="called twice"):
        backend.start_coalescing()
    work = backend.end_coalescing()
    work.wait()
    inner.wait()
    total = ws * (ws + 1) / 2
    assert (
        torch.all(a == total) and torch.all(b == ws - 1) and torch.all(c == total / 2)
    )
    with pytest.raises(RuntimeError, match="without start_coalescing"):
        backend.end_coalescing()


def _sync_batch(rank: int, ws: int, signal: Callable[[], None] | None) -> None:
    pg = dist.distributed_c10d._get_default_group()
    t = torch.full((16,), rank + 1.0, device="cuda")
    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(current)
    current.synchronize()
    pg._start_coalescing(t.device)
    with torch.cuda.stream(side):
        dist.all_reduce(t)
    work = pg._end_coalescing(t.device)
    if signal is not None:
        completed = work.is_completed()
        signal()
        assert not completed and current.query()
    with torch.cuda.stream(side):
        seen = t.clone()
    work.wait()
    side.synchronize()
    assert torch.all(t == ws * (ws + 1) / 2) and torch.equal(seen, t)


@dist_worker(backend=BACKEND)
def _sync_ops_run_on_their_stream(rank: int, ws: int) -> None:
    store = dist.distributed_c10d._get_default_store()
    _sync_batch(rank, ws, None)
    if rank == 0:
        _sync_batch(rank, ws, lambda: store.set("sync_batch_issued", "1"))
    else:
        store.wait(["sync_batch_issued"])
        _sync_batch(rank, ws, None)


@dist_worker(backend=BACKEND)
def _failure_inside_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    bad = c10d.BroadcastOptions()
    bad.rootRank = ws
    backend.start_coalescing()
    backend.allreduce([torch.ones(4, device="cuda")], c10d.AllreduceOptions())
    with pytest.raises(dist.DistBackendError):
        backend.broadcast([torch.ones(4, device="cuda")], bad)
    assert backend.get_error() == ErrorType.COMM_ERROR
    with pytest.raises(dist.DistBackendError, match="coalescing batch"):
        dist.all_reduce(torch.ones(4, device="cuda"), group=pg)
    dist.destroy_process_group(pg)


def test_batch_isend_irecv_ring() -> None:
    ws = world_size()
    mp.spawn(_ring, args=(ws, free_port()), nprocs=ws)


def test_allgather_in_batch_copies_after_launch() -> None:
    ws = world_size()
    mp.spawn(_allgather_in_batch, args=(ws, free_port()), nprocs=ws)


def test_reduce_scatter_in_batch_keeps_its_input() -> None:
    ws = world_size()
    mp.spawn(_reduce_scatter_in_batch, args=(ws, free_port()), nprocs=ws)


def test_coalesced_future_in_batch() -> None:
    ws = world_size()
    mp.spawn(_coalesced_future_in_batch, args=(ws, free_port()), nprocs=ws)


def test_manual_batch() -> None:
    ws = world_size()
    mp.spawn(_manual_batch, args=(ws, free_port()), nprocs=ws)


def test_sync_ops_in_batch_run_on_their_stream() -> None:
    ws = world_size()
    mp.spawn(_sync_ops_run_on_their_stream, args=(ws, free_port()), nprocs=ws)


def test_failure_inside_batch_fails_comm() -> None:
    ws = world_size()
    mp.spawn(_failure_inside_batch, args=(ws, free_port()), nprocs=ws)
