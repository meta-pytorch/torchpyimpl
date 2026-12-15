# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import TYPE_CHECKING

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nccl.bindings.nccl import NCCLError, Result

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, held_elsewhere, world_size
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


def _ring_ok(pg: dist.ProcessGroup, ws: int) -> None:
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)


@dist_worker(backend=BACKEND)
def _caller_error_inside_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    bad = c10d.BroadcastOptions()
    bad.rootRank = ws
    backend.start_coalescing()
    first = backend.allreduce([torch.ones(4, device="cuda")], c10d.AllreduceOptions())
    fut = first.get_future()
    backend.broadcast([torch.ones(4, device="cuda")], bad)
    assert not fut.done()
    with pytest.raises(dist.DistBackendError, match="broadcast failed in a coalescing"):
        backend.end_coalescing()
    assert fut.done()
    with pytest.raises(dist.DistBackendError, match="coalescing batch"):
        fut.wait()
    assert backend.get_error() == ErrorType.SUCCESS
    _ring_ok(pg, ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _nccl_error_inside_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)

    def fail(*args: object, **kwargs: object) -> None:
        raise NCCLError(Result.InternalError)

    backend.start_coalescing()
    first = backend.allreduce([torch.ones(4, device="cuda")], c10d.AllreduceOptions())
    backend._comm.broadcast = fail
    backend.broadcast([torch.ones(4, device="cuda")], c10d.BroadcastOptions())
    with pytest.raises(dist.DistBackendError, match="broadcast failed in a coalescing"):
        backend.end_coalescing()
    with pytest.raises(dist.DistBackendError, match="coalescing batch"):
        first.wait()
    assert backend.get_error() == ErrorType.COMM_ERROR
    with pytest.raises(dist.DistBackendError, match="coalescing batch"):
        dist.all_reduce(torch.ones(4, device="cuda"), group=pg)
    backend.start_coalescing()
    with pytest.raises(dist.DistBackendError, match="coalescing batch"):
        backend.end_coalescing()
    assert backend._batch is None and not held_elsewhere(backend._comm_lock)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _empty_batch_watches_only_launched_work(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    watched: list[object] = []
    watch = backend._watch.add

    def add(*args: object) -> None:
        watched.append(args[3])
        watch(*args)

    backend._watch.add = add
    backend.start_coalescing()
    backend.end_coalescing().wait()
    assert watched == ["coalesced[]"]
    backend.start_coalescing()
    bad = torch.ones(4, dtype=torch.int16, device="cuda")
    backend.allreduce([bad], c10d.AllreduceOptions())
    with pytest.raises(RuntimeError, match="Unsupported tensor data type for NCCL"):
        backend.end_coalescing()
    assert watched == ["coalesced[]"]
    _ring_ok(pg, ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _rejected_dtype_in_manual_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    good = torch.ones(4, device="cuda")
    opts = c10d.AllreduceOptions()
    backend.start_coalescing()
    first = backend.allreduce([good], opts)
    backend.allreduce([torch.ones(4, dtype=torch.int16, device="cuda")], opts)
    later = backend.allreduce([torch.ones(4, device="cuda")], opts)
    with pytest.raises(RuntimeError, match="Unsupported tensor data type for NCCL"):
        backend.end_coalescing()
    torch.cuda.synchronize()
    assert torch.all(good == ws)
    for work in (first, later):
        with pytest.raises(RuntimeError, match="Unsupported tensor data type"):
            work.wait()
    assert backend._batch is None and not held_elsewhere(backend._comm_lock)
    assert backend.get_error() == ErrorType.SUCCESS
    _ring_ok(pg, ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _rejected_dtype_in_batch_isend_irecv(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    out = torch.empty(4, dtype=torch.int16, device="cuda")
    send = torch.ones(4, dtype=torch.int16, device="cuda")
    ops = [
        dist.P2POp(dist.isend, send, (rank + 1) % ws, group=pg),
        dist.P2POp(dist.irecv, out, (rank - 1) % ws, group=pg),
    ]
    with pytest.raises(RuntimeError, match="Unsupported tensor data type for NCCL"):
        dist.batch_isend_irecv(ops)
    assert pg not in dist.distributed_c10d._world.pg_coalesce_state
    assert dist.get_backend_impl(pg).get_error() == ErrorType.SUCCESS
    _ring_ok(pg, ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _rejected_dtype_in_coalescing_manager(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    bad = torch.ones(4, dtype=torch.int16, device="cuda")

    def run() -> None:
        with dist._coalescing_manager(group=pg, device=bad.device):
            dist.all_reduce(bad, group=pg)

    with pytest.raises(RuntimeError, match="Unsupported tensor data type for NCCL"):
        run()
    assert pg not in dist.distributed_c10d._world.pg_coalesce_state
    _ring_ok(pg, ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _failed_end_fails_pending_futures(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)

    def fail(timeout: timedelta) -> None:
        raise dist.DistBackendError("injected")

    backend._wait_ready = fail  # pyrefly: ignore [missing-attribute]
    backend.start_coalescing()
    first = backend.allreduce([torch.ones(4, device="cuda")], c10d.AllreduceOptions())
    fut = first.get_future()
    with pytest.raises(dist.DistBackendError, match="injected"):
        backend.end_coalescing()
    assert fut.done() and first.is_completed()
    with pytest.raises(dist.DistBackendError, match="injected"):
        fut.wait()
    with pytest.raises(dist.DistBackendError, match="injected"):
        first.wait()
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _per_op_timeout_reaches_the_wait(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    wait = backend._wait_ready
    timeouts: list[timedelta] = []

    def record(timeout: timedelta) -> None:
        timeouts.append(timeout)
        wait(timeout)

    backend._wait_ready = record  # pyrefly: ignore [missing-attribute]
    t = torch.ones(4, device="cuda")
    opts = c10d.AllreduceOptions()
    opts.timeout = timedelta(seconds=7)
    backend.allreduce([t], opts).wait()
    backend.allreduce([t], c10d.AllreduceOptions()).wait()
    assert timeouts == [timedelta(seconds=7), backend.options._timeout]
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _failed_group_start_leaves_no_batch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    group_start = nccl.group_start

    def fail() -> None:
        raise RuntimeError("injected")

    nccl.group_start = fail
    with pytest.raises(RuntimeError, match="injected"):
        backend.start_coalescing()
    nccl.group_start = group_start
    assert backend._batch is None and not held_elsewhere(backend._comm_lock)
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _open_batch_holds_off_abort(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    backend.start_coalescing()
    backend.allreduce([t], c10d.AllreduceOptions())
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(backend._try_abort_comm).result()
        assert backend.comm_ptr != 0
        aborted = pool.submit(backend.abort)
        time.sleep(0.2)
        assert not aborted.done() and backend.comm_ptr != 0
        backend.end_coalescing()
        aborted.result()
    assert backend.comm_ptr == 0
    dist.destroy_process_group(pg)


def test_batch_isend_irecv_ring() -> None:
    ws = world_size()
    mp.spawn(_ring, args=(ws, store_path()), nprocs=ws)


def test_allgather_in_batch_copies_after_launch() -> None:
    ws = world_size()
    mp.spawn(_allgather_in_batch, args=(ws, store_path()), nprocs=ws)


def test_reduce_scatter_in_batch_keeps_its_input() -> None:
    ws = world_size()
    mp.spawn(_reduce_scatter_in_batch, args=(ws, store_path()), nprocs=ws)


def test_coalesced_future_in_batch() -> None:
    ws = world_size()
    mp.spawn(_coalesced_future_in_batch, args=(ws, store_path()), nprocs=ws)


def test_manual_batch() -> None:
    ws = world_size()
    mp.spawn(_manual_batch, args=(ws, store_path()), nprocs=ws)


def test_sync_ops_in_batch_run_on_their_stream() -> None:
    ws = world_size()
    mp.spawn(_sync_ops_run_on_their_stream, args=(ws, store_path()), nprocs=ws)


def test_caller_error_inside_batch_raises_at_the_end() -> None:
    ws = world_size()
    mp.spawn(_caller_error_inside_batch, args=(ws, store_path()), nprocs=ws)


def test_nccl_error_inside_batch_fails_comm() -> None:
    ws = world_size()
    mp.spawn(_nccl_error_inside_batch, args=(ws, store_path()), nprocs=ws)


def test_empty_batch_watches_only_launched_work() -> None:
    ws = world_size()
    mp.spawn(
        _empty_batch_watches_only_launched_work, args=(ws, store_path()), nprocs=ws
    )


@pytest.mark.parametrize(
    "worker",
    [
        _rejected_dtype_in_manual_batch,
        _rejected_dtype_in_batch_isend_irecv,
        _rejected_dtype_in_coalescing_manager,
    ],
    ids=lambda w: w.__name__.removeprefix("_rejected_dtype_in_"),
)
def test_rejected_dtype_in_batch_keeps_the_group(worker: Callable[..., None]) -> None:
    ws = world_size()
    mp.spawn(worker, args=(ws, store_path()), nprocs=ws)


def test_failed_end_fails_pending_futures() -> None:
    ws = world_size()
    mp.spawn(_failed_end_fails_pending_futures, args=(ws, store_path()), nprocs=ws)


def test_per_op_timeout_reaches_the_wait() -> None:
    ws = world_size()
    mp.spawn(_per_op_timeout_reaches_the_wait, args=(ws, store_path()), nprocs=ws)


def test_failed_group_start_leaves_no_batch() -> None:
    ws = world_size()
    mp.spawn(_failed_group_start_leaves_no_batch, args=(ws, store_path()), nprocs=ws)


def test_open_batch_holds_off_abort() -> None:
    ws = world_size()
    mp.spawn(_open_batch_holds_off_abort, args=(ws, store_path()), nprocs=ws)
