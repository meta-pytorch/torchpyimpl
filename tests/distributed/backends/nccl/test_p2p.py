# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, nccl_calls, world_size
from torch._C import _distributed_c10d as c10d


pytestmark = pytest.mark.multi_gpu

_DTYPES = [torch.float32, torch.bfloat16, torch.int64, torch.bool, torch.complex64]


def _value(src: int, dst: int, dtype: torch.dtype, n: int = 33) -> torch.Tensor:
    base = torch.arange(n, dtype=torch.float64) + 100 * src + 10 * dst
    if dtype == torch.bool:
        return base % 2 == (src + dst) % 2
    if dtype.is_complex:
        return torch.complex(base, -base).to(dtype)
    return base.to(dtype)


@dist_worker(backend=BACKEND)
def _send_recv(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    peer = rank ^ 1
    if peer >= ws:
        return
    out = torch.empty_like(_value(peer, rank, dtype)).cuda()
    send = _value(rank, peer, dtype).cuda()
    ops = [lambda: dist.isend(send, peer), lambda: dist.irecv(out, peer)]
    for op in ops if rank % 2 == 0 else reversed(ops):
        work = op()
        if not async_op:
            work.wait()
    torch.cuda.synchronize()
    assert torch.equal(out.cpu(), _value(peer, rank, dtype))


@dist_worker(backend=BACKEND)
def _recv_does_not_block_compute(rank: int, ws: int) -> None:
    peer = rank ^ 1
    if peer >= ws:
        return
    x = torch.zeros(1024, device="cuda")
    buf = torch.zeros(1024, device="cuda")
    for delay in (0.0, 1.0):
        dist.barrier()
        if rank % 2 == 0:
            work = dist.irecv(buf, peer)
            start = time.monotonic()
            x.add_(1)
            torch.cuda.current_stream().synchronize()
            elapsed = time.monotonic() - start
            work.wait()
            torch.cuda.synchronize()
        else:
            time.sleep(delay)
            dist.send(torch.full((1024,), 7.0, device="cuda"), peer)
            torch.cuda.synchronize()
    if rank % 2 == 0:
        assert elapsed < 0.5, f"caller stream blocked {elapsed:.2f}s behind a recv"
        assert torch.all(buf == 7)


@dist_worker(backend=BACKEND)
def _alltoall(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    inputs = [_value(rank, peer, dtype).cuda() for peer in range(ws)]
    outputs = [torch.empty_like(t) for t in inputs]
    work = dist.all_to_all(outputs, inputs, async_op=async_op)
    if work is not None:
        work.wait()
    for peer, out in enumerate(outputs):
        assert torch.equal(out.cpu(), _value(peer, rank, dtype))


@dist_worker(backend=BACKEND)
def _all_to_all_single_even(rank: int, ws: int, dtype: torch.dtype) -> None:
    inp = torch.cat([_value(rank, peer, dtype) for peer in range(ws)]).cuda()
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp)
    expected = torch.cat([_value(peer, rank, dtype) for peer in range(ws)])
    assert torch.equal(out.cpu(), expected)


def _split(src: int, dst: int) -> int:
    return (src + 2 * dst) % 3


@dist_worker(backend=BACKEND)
def _all_to_all_single_uneven(rank: int, ws: int, async_op: bool) -> None:
    width = 3

    def rows(src: int, dst: int) -> torch.Tensor:
        return _value(src, dst, torch.float32, _split(src, dst) * width).view(-1, width)

    inp = torch.cat([rows(rank, peer) for peer in range(ws)]).cuda()
    expected = torch.cat([rows(peer, rank) for peer in range(ws)])
    out = torch.empty_like(expected).cuda()
    work = dist.all_to_all_single(
        out,
        inp,
        output_split_sizes=[_split(peer, rank) for peer in range(ws)],
        input_split_sizes=[_split(rank, peer) for peer in range(ws)],
        async_op=async_op,
    )
    if work is not None:
        work.wait()
    assert torch.equal(out.cpu(), expected)


@dist_worker(backend=BACKEND)
def _all_to_all_single_empty(rank: int, ws: int) -> None:
    empty = torch.empty(0, device="cuda")
    dist.all_to_all_single(empty, torch.empty(0, device="cuda"))


@dist_worker(backend=BACKEND)
def _rejects_bad_splits(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    opts = c10d.AllToAllOptions()
    t = torch.zeros(2 * ws, device="cuda")
    with pytest.raises(RuntimeError, match="summing to"):
        backend.all_to_all_single(t, t, [2] * ws, [1] * ws, opts)
    with pytest.raises(RuntimeError, match="non-negative"):
        backend.all_to_all_single(t, t, [2] * ws, [-1] + [3] + [2] * (ws - 2), opts)
    with pytest.raises(RuntimeError, match="does not divide equally"):
        backend.all_to_all_single(t[:-1], t[:-1], [], [], opts)
    rows = torch.zeros(ws + 1, 2, device="cuda")
    with pytest.raises(RuntimeError, match="does not divide equally"):
        backend.all_to_all_single(rows, rows, [], [], opts)
    with pytest.raises(ValueError, match=f"expects {ws} inputs"):
        backend.alltoall([t], [t], opts)


_ASYNC = pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    t = torch.ones(3 * ws, dtype=torch.int64, device="cuda")
    if rank == 0:
        dist.send(t, 1)
    elif rank == 1:
        dist.recv(t, 0)
    assert calls == {0: ["send"], 1: ["recv"]}.get(rank, [])
    calls.clear()
    dist.all_to_all_single(torch.empty_like(t), t)
    assert calls == ["alltoall"]
    calls.clear()
    dist.all_to_all_single(torch.empty_like(t), t, [3] * ws, [3] * ws)
    dist.all_to_all(list(torch.empty_like(t).chunk(ws)), list(t.chunk(ws)))
    assert calls == ["send", "recv"] * (2 * ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_send_recv(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_send_recv, args=(ws, store_path(), dtype, async_op), nprocs=ws)


def test_recv_does_not_block_compute() -> None:
    ws = world_size()
    mp.spawn(_recv_does_not_block_compute, args=(ws, store_path()), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_alltoall(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_alltoall, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_all_to_all_single_even(dtype: torch.dtype) -> None:
    ws = world_size()
    mp.spawn(_all_to_all_single_even, args=(ws, store_path(), dtype), nprocs=ws)


@_ASYNC
def test_all_to_all_single_uneven(async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_all_to_all_single_uneven, args=(ws, store_path(), async_op), nprocs=ws)


def test_all_to_all_single_empty() -> None:
    ws = world_size()
    mp.spawn(_all_to_all_single_empty, args=(ws, store_path()), nprocs=ws)


def test_rejects_bad_splits() -> None:
    ws = world_size()
    mp.spawn(_rejects_bad_splits, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)
