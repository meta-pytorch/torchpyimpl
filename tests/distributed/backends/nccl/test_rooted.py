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

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, nccl_calls, world_size


pytestmark = pytest.mark.multi_gpu

_DTYPES = [torch.float32, torch.bfloat16, torch.int64, torch.bool, torch.complex64]
_N = 257
_FLOAT8 = [
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2fnuz,
]


def _value(rank: int, dtype: torch.dtype) -> torch.Tensor:
    base = torch.arange(_N, dtype=torch.float64) + 10 * rank
    if dtype == torch.bool:
        return base % 2 == rank % 2
    if dtype.is_complex:
        return torch.complex(base, -base).to(dtype)
    return base.to(dtype)


def _wait(work: dist.Work | None) -> None:
    if work is not None:
        work.wait()


@dist_worker(backend=BACKEND)
def _broadcast(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    for root in range(ws):
        t = _value(rank, dtype).cuda()
        _wait(dist.broadcast(t, src=root, async_op=async_op))
        assert torch.equal(t.cpu(), _value(root, dtype))


@dist_worker(backend=BACKEND)
def _reduce(rank: int, ws: int, op: str, async_op: bool) -> None:
    stacked = torch.stack([_value(r, torch.float32) for r in range(ws)])
    expected = {"SUM": stacked.sum(0), "MAX": stacked.amax(0), "AVG": stacked.mean(0)}[
        op
    ]
    for root in range(ws):
        t = _value(rank, torch.float32).cuda()
        _wait(
            dist.reduce(t, dst=root, op=getattr(dist.ReduceOp, op), async_op=async_op)
        )
        torch.testing.assert_close(
            t.cpu(), expected if rank == root else _value(rank, torch.float32)
        )


@dist_worker(backend=BACKEND)
def _gather(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    for root in range(ws):
        inp = _value(rank, dtype).cuda()
        outs = [torch.empty_like(inp) for _ in range(ws)] if rank == root else None
        _wait(dist.gather(inp, gather_list=outs, dst=root, async_op=async_op))
        if outs is not None:
            for r, out in enumerate(outs):
                assert torch.equal(out.cpu(), _value(r, dtype))


@dist_worker(backend=BACKEND)
def _gather_single(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    for root in range(ws):
        inp = _value(rank, dtype).cuda()
        out = torch.empty(ws, _N, dtype=dtype, device="cuda") if rank == root else None
        _wait(dist.gather_single(inp, out, dst=root, async_op=async_op))
        if out is not None:
            expected = torch.stack([_value(r, dtype) for r in range(ws)])
            assert torch.equal(out.cpu(), expected)


@dist_worker(backend=BACKEND)
def _scatter(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    for root in range(ws):
        out = torch.empty(_N, dtype=dtype, device="cuda")
        ins = [_value(r, dtype).cuda() for r in range(ws)] if rank == root else None
        _wait(dist.scatter(out, ins, src=root, async_op=async_op))
        assert torch.equal(out.cpu(), _value(rank, dtype))


@dist_worker(backend=BACKEND)
def _float8(rank: int, ws: int, dtype: torch.dtype) -> None:
    t = _value(rank, dtype).cuda()
    dist.broadcast(t, src=0)
    assert torch.equal(t.cpu().view(torch.uint8), _value(0, dtype).view(torch.uint8))
    ones = torch.ones(4, dtype=dtype, device="cuda")
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        with pytest.raises(RuntimeError, match="Unsupported Float8 type"):
            dist.reduce(ones, dst=0)
    elif torch.cuda.get_device_capability() >= (9, 0):
        dist.reduce(ones, dst=0)
        assert torch.all(ones.float() == (ws if rank == 0 else 1))


@dist_worker(backend=BACKEND)
def _rejects_bad_lists(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    t = torch.zeros(4, device="cuda")
    own, other = dist.GatherOptions(), dist.GatherOptions()
    own.rootRank, other.rootRank = rank, (rank + 1) % ws
    with pytest.raises(ValueError, match=f"expects {ws} tensors"):
        backend.gather([[t] * (ws + 1)], [t], own)
    with pytest.raises(ValueError, match="must match"):
        backend.gather([[t] * (ws - 1) + [torch.zeros(5, device="cuda")]], [t], own)
    with pytest.raises(ValueError, match="only the root"):
        backend.gather([[t] * ws], [t], other)
    with pytest.raises(ValueError, match="world_size times"):
        backend.gather_single(torch.zeros(3, device="cuda"), t, own)
    scatter = dist.ScatterOptions()
    scatter.rootRank = rank
    with pytest.raises(ValueError, match="must match"):
        backend.scatter([t], [[t.int()] * ws], scatter)


_ASYNC = pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])


@dist_worker(backend=BACKEND)
def _rooted_shapes(rank: int, ws: int) -> None:
    for root in range(ws):
        inp = torch.arange(4.0, device="cuda") + 10 * rank
        outs = [torch.empty(2, 2, device="cuda") for _ in range(ws)]
        dist.gather(inp, outs if rank == root else None, dst=root)
        if rank == root:
            for r, out in enumerate(outs):
                assert out.flatten().tolist() == (torch.arange(4.0) + 10 * r).tolist()
        out = torch.empty(4, device="cuda")
        ins = [torch.full((2, 2), float(r), device="cuda") for r in range(ws)]
        dist.scatter(out, ins if rank == root else None, src=root)
        assert out.tolist() == [float(rank)] * 4


@dist_worker(backend=BACKEND)
def _gather_single_non_root_output(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    inp = torch.full((4,), float(rank), device="cuda")
    out = torch.empty(ws * 4, device="cuda") if rank == 0 else torch.empty(0)
    opts = dist.GatherOptions()
    opts.rootRank = 0
    opts.asyncOp = True
    backend.gather_single(out, inp, opts).wait()
    if rank == 0:
        assert out.tolist() == [float(r) for r in range(ws) for _ in range(4)]


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    t = torch.ones(3, dtype=torch.int64, device="cuda")
    dist.broadcast(t, src=0)
    dist.reduce(t, dst=0)
    assert calls == ["broadcast", "reduce"]
    calls.clear()
    chunks = [torch.ones_like(t) for _ in range(ws)]
    dist.gather(t, chunks if rank == 0 else None, dst=0)
    dist.scatter(t, chunks if rank == 0 else None, src=0)
    if rank == 0:
        gather = ["send"] + ["recv"] * ws
        scatter = ["send", "recv"] + ["send"] * (ws - 1)
        assert calls == gather + scatter
    else:
        assert calls == ["send", "recv"]


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_broadcast(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_broadcast, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("op", ["SUM", "MAX", "AVG"])
def test_reduce(op: str, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_reduce, args=(ws, store_path(), op, async_op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_gather(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_gather, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_gather_single(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_gather_single, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_scatter(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_scatter, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@pytest.mark.parametrize("dtype", _FLOAT8, ids=str)
def test_float8(dtype: torch.dtype) -> None:
    ws = world_size()
    mp.spawn(_float8, args=(ws, store_path(), dtype), nprocs=ws)


def test_rejects_bad_lists() -> None:
    ws = world_size()
    mp.spawn(_rejects_bad_lists, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)


def test_rooted_shapes() -> None:
    ws = world_size()
    mp.spawn(_rooted_shapes, args=(ws, store_path()), nprocs=ws)


def test_gather_single_non_root_output() -> None:
    ws = world_size()
    mp.spawn(_gather_single_non_root_output, args=(ws, store_path()), nprocs=ws)
