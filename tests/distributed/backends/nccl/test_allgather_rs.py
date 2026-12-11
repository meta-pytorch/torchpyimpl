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
from torch._C import _distributed_c10d as c10d


pytestmark = pytest.mark.multi_gpu

_DTYPES = [torch.float32, torch.bfloat16, torch.int64, torch.bool, torch.complex64]
_N = 129

_SLEEP_CYCLES = 200_000_000


def _value(rank: int, dtype: torch.dtype, n: int = _N) -> torch.Tensor:
    base = torch.arange(n, dtype=torch.float64) + 10 * rank
    if dtype == torch.bool:
        return base % 2 == rank % 2
    if dtype.is_complex:
        return torch.complex(base, -base).to(dtype)
    return base.to(dtype)


def _wait(work: dist.Work | None) -> None:
    if work is not None:
        work.wait()


@dist_worker(backend=BACKEND)
def _all_gather_single(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    out = torch.empty(ws, _N, dtype=dtype, device="cuda")
    _wait(
        dist.all_gather_into_tensor(out, _value(rank, dtype).cuda(), async_op=async_op)
    )
    assert torch.equal(out.cpu(), torch.stack([_value(r, dtype) for r in range(ws)]))


@dist_worker(backend=BACKEND)
def _allgather(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    outs = [torch.empty(_N, dtype=dtype, device="cuda") for _ in range(ws)]
    _wait(dist.all_gather(outs, _value(rank, dtype).cuda(), async_op=async_op))
    for r, out in enumerate(outs):
        assert torch.equal(out.cpu(), _value(r, dtype))


@dist_worker(backend=BACKEND)
def _allgather_channels_last(rank: int, ws: int) -> None:
    def make(r: int) -> torch.Tensor:
        t = _value(r, torch.float32, 2 * 3 * 4 * 5).view(2, 3, 4, 5)
        return t.cuda().to(memory_format=torch.channels_last)

    outs = [torch.empty_like(make(0)) for _ in range(ws)]
    dist.all_gather(outs, make(rank))
    for r, out in enumerate(outs):
        assert out.is_contiguous(memory_format=torch.channels_last)
        assert torch.equal(out, make(r))


@dist_worker(backend=BACKEND)
def _allgather_uneven(rank: int, ws: int, async_op: bool) -> None:
    outs = [torch.empty(r + 1, device="cuda") for r in range(ws)]
    inp = _value(rank, torch.float32, rank + 1).cuda()
    _wait(dist.all_gather(outs, inp, async_op=async_op))
    for r, out in enumerate(outs):
        assert torch.equal(out.cpu(), _value(r, torch.float32, r + 1))


@dist_worker(backend=BACKEND)
def _allgather_peer_device_output(rank: int, ws: int) -> None:
    other = torch.device("cuda", (rank + 1) % ws)
    outs = [torch.empty(_N, device="cuda") for _ in range(ws)]
    outs[-1] = torch.empty(_N, device=other)
    inp = _value(rank, torch.float32).cuda()
    torch.cuda.set_device(other)
    dist.all_gather(outs, inp, async_op=True).wait()
    assert torch.cuda.current_device() == other.index
    torch.cuda.synchronize(rank)
    torch.cuda.synchronize(other)
    torch.cuda.set_device(rank)
    for r, out in enumerate(outs):
        assert torch.equal(out.cpu(), _value(r, torch.float32))
    uneven = [torch.empty(r + 1, device="cuda") for r in range(ws)]
    uneven[-1] = torch.empty(ws, device=other)
    with pytest.raises(ValueError, match="uneven outputs must all be on"):
        dist.get_backend_impl().allgather(
            [uneven], [torch.empty(rank + 1, device="cuda")], c10d.AllgatherOptions()
        )


@dist_worker(backend=BACKEND)
def _allgather_peer_device_stream_order(rank: int, ws: int, async_op: bool) -> None:
    other = torch.device("cuda", (rank + 1) % ws)
    inp = _value(rank, torch.float32).cuda()
    expected = _value(ws - 1, torch.float32)
    outs = [torch.empty(_N, device="cuda") for _ in range(ws - 1)]
    for _ in range(2):
        out = torch.zeros(_N, device=other)
        with torch.cuda.device(other):
            torch.cuda._sleep(_SLEEP_CYCLES)
            out.fill_(-1.0)
        _wait(dist.all_gather([*outs, out], inp, async_op=async_op))
        torch.cuda.synchronize(other)
        assert torch.equal(out.cpu(), expected)
        out = torch.zeros(_N, device=other)
        torch.cuda._sleep(_SLEEP_CYCLES)
        _wait(dist.all_gather([*outs, out], inp, async_op=async_op))
        with torch.cuda.device(other):
            got = out.clone()
        torch.cuda.synchronize(other)
        assert torch.equal(got.cpu(), expected)
        torch.cuda.synchronize()


def _reduced(ws: int, dtype: torch.dtype, op: str, n: int) -> torch.Tensor:
    wide = torch.complex128 if dtype.is_complex else torch.float64
    stacked = torch.stack([_value(r, dtype, n).to(wide) for r in range(ws)])
    return {
        "SUM": lambda: stacked.sum(0),
        "AVG": lambda: stacked.mean(0),
        "MAX": lambda: stacked.amax(0),
        "PREMUL_SUM": lambda: stacked.sum(0) * 0.5,
    }[op]().to(dtype)


def _reduce_op(op: str) -> dist.ReduceOp:
    if op == "PREMUL_SUM":
        return dist._make_nccl_premul_sum(0.5)
    return getattr(dist.ReduceOp, op)


@dist_worker(backend=BACKEND)
def _reduce_scatter_single(rank: int, ws: int, dtype: torch.dtype, op: str) -> None:
    out = torch.empty(_N, dtype=dtype, device="cuda")
    dist.reduce_scatter_tensor(
        out, _value(rank, dtype, ws * _N).cuda(), op=_reduce_op(op)
    )
    expected = _reduced(ws, dtype, op, ws * _N)[rank * _N : (rank + 1) * _N]
    torch.testing.assert_close(out.cpu(), expected)


@dist_worker(backend=BACKEND)
def _reduce_scatter(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    full = _value(rank, dtype, ws * _N).cuda()
    out = torch.empty(_N, dtype=dtype, device="cuda")
    _wait(dist.reduce_scatter(out, list(full.chunk(ws)), async_op=async_op))
    expected = _reduced(ws, dtype, "SUM", ws * _N)[rank * _N : (rank + 1) * _N]
    torch.testing.assert_close(out.cpu(), expected)


@dist_worker(backend=BACKEND)
def _reduce_scatter_uneven(rank: int, ws: int) -> None:
    inputs = [_value(rank, torch.float32, r + 1).cuda() for r in range(ws)]
    out = torch.empty(rank + 1, device="cuda")
    dist.get_backend_impl().reduce_scatter(
        [out], [inputs], c10d.ReduceScatterOptions()
    ).wait()
    torch.testing.assert_close(out.cpu(), _reduced(ws, torch.float32, "SUM", rank + 1))


@dist_worker(backend=BACKEND)
def _empty(rank: int, ws: int) -> None:
    empty = torch.empty(0, device="cuda")
    dist.all_gather_into_tensor(empty, empty)
    dist.all_gather([torch.empty(0, device="cuda") for _ in range(ws)], empty)
    dist.reduce_scatter_tensor(empty, empty)
    dist.reduce_scatter(empty, [torch.empty(0, device="cuda") for _ in range(ws)])
    torch.cuda.synchronize()


@dist_worker(backend=BACKEND)
def _rejects_bad_sizes(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    t = torch.zeros(4, device="cuda")
    with pytest.raises(ValueError, match="world_size times input tensor size"):
        backend.all_gather_single(
            torch.zeros(4 * ws + 1, device="cuda"), t, c10d.AllgatherOptions()
        )
    with pytest.raises(TypeError, match="output tensor must have the same type"):
        backend.all_gather_single(
            torch.zeros(4 * ws, device="cuda", dtype=torch.int32),
            t,
            c10d.AllgatherOptions(),
        )
    with pytest.raises(ValueError, match="output size times world size"):
        backend.reduce_scatter_single(
            t, torch.zeros(4 * ws + 1, device="cuda"), c10d.ReduceScatterOptions()
        )
    with pytest.raises(TypeError, match="input tensor must be the same type"):
        backend.reduce_scatter_single(
            t,
            torch.zeros(4 * ws, device="cuda", dtype=torch.int32),
            c10d.ReduceScatterOptions(),
        )
    with pytest.raises(ValueError, match=f"one list of {ws} tensors"):
        backend.allgather([[t] * (ws + 1)], [t], c10d.AllgatherOptions())
    with pytest.raises(ValueError, match="this rank's entry"):
        backend.allgather(
            [[torch.zeros(5, device="cuda")] * ws], [t], c10d.AllgatherOptions()
        )


_ASYNC = pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    t = torch.ones(3, dtype=torch.int64, device="cuda")
    full = torch.ones(3 * ws, dtype=torch.int64, device="cuda")
    dist.all_gather_into_tensor(full, t)
    dist.all_gather([torch.empty_like(t) for _ in range(ws)], t)
    dist.reduce_scatter_tensor(t, full)
    dist.reduce_scatter(t, [torch.ones_like(t) for _ in range(ws)])
    assert calls == ["allgather", "allgather", "reduce_scatter", "reduce_scatter"]
    calls.clear()
    sizes = [r + 1 for r in range(ws)]
    mine = torch.ones(sizes[rank], dtype=torch.int64, device="cuda")
    dist.all_gather(
        [torch.empty(n, dtype=torch.int64, device="cuda") for n in sizes], mine
    )
    dist.reduce_scatter(
        mine, [torch.ones(n, dtype=torch.int64, device="cuda") for n in sizes]
    )
    assert calls == ["broadcast"] * ws + ["reduce"] * ws


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_all_gather_single(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_all_gather_single, args=(ws, store_path(), dtype, async_op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_allgather(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_allgather, args=(ws, store_path(), dtype, async_op), nprocs=ws)


def test_allgather_channels_last() -> None:
    ws = world_size()
    mp.spawn(_allgather_channels_last, args=(ws, store_path()), nprocs=ws)


def test_allgather_peer_device_output() -> None:
    ws = world_size()
    mp.spawn(_allgather_peer_device_output, args=(ws, store_path()), nprocs=ws)


@_ASYNC
def test_allgather_uneven(async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_allgather_uneven, args=(ws, store_path(), async_op), nprocs=ws)


@pytest.mark.parametrize("op", ["SUM", "AVG", "MAX", "PREMUL_SUM"])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.complex64], ids=str
)
def test_reduce_scatter_single(dtype: torch.dtype, op: str) -> None:
    ws = world_size()
    if dtype.is_complex and op == "MAX":
        pytest.skip("MAX is undefined for complex")
    mp.spawn(_reduce_scatter_single, args=(ws, store_path(), dtype, op), nprocs=ws)


@_ASYNC
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.int64, torch.complex64], ids=str
)
def test_reduce_scatter(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_reduce_scatter, args=(ws, store_path(), dtype, async_op), nprocs=ws)


def test_reduce_scatter_uneven() -> None:
    ws = world_size()
    mp.spawn(_reduce_scatter_uneven, args=(ws, store_path()), nprocs=ws)


def test_rejects_bad_sizes() -> None:
    ws = world_size()
    mp.spawn(_rejects_bad_sizes, args=(ws, store_path()), nprocs=ws)


def test_empty_tensors() -> None:
    ws = world_size()
    mp.spawn(_empty, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)


@_ASYNC
def test_allgather_peer_device_stream_order(async_op: bool) -> None:
    ws = world_size()
    mp.spawn(
        _allgather_peer_device_stream_order,
        args=(ws, store_path(), async_op),
        nprocs=ws,
    )
