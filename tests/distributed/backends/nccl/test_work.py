# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from datetime import timedelta

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import (
    BACKEND,
    nccl_calls,
    py_work_overrides,
    world_size,
)

from torchpyimpl.distributed import NCCLOptions


pytestmark = pytest.mark.multi_gpu

_FLOATS = [torch.float32, torch.float16, torch.bfloat16, torch.float64]
_INTS = [torch.int32, torch.int64, torch.int8, torch.uint8]
_SLEEP_CYCLES = int(1e9)


def _input(rank: int, dtype: torch.dtype, op: str, n: int = 1000) -> torch.Tensor:
    base = torch.arange(n, dtype=torch.float64)
    if dtype == torch.bool:
        return ((base + rank) % 3 == 0).cuda()
    values = base % 2 + 1 if op == "PRODUCT" else base % 5 + rank + 1
    if dtype.is_complex:
        return (
            torch.complex(values, torch.full_like(values, rank + 1.0)).to(dtype).cuda()
        )
    return values.to(dtype).cuda()


def _expected(
    ws: int, dtype: torch.dtype, op: str, factor: float = 1.0
) -> torch.Tensor:
    wide = torch.complex128 if dtype.is_complex else torch.float64
    stacked = torch.stack([_input(r, dtype, op).cpu().to(wide) for r in range(ws)])
    if dtype == torch.bool:
        reduced = {
            "SUM": stacked.amax(0),
            "MAX": stacked.amax(0),
            "MIN": stacked.amin(0),
            "PRODUCT": stacked.prod(0),
        }[op]
    else:
        reduced = {
            "SUM": lambda: stacked.sum(0),
            "PRODUCT": lambda: stacked.prod(0),
            "MIN": lambda: stacked.amin(0),
            "MAX": lambda: stacked.amax(0),
            "AVG": lambda: stacked.mean(0),
            "PREMUL_SUM": lambda: stacked.sum(0) * factor,
        }[op]()
    return reduced.to(dtype)


@dist_worker(backend=BACKEND)
def _allreduce(rank: int, ws: int, dtype: torch.dtype, op: str) -> None:
    t = _input(rank, dtype, op)
    dist.all_reduce(t, op=getattr(dist.ReduceOp, op))
    torch.testing.assert_close(t.cpu(), _expected(ws, dtype, op))


@dist_worker(backend=BACKEND)
def _premul_sum(rank: int, ws: int, dtype: torch.dtype, tensor_factor: bool) -> None:
    factor = 0.25
    t = _input(rank, dtype, "PREMUL_SUM")
    arg = torch.tensor([factor], device="cuda") if tensor_factor else factor
    dist.all_reduce(t, op=dist._make_nccl_premul_sum(arg))
    torch.testing.assert_close(t.cpu(), _expected(ws, dtype, "PREMUL_SUM", factor))


@dist_worker(backend=BACKEND)
def _large(rank: int, ws: int) -> None:
    t = torch.full((1 << 24,), float(rank + 1), device="cuda")
    dist.all_reduce(t)
    assert torch.all(t == ws * (ws + 1) / 2)


_PASSES = (0, _SLEEP_CYCLES // 2)


@dist_worker(backend=BACKEND)
def _async_waits_for_caller_stream(rank: int, ws: int) -> None:
    t = torch.zeros(1 << 20, device="cuda")
    for cycles in _PASSES:
        torch.cuda.synchronize()
        torch.cuda._sleep(cycles)
        t.fill_(rank + 1)
        dist.all_reduce(t, async_op=True).wait()
        assert torch.all(t == ws * (ws + 1) / 2)


@dist_worker(backend=BACKEND)
def _sync_runs_on_caller_stream(rank: int, ws: int) -> None:
    side = torch.cuda.Stream()
    t = torch.zeros(1 << 20, device="cuda")
    for cycles in _PASSES:
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            torch.cuda._sleep(cycles)
            t.fill_(rank + 1)
            dist.all_reduce(t)
            out = t.clone()
        side.synchronize()
        assert torch.all(out == ws * (ws + 1) / 2)


@dist_worker(backend=BACKEND)
def _async_keeps_inputs_alive(rank: int, ws: int) -> None:
    n = 1 << 20
    for cycles in _PASSES:
        torch.cuda.synchronize()
        torch.cuda._sleep(cycles)
        t = torch.ones(n, device="cuda")
        ptr = t.data_ptr()
        dist.all_reduce(t, async_op=True)
        del t
        reused = torch.empty(n, device="cuda").data_ptr() == ptr
        torch.cuda.synchronize()
    assert not reused


@dist_worker(backend=BACKEND)
def _future(rank: int, ws: int) -> None:
    t = torch.full((8,), float(rank + 1), device="cuda")
    work = dist.all_reduce(t, async_op=True)
    (value,) = work.get_future().wait()
    expected = ws * (ws + 1) / 2
    assert torch.all(value == expected)
    doubled = work.get_future().then(lambda f: f.value()[0] * 2).wait()
    assert torch.all(doubled == 2 * expected)


@dist_worker(backend=BACKEND)
def _work_queries(rank: int, ws: int) -> None:
    t = torch.full((8,), float(rank + 1), device="cuda")
    work = dist.all_reduce(t, async_op=True)
    work.wait()
    torch.cuda.synchronize()
    assert work.is_completed()
    (result,) = work.result()
    assert result.data_ptr() == t.data_ptr()


@dist_worker(backend=BACKEND)
def _blocking_wait_timeout(rank: int, ws: int) -> None:
    dist.all_reduce(torch.ones(4, device="cuda"))
    torch.cuda._sleep(0)
    torch.cuda.synchronize()
    torch.cuda._sleep(3 * _SLEEP_CYCLES)
    work = dist.all_reduce(torch.ones(4, device="cuda"), async_op=True)
    with pytest.raises(dist.DistBackendError, match="did not complete within"):
        work.wait(timeout=timedelta(milliseconds=50))
    assert work.wait(timeout=timedelta(seconds=60))


@dist_worker(backend=BACKEND)
def _barrier(rank: int, ws: int) -> None:
    dist.barrier()
    torch.cuda._sleep(0)
    start = time.monotonic()
    torch.cuda._sleep(_SLEEP_CYCLES)
    dist.barrier()
    assert time.monotonic() - start > 0.2
    dist.barrier(async_op=True).wait()


@dist_worker(backend=BACKEND)
def _barrier_in_graph(rank: int, ws: int) -> None:
    dist.barrier()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.barrier()
        dist.barrier(async_op=True).wait()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()


@dist_worker(backend=BACKEND)
def _non_blocking_comm(rank: int, ws: int, blocking: bool | int) -> None:
    config = nccl.NCCLConfig(blocking=blocking)
    pg = dist.new_group(backend="pynccl", pg_options=NCCLOptions(config))
    assert not dist.get_backend_impl(pg)._blocking
    for async_op in (False, True, False):
        t = torch.full((1024,), float(rank + 1), device="cuda")
        work = dist.all_reduce(t, group=pg, async_op=async_op)
        if work is not None:
            work.wait()
        assert torch.all(t == ws * (ws + 1) / 2)
    dist.barrier(group=pg)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _rejects_bad_inputs(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    opts = dist.AllreduceOptions()
    t = torch.zeros(4, 4, device="cuda")
    with pytest.raises(ValueError, match="exactly one tensor"):
        backend.allreduce([t, t], opts)
    with pytest.raises(ValueError, match="contiguous"):
        backend.allreduce([t.t()], opts)
    with pytest.raises(ValueError, match="Expected tensor on"):
        backend.allreduce([torch.zeros(4)], opts)
    opts.reduceOp = dist.ReduceOp.BAND
    with pytest.raises(ValueError, match="Cannot use"):
        backend.allreduce([t], opts)


def _cases() -> list[tuple[torch.dtype, str]]:
    cases = [(d, op) for d in _FLOATS for op in ("SUM", "PRODUCT", "MIN", "MAX", "AVG")]
    cases += [(d, op) for d in _INTS for op in ("SUM", "PRODUCT", "MIN", "MAX")]
    cases += [(torch.bool, op) for op in ("SUM", "PRODUCT", "MIN", "MAX")]
    cases += [(torch.complex64, op) for op in ("SUM", "AVG")]
    return cases


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    t = torch.ones(3, dtype=torch.int64, device="cuda")
    dist.all_reduce(t)
    dist.all_reduce(t, async_op=True).wait()
    dist.barrier()
    assert calls == ["allreduce"] * 3


@pytest.mark.parametrize(("dtype", "op"), _cases(), ids=str)
def test_allreduce(dtype: torch.dtype, op: str) -> None:
    ws = world_size()
    mp.spawn(_allreduce, args=(ws, store_path(), dtype, op), nprocs=ws)


@pytest.mark.parametrize("tensor_factor", [False, True], ids=["float", "tensor"])
@pytest.mark.parametrize("dtype", [*_FLOATS, torch.complex64], ids=str)
def test_allreduce_premul_sum(dtype: torch.dtype, tensor_factor: bool) -> None:
    ws = world_size()
    mp.spawn(_premul_sum, args=(ws, store_path(), dtype, tensor_factor), nprocs=ws)


def test_allreduce_large() -> None:
    ws = world_size()
    mp.spawn(_large, args=(ws, store_path()), nprocs=ws)


def test_async_waits_for_caller_stream() -> None:
    ws = world_size()
    mp.spawn(_async_waits_for_caller_stream, args=(ws, store_path()), nprocs=ws)


def test_sync_runs_on_caller_stream() -> None:
    ws = world_size()
    mp.spawn(_sync_runs_on_caller_stream, args=(ws, store_path()), nprocs=ws)


def test_async_keeps_inputs_alive() -> None:
    ws = world_size()
    mp.spawn(_async_keeps_inputs_alive, args=(ws, store_path()), nprocs=ws)


def test_future() -> None:
    ws = world_size()
    mp.spawn(_future, args=(ws, store_path()), nprocs=ws)


@pytest.mark.skipif(not py_work_overrides(), reason="needs PyTorch #200849")
def test_work_queries() -> None:
    ws = world_size()
    mp.spawn(_work_queries, args=(ws, store_path()), nprocs=ws)


def test_blocking_wait_timeout() -> None:
    ws = world_size()
    mp.spawn(_blocking_wait_timeout, args=(ws, store_path()), nprocs=ws)


def test_barrier_in_cuda_graph() -> None:
    ws = world_size()
    mp.spawn(_barrier_in_graph, args=(ws, store_path()), nprocs=ws)


def test_barrier() -> None:
    ws = world_size()
    mp.spawn(_barrier, args=(ws, store_path()), nprocs=ws)


@pytest.mark.parametrize("blocking", [False, 0], ids=["False", "0"])
def test_non_blocking_comm(blocking: bool | int) -> None:
    ws = world_size()
    mp.spawn(_non_blocking_comm, args=(ws, store_path(), blocking), nprocs=ws)


def test_rejects_bad_inputs() -> None:
    ws = world_size()
    mp.spawn(_rejects_bad_inputs, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)
