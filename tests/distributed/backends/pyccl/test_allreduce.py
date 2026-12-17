# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import time
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from torch._C._distributed_c10d import ErrorType

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.pyccl import _backend as pyccl
from torchpyimpl.distributed.backends.pyccl._model import Algo, Op
from torchpyimpl.distributed.backends.pyccl.kernels.ll import ll_slot_bytes


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_DTYPES = [torch.float32, torch.bfloat16, torch.float16]
_TOL = {torch.float32: 1e-5, torch.bfloat16: 1e-2, torch.float16: 1e-3}
_KERNELS = (
    "barrier",
    "ll_all_gather",
    "ll_all_reduce",
    "ll_all_to_all",
    "ll_broadcast",
    "ll_gather",
    "ll_reduce",
    "ll_reduce_scatter",
    "ll_scatter",
    "one_shot_all_reduce",
    "reduce_scatter",
    "two_shot_all_reduce",
    "two_shot_all_reduce_symmetric",
)


@contextlib.contextmanager
def _kernel_calls(group: dist.ProcessGroup | None = None) -> Iterator[list[str]]:
    assert dist.get_backend_impl(group).workspace() is not None
    calls: list[str] = []
    real = {name: getattr(pyccl, name) for name in _KERNELS}

    def counting(name: str) -> Callable[..., None]:
        def run(*args: object, **kwargs: object) -> None:
            calls.append(name)
            real[name](*args, **kwargs)

        return run

    for name in _KERNELS:
        setattr(pyccl, name, counting(name))
    yield calls
    for name, fn in real.items():
        setattr(pyccl, name, fn)


@contextlib.contextmanager
def _forced(
    op: str, algo: str, group: dist.ProcessGroup | None = None
) -> Iterator[None]:
    forced = dist.get_backend_impl(group)._model.forced
    prev = dict(forced)
    forced[Op(op)] = Algo(algo)
    yield
    forced.clear()
    forced.update(prev)


def _staging_bytes() -> int:
    return dist.get_backend_impl().workspace().nbytes


def _ll_bytes() -> int:
    return ll_slot_bytes(dist.get_backend_impl().workspace(), dist.get_world_size())


def _input(rank: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1000 + rank)
    return torch.randn(numel, generator=g).to(dtype)


def _expected(ws: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    total = sum(_input(r, numel, dtype, seed).float() for r in range(ws))
    return torch.as_tensor(total).to(dtype)


def _check(t: torch.Tensor, ws: int, seed: int) -> None:
    tol = _TOL[t.dtype] * ws
    expected = _expected(ws, t.numel(), t.dtype, seed)
    torch.testing.assert_close(t.cpu(), expected, rtol=tol, atol=tol)


@dist_worker(backend="pyccl")
def _matches_nccl(rank: int, ws: int, dtype: torch.dtype, mode: str) -> None:
    elems_per_vec = 16 // dtype.itemsize
    sizes = [elems_per_vec, 1024, 16384 + elems_per_vec]
    sizes.append((1 << 20) // dtype.itemsize + elems_per_vec)
    sizes.append(_staging_bytes() // dtype.itemsize)
    ts = [torch.empty(numel, dtype=dtype, device="cuda") for numel in sizes]

    def inputs(base: int) -> list[torch.Tensor]:
        return [
            _input(rank, t.numel(), dtype, s).cuda() for s, t in enumerate(ts, base)
        ]

    for t, source in zip(ts, inputs(0), strict=True):
        t.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, lambda a: [dist.all_reduce(t, async_op=a) for t in ts])
    for seed, t in enumerate(ts):
        _check(t, ws, seed)
    assert len(calls) == len(sizes)
    if graph is not None:
        bases = [len(ts) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], ts, ts)
        for base, outs in zip(bases, results, strict=True):
            for seed, t in enumerate(outs, base):
                _check(t, ws, seed)


@dist_worker(backend="pyccl")
def _no_kernel(rank: int, ws: int) -> None:
    for seed, (numel, dtype, op) in enumerate(
        [
            (3, torch.float32, dist.ReduceOp.SUM),
            (_ll_bytes() // 4 + 4, torch.float32, dist.ReduceOp.MAX),
        ]
    ):
        t = _input(rank, numel, dtype, seed).cuda()
        with pytest.raises(NotImplementedError, match="no NVLS kernel"):
            dist.all_reduce(t, op=op)
    with _kernel_calls() as calls:
        t = _input(rank, 1024, torch.float32, 10).cuda()
        with dist._coalescing_manager(device=t.device, async_ops=True) as cm:
            dist.all_reduce(t)
        cm.wait()
        _check(t, ws, 10)
        t = _input(rank, _staging_bytes() // 4 + 4, torch.float32, 7).cuda()
        dist.all_reduce(t)
        _check(t, ws, 7)
    assert calls == ["ll_all_reduce", "two_shot_all_reduce"]


@dist_worker(backend="pyccl")
def _alignment_differs(rank: int, ws: int) -> None:
    with _kernel_calls() as calls:
        base = _input(rank, 1025, torch.float32, 9).cuda()
        t = base[1:] if rank % 2 == 0 else base[1:].clone()
        dist.all_reduce(t)
        want = sum(_input(r, 1025, torch.float32, 9)[1:] for r in range(ws))
        torch.testing.assert_close(t.cpu(), want, rtol=1e-5, atol=1e-5 * ws)
    assert len(calls) == 1


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, ws: int) -> None:
    side = torch.cuda.Stream()
    with _kernel_calls() as calls:
        tensors = []
        for i in range(60):
            numel = [4, 4096, 32768, 1 << 18][i % 4]
            t = _input(rank, numel, torch.float32, 100 + i).cuda()
            with torch.cuda.stream(side if i % 2 else torch.cuda.current_stream()):
                work = dist.all_reduce(t, async_op=i % 4 == 0)
            if work is not None:
                work.wait()
            tensors.append((t, 100 + i))
        torch.cuda.synchronize()
        for t, seed in tensors:
            _check(t, ws, seed)
    assert len(calls) == 60


@dist_worker(backend="pyccl")
def _captured(rank: int, ws: int) -> None:
    with _kernel_calls() as calls:
        t = _input(rank, 1024, torch.float32, 20).cuda()
        dist.all_reduce(t)
        _check(t, ws, 20)
        static = torch.zeros(1024, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            dist.all_reduce(static)
        for seed in (21, 22):
            static.copy_(_input(rank, 1024, torch.float32, seed))
            graph.replay()
            _check(static, ws, seed)
    assert len(calls) == 2


@dist_worker(backend="pyccl")
def _shutdown_during_replay(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pyccl")
    static = torch.zeros(1024, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(50):
            dist.all_reduce(static, group=pg)
    a = torch.randn(4096, 4096, device="cuda")
    for _ in range(8):
        a @ a
    graph.replay()
    dist.destroy_process_group(pg)
    torch.cuda.synchronize()
    assert torch.all(static == 0)


@dist_worker(backend="pyccl")
def _slow_reader(rank: int, ws: int) -> None:
    numel = (1 << 20) // 4
    side = torch.cuda.Stream()
    a = torch.randn(4096, 4096, device="cuda")
    with _kernel_calls():
        for rnd in range(3):
            if rank == 1:
                with torch.cuda.stream(side):
                    for _ in range(4):
                        a @ a
            tensors = [
                _input(rank, numel, torch.float32, 1000 * rnd + i).cuda()
                for i in range(40)
            ]
            for t in tensors:
                dist.all_reduce(t)
            torch.cuda.synchronize()
            for i, t in enumerate(tensors):
                _check(t, ws, 1000 * rnd + i)


@dist_worker(backend="pyccl")
def _hung_kernel(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pyccl", timeout=timedelta(seconds=2))
    backend = dist.get_backend_impl(pg)
    assert backend.workspace() is not None
    t = torch.ones(1024, device="cuda")
    if rank == 0:
        with _kernel_calls(pg) as calls:
            work = dist.all_reduce(t, group=pg, async_op=True)
        assert calls == ["ll_all_reduce"]
        deadline = time.monotonic() + 30
        while backend.get_error() == ErrorType.SUCCESS:
            assert time.monotonic() < deadline, "watchdog did not abort"
            time.sleep(0.05)
        torch.cuda.synchronize()
        with pytest.raises(dist.DistBackendError, match="did not complete within"):
            work.wait()
    else:
        backend.abort()
    dist.all_reduce(torch.ones(4, device="cuda"))
    dist.destroy_process_group(pg)


@dist_worker(backend="pyccl")
def _model_picks(rank: int, ws: int) -> None:
    numel = 1 << 14
    expected = {
        "ll": ["ll_all_reduce"],
        "one_shot": ["one_shot_all_reduce"],
        "two_shot": ["two_shot_all_reduce"],
    }
    for seed, (algo, kernels) in enumerate(expected.items()):
        with _forced("allreduce", algo), _kernel_calls() as calls:
            t = _input(rank, numel, torch.float32, seed).cuda()
            dist.all_reduce(t)
            _check(t, ws, seed)
        assert calls == kernels, algo
    with _forced("allreduce", "two_shot_symmetric"), _kernel_calls() as calls:
        t = _input(rank, numel, torch.float32, 9).cuda()
        dist.all_reduce(t)
        _check(t, ws, 9)
    assert calls == ["ll_all_reduce"]


@dist_worker(backend="pyccl")
def _scaled_not_in_place(rank: int, ws: int) -> None:
    world = dist.group.WORLD
    assert world is not None
    t = symm_mem.empty(1 << 16, dtype=torch.float16, device="cuda")
    symm_mem.rendezvous(t, world)
    t.fill_(30000.0)
    with _forced("allreduce", "two_shot_symmetric"), _kernel_calls() as calls:
        dist.all_reduce(t, op=dist.ReduceOp.AVG)
    assert "two_shot_all_reduce_symmetric" not in calls
    assert torch.all(t == 30000.0)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_matches_nccl(dtype: torch.dtype, mode: str) -> None:
    ws = world_size()
    mp.spawn(_matches_nccl, args=(ws, store_path(), dtype, mode), nprocs=ws)


def test_raises_without_a_kernel() -> None:
    ws = world_size()
    mp.spawn(_no_kernel, args=(ws, store_path()), nprocs=ws)


def test_alignment_differs_across_ranks() -> None:
    ws = world_size()
    mp.spawn(_alignment_differs, args=(ws, store_path()), nprocs=ws)


def test_model_picks_the_kernel() -> None:
    ws = world_size()
    mp.spawn(_model_picks, args=(ws, store_path()), nprocs=ws)


def test_scaled_reductions_do_not_run_in_place() -> None:
    ws = world_size()
    mp.spawn(_scaled_not_in_place, args=(ws, store_path()), nprocs=ws)


def test_back_to_back() -> None:
    ws = world_size()
    mp.spawn(_back_to_back, args=(ws, store_path()), nprocs=ws)


def test_graph_capture_after_eager_op() -> None:
    ws = world_size()
    mp.spawn(_captured, args=(ws, store_path()), nprocs=ws)


def test_shutdown_waits_for_a_graph_replay() -> None:
    ws = world_size()
    mp.spawn(_shutdown_during_replay, args=(ws, store_path()), nprocs=ws)


def test_slow_reader() -> None:
    ws = world_size()
    mp.spawn(_slow_reader, args=(ws, store_path()), nprocs=ws)


def test_hung_kernel_is_released_by_the_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "2")
    ws = world_size()
    mp.spawn(_hung_kernel, args=(ws, store_path()), nprocs=ws)
