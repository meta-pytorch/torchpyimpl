# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from tests.distributed.backends.pyccl.test_allreduce import (
    _forced,
    _input,
    _kernel_calls,
    _ll_bytes,
    _TOL,
)

from torchpyimpl.distributed import symmetric_memory as symm_mem


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_RS = "reduce_scatter"
_LL_RS = "ll_reduce_scatter"


def _check(out: torch.Tensor, rank: int, ws: int, seed: int) -> None:
    n = out.numel()
    total = sum(_input(r, ws * n, out.dtype, seed).float() for r in range(ws))
    want = torch.as_tensor(total[rank * n : (rank + 1) * n]).to(out.dtype)
    tol = _TOL.get(out.dtype, 1e-5) * ws
    torch.testing.assert_close(out.cpu(), want, rtol=tol, atol=tol)


def _staged_numel(dtype: torch.dtype) -> int:
    backend = dist.get_backend_impl()
    numel = backend.workspace().nbytes // (backend.size() * dtype.itemsize)
    return numel - numel % (16 // dtype.itemsize)


@dist_worker(backend="pyccl")
def _sums(rank: int, ws: int, dtype: torch.dtype, mode: str, algo: str) -> None:
    per_vec = 16 // dtype.itemsize
    if algo == "ll":
        largest = _ll_bytes() // (ws * dtype.itemsize)
        sizes = [per_vec, 64 * per_vec, largest - largest % per_vec]
    else:
        sizes = [per_vec, 1000 * per_vec, _staged_numel(dtype)]
    inps = [torch.empty(ws * n, dtype=dtype, device="cuda") for n in sizes]
    outs = [torch.empty(n, dtype=dtype, device="cuda") for n in sizes]

    def inputs(base: int) -> list[torch.Tensor]:
        return [
            _input(rank, t.numel(), dtype, s).cuda() for s, t in enumerate(inps, base)
        ]

    def check(base: int, results: list[torch.Tensor]) -> None:
        for seed, out in enumerate(results, base):
            _check(out, rank, ws, seed)

    def ops(async_op: bool) -> list[dist.Work | None]:
        return [
            dist.reduce_scatter_tensor(out, inp, async_op=async_op)
            for inp, out in zip(inps, outs, strict=True)
        ]

    for inp, source in zip(inps, inputs(0), strict=True):
        inp.copy_(source)
    with _forced("reduce_scatter", algo), _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs)
    assert calls == [_LL_RS if algo == "ll" else _RS] * len(sizes)
    if graph is not None:
        bases = [len(sizes) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], inps, outs)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


@dist_worker(backend="pyccl")
def _symmetric_in_place(rank: int, ws: int, mode: str) -> None:
    n = 2 * _staged_numel(torch.float32)
    sym = symm_mem.empty(ws * n + 1024, device="cuda")
    symm_mem.rendezvous(sym, dist.group.WORLD)
    with _kernel_calls() as calls:
        for seed, inp in enumerate([sym[: ws * n], sym[1024:]]):
            inp.copy_(_input(rank, ws * n, torch.float32, seed))
            out = torch.empty(n, device="cuda")
            graph = run(
                mode,
                lambda a, inp=inp, out=out: [
                    dist.reduce_scatter_tensor(out, inp, async_op=a)
                ],
            )
            _check(out, rank, ws, seed)
            if graph is None:
                continue
            seeds = [seed + 2 * r for r in range(1, REPLAYS + 1)]
            sources = [[_input(rank, ws * n, torch.float32, s).cuda()] for s in seeds]
            for s, (got,) in zip(
                seeds, replay(graph, sources, [inp], [out]), strict=True
            ):
                _check(got, rank, ws, s)
    assert calls == [_RS, _RS]


@dist_worker(backend="pyccl")
def _no_kernel(rank: int, ws: int) -> None:
    too_large = _staged_numel(torch.float32) + 4
    cases = [
        (3, torch.float32, dist.ReduceOp.SUM),
        (too_large, torch.float32, dist.ReduceOp.SUM),
        (_ll_bytes() // (4 * ws) + 4, torch.float32, dist.ReduceOp.MAX),
    ]
    for seed, (n, dtype, op) in enumerate(cases):
        inp = _input(rank, ws * n, dtype, seed).cuda()
        out = torch.empty(n, dtype=dtype, device="cuda")
        with pytest.raises(NotImplementedError, match="no NVLS kernel"):
            dist.reduce_scatter_tensor(out, inp, op=op)
    with _kernel_calls() as calls:
        inp = _input(rank, ws * 1024, torch.float32, 9).cuda()
        out = torch.empty(1024, device="cuda")
        with dist._coalescing_manager(device=inp.device, async_ops=True) as cm:
            dist.reduce_scatter_tensor(out, inp)
        cm.wait()
        _check(out, rank, ws, 9)
    assert calls == [_LL_RS]


@dist_worker(backend="pyccl")
def _alignment_differs(rank: int, ws: int) -> None:
    n = 1024
    misaligned = rank % 2 == 0
    in_base = torch.empty(ws * n + 1, device="cuda")
    out_base = torch.empty(n + 1, device="cuda")
    inp = in_base[1:] if misaligned else in_base[: ws * n]
    out = out_base[1:] if misaligned else out_base[:n]
    inp.copy_(_input(rank, ws * n, torch.float32, 4))
    with _kernel_calls() as calls:
        for algo in ("ll", "staged"):
            out.zero_()
            with _forced("reduce_scatter", algo):
                dist.reduce_scatter_tensor(out, inp)
            _check(out, rank, ws, 4)
    assert calls == [_LL_RS, _RS]


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, ws: int) -> None:
    max_n = _staged_numel(torch.float32)
    sym = symm_mem.empty(ws * max_n, device="cuda")
    symm_mem.rendezvous(sym, dist.group.WORLD)
    rng = random.Random(0)
    results = []
    for i in range(300):
        n = rng.randint(1, max_n // 4) * 4
        if rank == i % ws:
            torch.cuda._sleep(200_000)
        out = torch.empty(n, device="cuda")
        kind = rng.choice(["staged", "symmetric", "all_reduce"])
        if kind == "all_reduce":
            out.fill_(rank + i)
            dist.all_reduce(out)
        else:
            inp = (
                sym[: ws * n]
                if kind == "symmetric"
                else torch.empty(ws * n, device="cuda")
            )
            inp.copy_(torch.arange(ws * n, device="cuda") % 97 + rank + i)
            dist.reduce_scatter_tensor(out, inp)
        results.append((i, kind, out))
    torch.cuda.synchronize()
    wrong = []
    for i, kind, out in results:
        n = out.numel()
        if kind == "all_reduce":
            want = torch.full_like(out, sum(r + i for r in range(ws)))
        else:
            idx = torch.arange(rank * n, (rank + 1) * n, device="cuda")
            want = ws * (idx % 97) + sum(r + i for r in range(ws))
        if not torch.equal(out, want.float()):
            wrong.append(i)
    assert not wrong, wrong


@pytest.mark.parametrize("algo", ["ll", "staged"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16], ids=str
)
def test_reduce_scatter(dtype: torch.dtype, mode: str, algo: str) -> None:
    ws = world_size()
    mp.spawn(_sums, args=(ws, store_path(), dtype, mode, algo), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
def test_symmetric_input_read_in_place(mode: str) -> None:
    ws = world_size()
    mp.spawn(_symmetric_in_place, args=(ws, store_path(), mode), nprocs=ws)


def test_raises_without_a_kernel() -> None:
    ws = world_size()
    mp.spawn(_no_kernel, args=(ws, store_path()), nprocs=ws)


def test_alignment_differs_across_ranks() -> None:
    ws = world_size()
    mp.spawn(_alignment_differs, args=(ws, store_path()), nprocs=ws)


def test_back_to_back() -> None:
    ws = world_size()
    mp.spawn(_back_to_back, args=(ws, store_path()), nprocs=ws)
