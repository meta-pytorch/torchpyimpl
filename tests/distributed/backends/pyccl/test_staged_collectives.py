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
    _kernel_calls,
    _ll_bytes,
    _staging_bytes,
)
from tests.distributed.backends.pyccl.test_ll_collectives import _place, _values

from torchpyimpl.distributed import symmetric_memory as symm_mem


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


def _sizes(ws: int) -> list[int]:
    return [1024, _staging_bytes() // (4 * ws) + 4]


@dist_worker(backend="pyccl")
def _staged(rank: int, ws: int, mode: str) -> None:
    odd = rank % 2 == 1
    sizes = _sizes(ws)
    k = len(sizes)

    def zeros(n: int, misaligned: bool = odd) -> torch.Tensor:
        return _place(torch.zeros(n, device="cuda"), misaligned)

    shards = [zeros(n) for n in sizes]
    list_shards = [zeros(n, False) for n in sizes]
    gather_shards = [zeros(n, False) for n in sizes]
    scatter_parts = [[zeros(n, False) for _ in range(ws)] for n in sizes]
    bcasts = [zeros(ws * n) for n in sizes]
    outs = [zeros(ws * n) for n in sizes]
    lists = [[zeros(n, False) for _ in range(ws)] for n in sizes]
    gathered = [[zeros(n) for _ in range(ws)] for n in sizes]
    scattered = [zeros(n) for n in sizes]
    targets = [
        *shards, *list_shards, *gather_shards, *bcasts,
        *(p for ps in scatter_parts for p in ps),
    ]  # fmt: skip
    outputs = [
        *outs, *bcasts, *scattered,
        *(o for os in lists for o in os), *(g for gs in gathered for g in gs),
    ]  # fmt: skip

    def inputs(seed: int) -> list[torch.Tensor]:
        mine = [_values(rank, n, seed + i) for i, n in enumerate(sizes)]
        full = [_values(rank, ws * n, seed + i) for i, n in enumerate(sizes)]
        parts = [
            _values(100 + r, n, seed + i)
            for i, n in enumerate(sizes)
            for r in range(ws)
        ]
        return [*mine, *mine, *mine, *full, *parts]

    def ops(async_op: bool) -> list[dist.Work | None]:
        works = []
        for i in range(k):
            root = i % ws
            mine = rank == root
            works.append(
                dist.all_gather_into_tensor(outs[i], shards[i], async_op=async_op)
            )
            works.append(dist.all_gather(lists[i], list_shards[i], async_op=async_op))
            outs_i = gathered[i] if mine else None
            works.append(
                dist.gather(gather_shards[i], outs_i, dst=root, async_op=async_op)
            )
            works.append(dist.broadcast(bcasts[i], src=root, async_op=async_op))
            ins = scatter_parts[i] if mine else None
            works.append(dist.scatter(scattered[i], ins, src=root, async_op=async_op))
        return works

    def check(seed: int, results: list[torch.Tensor]) -> None:
        flat, bcast, scat = results[:k], results[k : 2 * k], results[2 * k : 3 * k]
        listed = results[3 * k : 3 * k + k * ws]
        gath = results[3 * k + k * ws :]
        for i, n in enumerate(sizes):
            root = i % ws
            want = torch.cat([_values(r, n, seed + i) for r in range(ws)])
            assert torch.equal(flat[i], want)
            assert torch.equal(torch.cat(listed[i * ws : (i + 1) * ws]), want)
            if rank == root:
                assert torch.equal(torch.cat(gath[i * ws : (i + 1) * ws]), want)
            assert torch.equal(bcast[i], _values(root, ws * n, seed + i))
            assert torch.equal(scat[i], _values(100 + rank, n, seed + i))

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with (
        _kernel_calls() as calls,
        _forced("all_gather", "staged"),
        _forced("gather", "staged"),
        _forced("broadcast", "staged"),
        _forced("scatter", "staged"),
    ):
        graph = run(mode, ops)
    check(0, outputs)
    names = [
        "staged_all_gather", "staged_all_gather", "staged_all_gather",
        "staged_broadcast", "staged_scatter",
    ]  # fmt: skip
    assert calls == names * k
    if graph is not None:
        seeds = [100 * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(s) for s in seeds], targets, outputs)
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


_REDUCTIONS = [
    (dist.ReduceOp.SUM, torch.float32),
    (dist.ReduceOp.AVG, torch.float32),
    (dist.ReduceOp.MAX, torch.bfloat16),
    (dist.ReduceOp.SUM, torch.int32),
]


@dist_worker(backend="pyccl")
def _reduce(rank: int, ws: int, mode: str) -> None:
    sizes = [4096, _ll_bytes() + 16, _staging_bytes() + 16]
    cases = [
        (nbytes // dtype.itemsize, op, dtype, (i * len(_REDUCTIONS) + j) % ws)
        for i, nbytes in enumerate(sizes)
        for j, (op, dtype) in enumerate(_REDUCTIONS)
    ]
    tensors = [
        _place(torch.zeros(n, dtype=dtype, device="cuda"), rank % 2 == c % 2)
        for c, (n, _, dtype, _) in enumerate(cases)
    ]

    def inputs(seed: int) -> list[torch.Tensor]:
        return [
            _values(rank, n, seed + c).to(dtype)
            for c, (n, _, dtype, _) in enumerate(cases)
        ]

    def ops(async_op: bool) -> list[dist.Work | None]:
        return [
            dist.reduce(t, dst=root, op=op, async_op=async_op)
            for t, (_, op, _, root) in zip(tensors, cases, strict=True)
        ]

    def check(seed: int, results: list[torch.Tensor]) -> None:
        for c, (n, op, dtype, root) in enumerate(cases):
            if rank != root:
                assert torch.equal(results[c], _values(rank, n, seed + c).to(dtype))
                continue
            every = torch.stack([_values(r, n, seed + c).to(dtype) for r in range(ws)])
            if op == dist.ReduceOp.MAX:
                assert torch.equal(results[c], every.amax(0))
            elif op == dist.ReduceOp.AVG:
                torch.testing.assert_close(results[c], every.sum(0) / ws)
            else:
                assert torch.equal(results[c], every.sum(0).to(dtype))

    for target, source in zip(tensors, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls, _forced("reduce", "two_shot"):
        graph = run(mode, ops)
    check(0, tensors)
    assert calls == ["two_shot_reduce"] * len(cases)
    if graph is not None:
        seeds = [100 * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(s) for s in seeds], tensors, tensors)
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


@dist_worker(backend="pyccl")
def _symmetric(rank: int, ws: int, mode: str) -> None:
    n = 1 << 16
    span = ws * n + 1024
    sym = symm_mem.empty(4 * span, device="cuda")
    symm_mem.rendezvous(sym, dist.group.WORLD)
    sym.zero_()
    views = [
        sym[: ws * n],
        sym[span + 1024 : 2 * span],
        sym[2 * span : 2 * span + ws * n],
    ]
    bcasts = [sym[3 * span + r * n : 3 * span + (r + 1) * n] for r in range(ws)]
    shards = [torch.zeros(n, device="cuda") for _ in range(2)]
    mine = views[2][rank * n : (rank + 1) * n]
    targets = [*shards, mine, *bcasts]
    outputs = [*views, *bcasts]

    def inputs(seed: int) -> list[torch.Tensor]:
        gathered = [_values(rank, n, seed)] * 3
        return [*gathered, *(_values(rank, n, seed + root) for root in range(ws))]

    def ops(async_op: bool) -> list[dist.Work | None]:
        with _forced("all_gather", "symmetric"):
            works = [
                dist.all_gather_into_tensor(view, shard, async_op=async_op)
                for view, shard in zip(views[:2], shards, strict=True)
            ]
            works.append(dist.all_gather_into_tensor(views[2], mine, async_op=async_op))
        with _forced("broadcast", "symmetric"):
            for root, t in enumerate(bcasts):
                works.append(dist.broadcast(t, src=root, async_op=async_op))
        return works

    def check(seed: int, results: list[torch.Tensor]) -> None:
        want = torch.cat([_values(r, n, seed) for r in range(ws)])
        for out in results[: len(views)]:
            assert torch.equal(out, want)
        for root, out in enumerate(results[len(views) :]):
            assert torch.equal(out, _values(root, n, seed + root))

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outputs)
    assert calls == ["symmetric_all_gather"] * 3 + ["symmetric_broadcast"] * ws
    if graph is not None:
        seeds = [100 * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(s) for s in seeds], targets, outputs)
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, ws: int) -> None:
    max_n = _staging_bytes() // (4 * ws)
    rng = random.Random(0)
    kinds = {
        "all_gather": ("all_gather", "staged"),
        "broadcast": ("broadcast", "staged"),
        "scatter": ("scatter", "staged"),
        "one_shot": ("allreduce", "one_shot"),
        "two_shot": ("allreduce", "two_shot"),
        "reduce_scatter": ("reduce_scatter", "staged"),
    }
    results = []
    for i in range(240):
        kind = rng.choice(sorted(kinds))
        n = rng.randint(1, max_n // 4) * 4
        if rank == i % ws:
            torch.cuda._sleep(200_000)
        with _forced(*kinds[kind]):
            if kind == "all_gather":
                out = torch.empty(ws * n, device="cuda")
                dist.all_gather_into_tensor(out, _values(rank, n, i))
                want = torch.cat([_values(r, n, i) for r in range(ws)])
            elif kind == "broadcast":
                out = _values(rank, n, i)
                dist.broadcast(out, src=i % ws)
                want = _values(i % ws, n, i)
            elif kind == "scatter":
                out = torch.empty(n, device="cuda")
                ins = [_values(100 + r, n, i) for r in range(ws)]
                dist.scatter(out, ins if rank == i % ws else None, src=i % ws)
                want = _values(100 + rank, n, i)
            elif kind == "reduce_scatter":
                out = torch.empty(n, device="cuda")
                dist.reduce_scatter_tensor(out, _values(rank, ws * n, i))
                full = sum(_values(r, ws * n, i) for r in range(ws))
                want = full[rank * n : (rank + 1) * n]
            else:
                out = _values(rank, n, i)
                dist.all_reduce(out)
                want = sum(_values(r, n, i) for r in range(ws))
        results.append((i, out, want))
    torch.cuda.synchronize()
    wrong = [i for i, out, want in results if not torch.equal(out, want)]
    assert not wrong, wrong


def _spawn(fn: object, *args: object) -> None:
    ws = world_size()
    mp.spawn(fn, args=(ws, store_path(), *args), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
def test_staged_ops(mode: str) -> None:
    _spawn(_staged, mode)


@pytest.mark.parametrize("mode", MODES)
def test_staged_reduce(mode: str) -> None:
    _spawn(_reduce, mode)


@pytest.mark.parametrize("mode", MODES)
def test_symmetric_ops(mode: str) -> None:
    _spawn(_symmetric, mode)


def test_back_to_back() -> None:
    _spawn(_back_to_back)
