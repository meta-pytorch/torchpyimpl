# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import time
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from tests.distributed.backends.pyccl.test_allreduce import _kernel_calls, _ll_bytes


if TYPE_CHECKING:
    import contextlib


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_N = 1024


def _values(rank: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1009 + rank)
    return torch.randint(-50, 50, (n,), generator=g).float().cuda()


def _place(t: torch.Tensor, misaligned: bool) -> torch.Tensor:
    base = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    out = base[1:] if misaligned else base[: t.numel()]
    out.copy_(t)
    return out


@dist_worker(backend="pyccl")
def _every_root(rank: int, ws: int, mode: str) -> None:
    odd = rank % 2 == 1

    def zeros(count: int) -> list[torch.Tensor]:
        return [_place(torch.zeros(_N, device="cuda"), odd) for _ in range(count)]

    bcasts, reds, shards, scattered = zeros(ws), zeros(ws), zeros(ws), zeros(ws)
    gathered = [zeros(ws) for _ in range(ws)]
    parts = [zeros(ws) for _ in range(ws)]
    targets = [*bcasts, *reds, *shards, *(p for ps in parts for p in ps)]
    outputs = [*bcasts, *reds, *(g for gs in gathered for g in gs), *scattered]

    def inputs(seed: int) -> list[torch.Tensor]:
        mine = [_values(rank, _N, seed + root) for root in range(ws)]
        roots = [
            _values(100 + r, _N, seed + root) for root in range(ws) for r in range(ws)
        ]
        return [*mine, *mine, *mine, *roots]

    def ops(async_op: bool) -> list[dist.Work | None]:
        works = []
        for root in range(ws):
            mine = rank == root
            works.append(dist.broadcast(bcasts[root], src=root, async_op=async_op))
            works.append(dist.reduce(reds[root], dst=root, async_op=async_op))
            outs = gathered[root] if mine else None
            works.append(dist.gather(shards[root], outs, dst=root, async_op=async_op))
            ins = parts[root] if mine else None
            works.append(
                dist.scatter(scattered[root], ins, src=root, async_op=async_op)
            )
        return works

    def check(seed: int, results: list[torch.Tensor]) -> None:
        b, r_ = results[:ws], results[ws : 2 * ws]
        g, s_ = results[2 * ws : 2 * ws + ws * ws], results[2 * ws + ws * ws :]
        for root in range(ws):
            i = seed + root
            assert torch.equal(b[root], _values(root, _N, i))
            total = sum(_values(q, _N, i) for q in range(ws))
            assert torch.equal(
                r_[root], total if rank == root else _values(rank, _N, i)
            )
            if rank == root:
                for q in range(ws):
                    assert torch.equal(g[root * ws + q], _values(q, _N, i))
            assert torch.equal(s_[root], _values(100 + rank, _N, i))

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outputs)
    assert calls == ["ll_broadcast", "ll_reduce", "ll_gather", "ll_scatter"] * ws
    if graph is not None:
        seeds = [100 * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(s) for s in seeds], targets, outputs)
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


@dist_worker(backend="pyccl")
def _all_to_all(rank: int, ws: int, mode: str) -> None:
    ins = [
        _place(torch.zeros(ws * _N, device="cuda"), m) for m in (False, rank % 2 == 1)
    ]
    outs = [
        _place(torch.zeros(ws * _N, device="cuda"), m) for m in (False, rank % 2 == 1)
    ]
    list_in = torch.zeros(ws * _N, device="cuda")
    list_outs = [torch.zeros(_N, device="cuda") for _ in range(ws)]
    targets = [*ins, list_in]

    def inputs(seed: int) -> list[torch.Tensor]:
        return [_values(rank, ws * _N, seed)] * len(targets)

    def ops(async_op: bool) -> list[dist.Work | None]:
        works = [
            dist.all_to_all_single(out, inp, async_op=async_op)
            for inp, out in zip(ins, outs, strict=True)
        ]
        chunks = list(list_in.chunk(ws))
        works.append(dist.all_to_all(list_outs, chunks, async_op=async_op))
        return works

    def check(seed: int, results: list[torch.Tensor]) -> None:
        want = torch.cat(
            [_values(r, ws * _N, seed)[rank * _N : (rank + 1) * _N] for r in range(ws)]
        )
        for out in results[: len(outs)]:
            assert torch.equal(out, want)
        assert torch.equal(torch.cat(results[len(outs) :]), want)

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, [*outs, *list_outs])
    assert calls == ["ll_all_to_all"] * 3
    if graph is not None:
        seeds = list(range(1, REPLAYS + 1))
        results = replay(
            graph, [inputs(s) for s in seeds], targets, [*outs, *list_outs]
        )
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


@dist_worker(backend="pyccl")
def _no_kernel(rank: int, ws: int) -> None:
    large = _ll_bytes() // 4 + 4
    per_rank = _ll_bytes() // (4 * ws) + 4
    no_kernel = functools.partial(
        pytest.raises, NotImplementedError, match="no NVLS kernel"
    )
    for n in (3, large):
        with no_kernel():
            dist.broadcast(_values(rank, n, 1), src=0)
    ins = [_values(r, per_rank, 2) for r in range(ws)]
    out = torch.zeros(per_rank, device="cuda")
    with no_kernel():
        dist.scatter(out, ins if rank == 0 else None, src=0)
    with no_kernel():
        dist.reduce(_values(rank, large, 5), dst=0)
    out = torch.zeros(ws * per_rank, device="cuda")
    with no_kernel():
        dist.all_to_all_single(out, _values(rank, ws * per_rank, 6))
    splits = [_N + 4 * ((rank + p) % 2) for p in range(ws)]
    out = torch.zeros(sum(splits), device="cuda")
    with no_kernel():
        dist.all_to_all_single(out, _values(rank, sum(splits), 3), splits, splits)
    with no_kernel():
        dist.send(_values(rank, _N, 4), dst=(rank + 1) % ws)
    t = _values(rank, _N, 7)
    dist.broadcast(t, src=ws - 1)
    assert torch.equal(t, _values(ws - 1, _N, 7))


@dist_worker(backend="pyccl")
def _coalesced(rank: int, ws: int) -> None:
    group = dist.new_group(backend="pyccl")
    device = torch.device("cuda")

    def batch() -> contextlib.AbstractContextManager[dist._CoalescingManager]:
        return dist._coalescing_manager(group=group, device=device, async_ops=True)

    sums = [_values(rank, _N, i) for i in (1, 2)]
    shard, gathered = _values(rank, _N, 3), torch.zeros(ws * _N, device="cuda")
    rs_in, rs_out = _values(rank, ws * _N, 4), torch.zeros(_N, device="cuda")
    bcast = _values(rank, _N, 5)
    with _kernel_calls(group) as calls:
        with batch() as cm:
            for s in sums:
                dist.all_reduce(s, group=group)
        cm.wait()
        with batch() as cm:
            dist.all_gather_into_tensor(gathered, shard, group=group)
        cm.wait()
        with batch() as cm:
            dist.reduce_scatter_tensor(rs_out, rs_in, group=group)
        cm.wait()
        with batch() as cm:
            dist.broadcast(bcast, src=0, group=group)
        cm.wait()
    for i, s in zip((1, 2), sums, strict=True):
        assert torch.equal(s, sum(_values(r, _N, i) for r in range(ws)))
    assert torch.equal(gathered, torch.cat([_values(r, _N, 3) for r in range(ws)]))
    full = sum(_values(r, ws * _N, 4) for r in range(ws))
    assert torch.equal(rs_out, full[rank * _N : (rank + 1) * _N])
    assert torch.equal(bcast, _values(0, _N, 5))
    assert calls == [
        "ll_all_reduce", "ll_all_reduce", "ll_all_gather", "ll_reduce_scatter",
        "ll_broadcast",
    ]  # fmt: skip
    dist.destroy_process_group(group)


@dist_worker(backend="pyccl")
def _list_forms(rank: int, ws: int, mode: str) -> None:
    outs = [torch.zeros(_N, device="cuda") for _ in range(ws)]
    shard = torch.zeros(_N, device="cuda")
    rs_in = torch.zeros(ws * _N, device="cuda")
    rs_out = torch.zeros(_N, device="cuda")
    targets = [shard, rs_in]

    def inputs(seed: int) -> list[torch.Tensor]:
        return [_values(rank, _N, seed), _values(rank, ws * _N, seed + 1)]

    def ops(async_op: bool) -> list[dist.Work | None]:
        parts = list(rs_in.chunk(ws))
        return [
            dist.all_gather(outs, shard, async_op=async_op),
            dist.reduce_scatter(rs_out, parts, async_op=async_op),
        ]

    def check(seed: int, results: list[torch.Tensor]) -> None:
        for r, out in enumerate(results[:ws]):
            assert torch.equal(out, _values(r, _N, seed))
        full = sum(_values(r, ws * _N, seed + 1) for r in range(ws))
        assert torch.equal(results[ws], full[rank * _N : (rank + 1) * _N])

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, [*outs, rs_out])
    assert calls == ["ll_all_gather", "ll_reduce_scatter"]
    if graph is not None:
        seeds = [10 * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(s) for s in seeds], targets, [*outs, rs_out])
        for seed, result in zip(seeds, results, strict=True):
            check(seed, result)


@dist_worker(backend="pyccl")
def _barrier(rank: int, ws: int) -> None:
    with _kernel_calls() as calls:
        dist.barrier()
        if rank == 0:
            torch.cuda._sleep(400_000_000)
        start = time.monotonic()
        dist.barrier()
        waited = time.monotonic() - start
    assert calls == ["barrier", "barrier"]
    assert waited > 0.05, waited


def _spawn(fn: object, *args: object) -> None:
    ws = world_size()
    mp.spawn(fn, args=(ws, store_path(), *args), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
def test_every_root(mode: str) -> None:
    _spawn(_every_root, mode)


@pytest.mark.parametrize("mode", MODES)
def test_all_to_all(mode: str) -> None:
    _spawn(_all_to_all, mode)


def test_raises_without_a_kernel() -> None:
    _spawn(_no_kernel)


def test_coalesced_ops() -> None:
    _spawn(_coalesced)


@pytest.mark.parametrize("mode", MODES)
def test_list_forms(mode: str) -> None:
    _spawn(_list_forms, mode)


def test_barrier_waits_for_the_device_of_peers() -> None:
    _spawn(_barrier)
