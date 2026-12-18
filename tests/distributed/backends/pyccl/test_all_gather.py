# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import random
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from tests.distributed.backends.pyccl.test_allreduce import _kernel_calls

from torchpyimpl.distributed.backends.pyccl import _backend as pyccl


if TYPE_CHECKING:
    from collections.abc import Callable


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_LL = "ll_all_gather"


def _shard(rank: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1000 + rank)
    bits = torch.randint(0, 256, (numel * dtype.itemsize,), generator=g)
    return bits.to(torch.uint8).view(dtype).cuda()


def _gathered(ws: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    return torch.cat([_shard(r, numel, dtype, seed) for r in range(ws)])


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def _slot_numel(dtype: torch.dtype) -> int:
    backend = dist.get_backend_impl()
    return pyccl.ll_slot_bytes(backend.workspace(), backend.size()) // dtype.itemsize


@dist_worker(backend="pyccl")
def _gathers(rank: int, ws: int, dtype: torch.dtype, mode: str) -> None:
    per_vec = 16 // dtype.itemsize
    sizes = [per_vec, 1000 * per_vec, _slot_numel(dtype)]
    shards = [torch.empty(n, dtype=dtype, device="cuda") for n in sizes]
    outs = [torch.empty(ws * n, dtype=dtype, device="cuda") for n in sizes]
    owns = [torch.zeros(ws * n, dtype=dtype, device="cuda") for n in sizes]
    targets = shards + [own.chunk(ws)[rank] for own in owns]

    def inputs(base: int) -> list[torch.Tensor]:
        mine = [_shard(rank, n, dtype, s) for s, n in enumerate(sizes, base)]
        return mine + mine

    def ops(async_op: bool) -> list[dist.Work | None]:
        works = []
        for shard, out, own in zip(shards, outs, owns, strict=True):
            works.append(dist.all_gather_into_tensor(out, shard, async_op=async_op))
            mine = own.chunk(ws)[rank]
            works.append(dist.all_gather_into_tensor(own, mine, async_op=async_op))
        return works

    def check(base: int, results: list[torch.Tensor]) -> None:
        for seed, n in enumerate(sizes, base):
            want = _gathered(ws, n, dtype, seed)
            assert _same(results[seed - base], want)
            assert _same(results[seed - base + len(sizes)], want)

    for target, source in zip(targets, inputs(0), strict=True):
        target.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs + owns)
    assert calls == [_LL] * 2 * len(sizes)
    if graph is not None:
        bases = [len(sizes) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], targets, outs + owns)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


@dist_worker(backend="pyccl")
def _no_kernel(rank: int, ws: int) -> None:
    too_large = _slot_numel(torch.float32) + 4
    for seed, numel in enumerate([3, too_large]):
        shard = _shard(rank, numel, torch.float32, seed)
        out = torch.empty(ws * numel, device="cuda")
        with pytest.raises(NotImplementedError, match="no NVLS kernel"):
            dist.all_gather_into_tensor(out, shard)
    out = torch.empty(0, device="cuda")
    dist.all_gather_into_tensor(out, torch.empty(0, device="cuda"))


@dist_worker(backend="pyccl")
def _alignment_differs(rank: int, ws: int) -> None:
    with _kernel_calls() as calls:
        shard = _shard(rank, 1024, torch.float32, 3)
        out_base = torch.empty(ws * 1024 + 1, device="cuda")
        in_base = torch.empty(1025, device="cuda")
        misaligned = rank % 2 == 0
        out = out_base[1:] if misaligned else out_base[: ws * 1024]
        inp = in_base[1:] if misaligned else in_base[:1024]
        inp.copy_(shard)
        dist.all_gather_into_tensor(out, inp)
        assert _same(out, _gathered(ws, 1024, torch.float32, 3))
    assert calls == [_LL]


@dist_worker(backend="pyccl")
def _mixed_back_to_back(rank: int, ws: int, mode: str) -> None:
    rng = random.Random(0)
    gathers, reduces = [], []
    steps: list[Callable[[], object]] = []
    for i in range(400):
        numel = rng.randint(1, _slot_numel(torch.float32) // (4 * ws)) * 4
        if rng.random() < 0.5:
            shard = _shard(rank, numel, torch.float32, i)
            out = torch.empty(ws * numel, device="cuda")
            steps.append(functools.partial(dist.all_gather_into_tensor, out, shard))
            gathers.append((i, out))
        else:
            t = torch.full((numel,), float(rank + i), device="cuda")
            steps.append(functools.partial(dist.all_reduce, t))
            reduces.append((i, t))
    with _kernel_calls() as calls:
        run(mode, lambda _: [step() for step in steps])
    torch.cuda.synchronize()
    wrong = [
        i
        for i, out in gathers
        if not _same(out, _gathered(ws, out.numel() // ws, torch.float32, i))
    ]
    wrong += [
        i for i, t in reduces if not torch.all(t == sum(r + i for r in range(ws)))
    ]
    assert not wrong, wrong
    assert set(calls) == {_LL, "ll_all_reduce"}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.bfloat16,
        torch.uint8,
        torch.int64,
        torch.complex64,
        torch.float8_e4m3fn,
    ],
    ids=str,
)
def test_all_gather(dtype: torch.dtype, mode: str) -> None:
    ws = world_size()
    mp.spawn(_gathers, args=(ws, store_path(), dtype, mode), nprocs=ws)


def test_raises_without_a_kernel() -> None:
    ws = world_size()
    mp.spawn(_no_kernel, args=(ws, store_path()), nprocs=ws)


def test_alignment_differs_across_ranks() -> None:
    ws = world_size()
    mp.spawn(_alignment_differs, args=(ws, store_path()), nprocs=ws)


@pytest.mark.parametrize("mode", ["sync", "graph"])
def test_mixed_with_all_reduce(mode: str) -> None:
    ws = world_size()
    mp.spawn(_mixed_back_to_back, args=(ws, store_path(), mode), nprocs=ws)
