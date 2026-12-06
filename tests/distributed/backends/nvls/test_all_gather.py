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
from tests.distributed.backends.nvls.test_allreduce import _kernel_calls

from torchpyimpl.distributed.backends.nvls import _backend as nvls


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
    return nvls.ll_slot_bytes(backend.workspace(), backend.size()) // dtype.itemsize


@dist_worker(backend="nvls")
def _gathers(rank: int, ws: int, dtype: torch.dtype, async_op: bool) -> None:
    with _kernel_calls() as calls:
        per_vec = 16 // dtype.itemsize
        sizes = [per_vec, 1000 * per_vec, _slot_numel(dtype)]
        for seed, numel in enumerate(sizes):
            shard = _shard(rank, numel, dtype, seed)
            out = torch.empty(ws * numel, dtype=dtype, device="cuda")
            work = dist.all_gather_into_tensor(out, shard, async_op=async_op)
            if work is not None:
                work.wait()
            want = _gathered(ws, numel, dtype, seed)
            assert _same(out, want)
            out = torch.zeros(ws * numel, dtype=dtype, device="cuda")
            out.chunk(ws)[rank].copy_(shard)
            dist.all_gather_into_tensor(out, out.chunk(ws)[rank])
            assert _same(out, want)
    assert calls == [_LL] * 2 * len(sizes)


@dist_worker(backend="nvls")
def _falls_back(rank: int, ws: int) -> None:
    with _kernel_calls() as calls:
        too_large = _slot_numel(torch.float32) + 4
        for seed, numel in enumerate([3, too_large]):
            shard = _shard(rank, numel, torch.float32, seed)
            out = torch.empty(ws * numel, device="cuda")
            dist.all_gather_into_tensor(out, shard)
            assert _same(out, _gathered(ws, numel, torch.float32, seed))
        shard = _shard(rank, 1024, torch.float32, 7)
        out = torch.empty(ws * 1024, device="cuda")
        with dist._coalescing_manager(device=shard.device, async_ops=True) as cm:
            dist.all_gather_into_tensor(out, shard)
        cm.wait()
        assert _same(out, _gathered(ws, 1024, torch.float32, 7))
    assert calls == []


@dist_worker(backend="nvls")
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


@dist_worker(backend="nvls")
def _mixed_back_to_back(rank: int, ws: int) -> None:
    rng = random.Random(0)
    gathers, reduces = [], []
    with _kernel_calls() as calls:
        for i in range(400):
            numel = rng.randint(1, _slot_numel(torch.float32) // (4 * ws)) * 4
            if rng.random() < 0.5:
                shard = _shard(rank, numel, torch.float32, i)
                out = torch.empty(ws * numel, device="cuda")
                dist.all_gather_into_tensor(out, shard)
                gathers.append((i, out))
            else:
                t = torch.full((numel,), float(rank + i), device="cuda")
                dist.all_reduce(t)
                reduces.append((i, t))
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


@pytest.mark.parametrize("async_op", [False, True], ids=["sync", "async"])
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
def test_all_gather(dtype: torch.dtype, async_op: bool) -> None:
    ws = world_size()
    mp.spawn(_gathers, args=(ws, store_path(), dtype, async_op), nprocs=ws)


def test_falls_back_to_nccl() -> None:
    ws = world_size()
    mp.spawn(_falls_back, args=(ws, store_path()), nprocs=ws)


def test_alignment_differs_across_ranks() -> None:
    ws = world_size()
    mp.spawn(_alignment_differs, args=(ws, store_path()), nprocs=ws)


def test_mixed_with_all_reduce() -> None:
    ws = world_size()
    mp.spawn(_mixed_back_to_back, args=(ws, store_path()), nprocs=ws)
