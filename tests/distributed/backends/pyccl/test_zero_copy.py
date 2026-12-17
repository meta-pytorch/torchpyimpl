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
    _check,
    _expected,
    _input,
    _kernel_calls,
)

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.symmetric_memory._api import find_rendezvous


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_ZERO_COPY = "two_shot_all_reduce_symmetric"
_MIB = 1 << 20


def _symmetric(
    numel: int,
    dtype: torch.dtype = torch.float32,
    group: dist.ProcessGroup | None = None,
) -> torch.Tensor:
    t = symm_mem.empty(numel, dtype=dtype, device="cuda")
    symm_mem.rendezvous(t, group or dist.group.WORLD)
    return t


@dist_worker(backend="pyccl")
def _find_rendezvous(rank: int, ws: int) -> None:
    group = dist.group.WORLD
    whole = _symmetric(4096)
    view = whole[1024:]
    handle = find_rendezvous(view, group)
    assert handle is not None
    assert (
        handle.multicast_ptr == symm_mem.rendezvous(whole, group).multicast_ptr + 4096
    )
    assert find_rendezvous(torch.empty(4096, device="cuda"), group) is None
    assert find_rendezvous(symm_mem.empty(4096, device="cuda"), group) is None
    other = dist.new_group(backend="pyccl")
    elsewhere = symm_mem.empty(4096, device="cuda")
    symm_mem.rendezvous(elsewhere, other)
    assert find_rendezvous(elsewhere, group) is None
    dist.destroy_process_group(other)


def _check_routes(
    rank: int,
    ws: int,
    dtype: torch.dtype,
    group: dist.ProcessGroup | None = None,
    mode: str = "sync",
) -> None:
    item = dtype.itemsize
    big = _symmetric(16 * _MIB // item + 4096, dtype, group)
    cases = [(big[: 8 * _MIB // item], _ZERO_COPY)]
    cases.append((big[4096 : 4096 + _MIB // item + 16 // item], _ZERO_COPY))
    cases.append((big[:1024], "ll_all_reduce"))
    cases.append((big[1 : 1 + 8 * _MIB // item], "two_shot_all_reduce"))
    plain = symm_mem.empty(8 * _MIB // item, dtype=dtype, device="cuda")
    cases.append((plain, "two_shot_all_reduce"))
    with _kernel_calls() as calls:
        for seed, (t, kernel) in enumerate(cases):
            t.copy_(_input(rank, t.numel(), dtype, seed))
            graph = run(
                mode, lambda a, t=t: [dist.all_reduce(t, group=group, async_op=a)]
            )
            _check(t, ws, seed)
            assert calls[-1] == kernel
            if graph is None:
                continue
            seeds = [seed + 10 * r for r in range(1, REPLAYS + 1)]
            sources = [[_input(rank, t.numel(), dtype, s).cuda()] for s in seeds]
            for s, (got,) in zip(seeds, replay(graph, sources, [t], [t]), strict=True):
                _check(got, ws, s)


@dist_worker(backend="pyccl")
def _routes(rank: int, ws: int, dtype: torch.dtype, mode: str) -> None:
    _check_routes(rank, ws, dtype, mode=mode)


@dist_worker(backend="pyccl")
def _nccl_memory(rank: int, ws: int) -> None:
    symm_mem.set_backend("NCCL")
    t = symm_mem.empty(8 * _MIB // 4, device="cuda")
    with pytest.raises(RuntimeError, match="no NCCL communicator"):
        symm_mem.rendezvous(t, dist.group.WORLD)
    t.copy_(_input(rank, t.numel(), torch.float32, 0))
    with _kernel_calls() as calls:
        dist.all_reduce(t)
    _check(t, ws, 0)
    assert calls[-1] == "two_shot_all_reduce"


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, ws: int) -> None:
    numel = 4 * _MIB // 4
    sym = _symmetric(numel)
    sums = [_expected(ws, numel, torch.float32, seed).cuda() for seed in range(4)]
    inputs = [_input(rank, numel, torch.float32, seed).cuda() for seed in range(4)]
    rng = random.Random(0)
    results, staged = [], []
    with _kernel_calls() as calls:
        for i in range(300):
            k = rng.randint(1, numel // 4) * 4
            if rank == i % ws:
                torch.cuda._sleep(200_000)
            sym[:k].copy_(inputs[i % 4][:k])
            dist.all_reduce(sym[:k])
            results.append(sym[:k].clone())
            if i % 10 == 0:
                t = inputs[i % 4][:k].clone()
                dist.all_reduce(t)
                staged.append((i, t))
    torch.cuda.synchronize()
    wrong = [
        i
        for i, t in enumerate(results)
        if not torch.allclose(t, sums[i % 4][: t.numel()], atol=1e-4)
    ]
    wrong += [
        i
        for i, t in staged
        if not torch.allclose(t, sums[i % 4][: t.numel()], atol=1e-4)
    ]
    assert not wrong, wrong
    assert _ZERO_COPY in calls


def test_find_rendezvous() -> None:
    ws = world_size()
    mp.spawn(_find_rendezvous, args=(ws, store_path()), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_symmetric_inputs_run_in_place(dtype: torch.dtype, mode: str) -> None:
    ws = world_size()
    mp.spawn(_routes, args=(ws, store_path(), dtype, mode), nprocs=ws)


def test_back_to_back() -> None:
    ws = world_size()
    mp.spawn(_back_to_back, args=(ws, store_path()), nprocs=ws)


def test_nccl_memory_is_not_in_place() -> None:
    ws = world_size()
    mp.spawn(_nccl_memory, args=(ws, store_path()), nprocs=ws)
