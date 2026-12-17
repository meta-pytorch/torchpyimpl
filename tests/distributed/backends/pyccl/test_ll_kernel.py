# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
import time
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed.backends.pyccl.kernels._reduce import sum_reduction
from torchpyimpl.distributed.backends.pyccl.kernels.allreduce import one_shot_all_reduce
from torchpyimpl.distributed.backends.pyccl.kernels.ll import (
    ll_all_reduce,
    ll_slot_bytes,
)


if TYPE_CHECKING:
    from collections.abc import Callable

    from torchpyimpl.distributed.backends.pyccl._buffers import Workspace


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_TOL = {torch.float32: 1e-5, torch.bfloat16: 1e-2, torch.float16: 1e-3}


def _workspace() -> Workspace:
    ws = dist.get_backend_impl().workspace()
    assert ws is not None
    return ws


def _input(rank: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1000 + rank)
    return torch.randn(numel, generator=g).to(dtype)


def _check(t: torch.Tensor, n: int, seed: int) -> None:
    total = sum(_input(r, t.numel(), t.dtype, seed).float() for r in range(n))
    tol = _TOL[t.dtype] * n
    torch.testing.assert_close(t.cpu(), total.to(t.dtype), rtol=tol, atol=tol)


def _run(
    kernel: Callable[..., None],
    inp: torch.Tensor,
    out: torch.Tensor,
    timeout_ns: int = 10**10,
) -> None:
    kernel(
        inp.data_ptr(),
        out.data_ptr(),
        inp.numel() * inp.element_size(),
        sum_reduction(inp.dtype),
        _workspace(),
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        device=torch.cuda.current_device(),
        stream=torch.cuda.current_stream().cuda_stream,
        timeout_ns=timeout_ns,
    )


@dist_worker(backend="pyccl")
def _sums(rank: int, n: int, dtype: torch.dtype) -> None:
    per_vec = 16 // dtype.itemsize
    max_numel = ll_slot_bytes(_workspace(), n) // dtype.itemsize
    for seed, numel in enumerate([per_vec, 1000 * per_vec, 1 << 14, max_numel]):
        inp = _input(rank, numel, dtype, seed).cuda()
        out = torch.empty_like(inp)
        _run(ll_all_reduce, inp, out)
        _run(ll_all_reduce, inp, inp)
        _check(out, n, seed)
        _check(inp, n, seed)


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, n: int) -> None:
    numel = ll_slot_bytes(_workspace(), n) // 4
    inputs = [_input(rank, numel, torch.float32, seed).cuda() for seed in range(4)]
    sums = [
        sum(_input(r, numel, torch.float32, seed) for r in range(n)).cuda()
        for seed in range(4)
    ]
    rng = random.Random(0)
    outs = []
    for i in range(2000):
        k = numel if rng.random() < 0.5 else rng.randint(1, numel // 4) * 4
        out = torch.empty(k, device="cuda")
        kernel = one_shot_all_reduce if i % 7 == 6 else ll_all_reduce
        _run(kernel, inputs[i % 4][:k], out)
        outs.append(out)
    wrong = [
        i
        for i, t in enumerate(outs)
        if not torch.allclose(t, sums[i % 4][: t.numel()], atol=1e-4)
    ]
    assert not wrong, wrong


def _check_abort_releases(rank: int, kernel: Callable[..., None], numel: int) -> None:
    ws = _workspace()
    if rank != 0:
        t = torch.ones(numel, device="cuda")
        _run(kernel, t, t, timeout_ns=0)
        time.sleep(0.5)
        done = torch.cuda.Event()
        done.record()
        assert not done.query()
        ws.abort()
        done.synchronize()
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()


@dist_worker(backend="pyccl")
def _abort_releases_ll(rank: int, n: int) -> None:
    _check_abort_releases(rank, ll_all_reduce, 1 << 12)


@pytest.mark.parametrize("dtype", list(_TOL), ids=str)
def test_ll_sums(dtype: torch.dtype) -> None:
    ws = world_size()
    mp.spawn(_sums, args=(ws, store_path(), dtype), nprocs=ws)


def test_ll_back_to_back() -> None:
    ws = world_size()
    mp.spawn(_back_to_back, args=(ws, store_path()), nprocs=ws)


def test_abort_releases_ll() -> None:
    ws = world_size()
    mp.spawn(_abort_releases_ll, args=(ws, store_path()), nprocs=ws)
