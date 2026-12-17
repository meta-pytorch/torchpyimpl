# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random

import pytest
import torch
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl.test_ll_kernel import (
    _check,
    _check_abort_releases,
    _input,
    _run,
    _TOL,
    _workspace,
)

from torchpyimpl.distributed.backends.pyccl.kernels.allreduce import one_shot_all_reduce
from torchpyimpl.distributed.backends.pyccl.kernels.ht import two_shot_all_reduce
from torchpyimpl.distributed.backends.pyccl.kernels.ll import ll_all_reduce


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


@dist_worker(backend="pyccl")
def _sums(rank: int, n: int, dtype: torch.dtype) -> None:
    per_vec = 16 // dtype.itemsize
    chunk = _workspace().nbytes // dtype.itemsize
    sizes = [per_vec, (4 * n + 3) * per_vec, 1 << 18, 2 * chunk + 5 * per_vec]
    for seed, numel in enumerate(sizes):
        inp = _input(rank, numel, dtype, seed).cuda()
        out = torch.empty_like(inp)
        _run(two_shot_all_reduce, inp, out)
        _run(two_shot_all_reduce, inp, inp)
        _check(out, n, seed)
        _check(inp, n, seed)


@dist_worker(backend="pyccl")
def _back_to_back(rank: int, n: int) -> None:
    numel = 1 << 18
    inputs = [_input(rank, numel, torch.float32, seed).cuda() for seed in range(4)]
    sums = [
        sum(_input(r, numel, torch.float32, seed) for r in range(n)).cuda()
        for seed in range(4)
    ]
    rng = random.Random(0)
    outs = []
    for i in range(500):
        k = numel if rng.random() < 0.5 else rng.randint(1, numel // 4) * 4
        out = torch.empty(k, device="cuda")
        kernel = rng.choice([two_shot_all_reduce] * 4 + [one_shot_all_reduce])
        if k <= 4096 and rng.random() < 0.5:
            kernel = ll_all_reduce
        _run(kernel, inputs[i % 4][:k], out)
        outs.append(out)
    wrong = [
        i
        for i, t in enumerate(outs)
        if not torch.allclose(t, sums[i % 4][: t.numel()], atol=1e-4)
    ]
    assert not wrong, wrong


@dist_worker(backend="pyccl")
def _abort_releases_two_shot(rank: int, n: int) -> None:
    _check_abort_releases(rank, two_shot_all_reduce, 1 << 16)


@pytest.mark.parametrize("dtype", list(_TOL), ids=str)
def test_two_shot_sums(dtype: torch.dtype) -> None:
    ws = world_size()
    mp.spawn(_sums, args=(ws, store_path(), dtype), nprocs=ws)


def test_two_shot_back_to_back() -> None:
    ws = world_size()
    mp.spawn(_back_to_back, args=(ws, store_path()), nprocs=ws)


def test_abort_releases_two_shot() -> None:
    ws = world_size()
    mp.spawn(_abort_releases_two_shot, args=(ws, store_path()), nprocs=ws)
