# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed.backends.pyccl.kernels._reduce import sum_reduction
from torchpyimpl.distributed.backends.pyccl.kernels.allreduce import one_shot_all_reduce


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_TOL = {torch.float32: 1e-5, torch.bfloat16: 1e-2, torch.float16: 1e-3}


def _input(rank: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1000 + rank)
    return torch.randn(numel, generator=g).to(dtype)


def _all_reduce(inp: torch.Tensor, out: torch.Tensor) -> None:
    backend = dist.get_backend_impl()
    ws = backend.workspace()
    assert ws is not None
    one_shot_all_reduce(
        inp.data_ptr(),
        out.data_ptr(),
        inp.numel() * inp.element_size(),
        sum_reduction(inp.dtype),
        ws,
        rank=backend.rank(),
        world_size=backend.size(),
        device=backend.device.index,
        stream=torch.cuda.current_stream().cuda_stream,
        timeout_ns=10**10,
    )


@dist_worker(backend="pyccl")
def _sums(rank: int, ws: int, dtype: torch.dtype) -> None:
    per_vec = 16 // dtype.itemsize
    for seed, numel in enumerate([per_vec, 1000 * per_vec, 1 << 16, (1 << 20) // 2]):
        inp = _input(rank, numel, dtype, seed).cuda()
        out = torch.empty_like(inp)
        _all_reduce(inp, out)
        _all_reduce(inp, inp)
        total = sum(_input(r, numel, dtype, seed).float() for r in range(ws))
        want = torch.as_tensor(total).to(dtype)
        tol = _TOL[dtype] * ws
        torch.testing.assert_close(out.cpu(), want, rtol=tol, atol=tol)
        torch.testing.assert_close(inp.cpu(), want, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", list(_TOL), ids=str)
def test_one_shot_sums(dtype: torch.dtype) -> None:
    ws = world_size()
    mp.spawn(_sums, args=(ws, store_path(), dtype), nprocs=ws)
