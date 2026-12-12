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
from tests.distributed.backends.nvls.test_allreduce import _kernel_calls

from torchpyimpl.distributed import symmetric_memory as symm_mem


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


def _ranks_sum(ws: int, i: int) -> float:
    return float(sum(r + i for r in range(ws)))


@dist_worker(backend="nvls")
def _compile_in_capture(rank: int, ws: int) -> None:
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t)
    inp = torch.full((1024,), float(rank), device="cuda")
    out = torch.empty(ws * 1024, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with _kernel_calls() as calls, torch.cuda.graph(graph):
        dist.all_gather_into_tensor(out, inp)
    graph.replay()
    want = torch.arange(ws, device="cuda").repeat_interleave(1024).float()
    assert torch.equal(out, want)
    assert calls == ["ll_all_gather"]


@dist_worker(backend="nvls")
def _first_op_in_capture(rank: int, ws: int) -> None:
    t = torch.zeros(1024, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.all_reduce(t)
    assert dist.get_backend_impl()._workspace_state == "unset"
    eager = torch.ones(1024, device="cuda")
    dist.all_reduce(eager)
    for i in range(2):
        t.fill_(rank + i)
        graph.replay()
        assert torch.all(t == _ranks_sum(ws, i))


@dist_worker(backend="nvls")
def _replays(rank: int, ws: int) -> None:
    torch.ones(1, device="cuda")
    dist.all_reduce(torch.ones(4, device="cuda"))
    small = torch.empty(1024, device="cuda")
    large = torch.empty(1 << 18, device="cuda")
    sym = symm_mem.empty(1 << 19, device="cuda")
    symm_mem.rendezvous(sym, dist.group.WORLD)
    shard, gathered = (
        torch.empty(1024, device="cuda"),
        torch.empty(ws * 1024, device="cuda"),
    )
    rs_in, rs_out = (
        torch.empty(ws * 4096, device="cuda"),
        torch.empty(4096, device="cuda"),
    )
    idx = torch.arange(ws * 4096, device="cuda") % 7

    def fill(i: int) -> None:
        for t in (small, large, sym):
            t.fill_(rank + i)
        shard.fill_(10 * rank + i)
        rs_in.copy_(idx + rank + i)

    fill(0)
    graph = torch.cuda.CUDAGraph()
    with _kernel_calls() as calls, torch.cuda.graph(graph):
        for t in (small, large, sym):
            dist.all_reduce(t)
        dist.all_gather_into_tensor(gathered, shard)
        dist.reduce_scatter_tensor(rs_out, rs_in)
    assert sorted(calls) == sorted(
        [
            "ll_all_reduce",
            "two_shot_all_reduce",
            "two_shot_all_reduce_symmetric",
            "ll_all_gather",
            "reduce_scatter",
        ]
    )
    results = []
    for i in range(5):
        fill(i)
        graph.replay()
        results.append([t.clone() for t in (small, large, sym, gathered, rs_out)])
    torch.cuda.synchronize()
    mine = idx[rank * 4096 : (rank + 1) * 4096]
    for i, (s, l, y, g, r) in enumerate(results):
        for t in (s, l, y):
            assert torch.all(t == _ranks_sum(ws, i)), i
        want = (10 * torch.arange(ws, device="cuda") + i).repeat_interleave(1024)
        assert torch.equal(g, want.float()), i
        assert torch.equal(r, (ws * mine + _ranks_sum(ws, i)).float()), i


def test_kernel_compiled_while_capturing() -> None:
    ws = world_size()
    mp.spawn(_compile_in_capture, args=(ws, store_path()), nprocs=ws)


def test_first_op_captured_runs_on_nccl() -> None:
    ws = world_size()
    mp.spawn(_first_op_in_capture, args=(ws, store_path()), nprocs=ws)


def test_replays_of_every_kernel() -> None:
    ws = world_size()
    mp.spawn(_replays, args=(ws, store_path()), nprocs=ws)
