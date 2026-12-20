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
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from tests.distributed.symmetric_memory.test_net import _net_ready, _spec

from torchpyimpl.distributed.backends.pyccl import _backend as pyccl, _hybrid
from torchpyimpl.distributed.backends.pyccl._options import PyCCLOptions


pytestmark = [pytest.mark.multi_gpu]

_SUM_DTYPES = [torch.float32, torch.bfloat16, torch.float16, torch.int32]


def _group() -> dist.ProcessGroup:
    ranks = list(range(dist.get_world_size()))
    group = dist.new_group(ranks, backend="pyccl", pg_options=PyCCLOptions(net=_spec()))
    assert group is not None
    return group


def _input(rank: int, numel: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * seed + rank)
    if dtype.is_floating_point:
        return torch.randn(numel, generator=gen).to(dtype)
    return torch.randint(-1000, 1000, (numel,), generator=gen, dtype=dtype)


def _oracle(
    ws: int, numel: int, dtype: torch.dtype, seed: int, op: str = "sum"
) -> torch.Tensor:
    acc_type = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
    acc = _input(0, numel, dtype, seed).to(acc_type)
    for rank in range(1, ws):
        x = _input(rank, numel, dtype, seed).to(acc_type)
        acc = {
            "sum": acc + x,
            "min": torch.minimum(acc, x),
            "max": torch.maximum(acc, x),
        }[op]
    return acc.to(dtype)


def _sizes(dtype: torch.dtype) -> list[int]:
    per_vec = 16 // dtype.itemsize
    shard = _hybrid.SHARD_BYTES // dtype.itemsize
    return [
        per_vec,
        1024,
        (1 << 20) // dtype.itemsize,
        2 * shard + per_vec,
        5 * shard // 2,
        9 * shard + per_vec,
    ]


@dist_worker
def _sum_matches_oracle(rank: int, ws: int, dtype: torch.dtype, mode: str) -> None:
    group = _group()
    ts = [torch.empty(n, dtype=dtype, device="cuda") for n in _sizes(dtype)]
    for seed, t in enumerate(ts):
        t.copy_(_input(rank, t.numel(), dtype, seed))
    graph = run(
        mode, lambda a: [dist.all_reduce(t, group=group, async_op=a) for t in ts]
    )
    for seed, t in enumerate(ts):
        assert torch.equal(t.cpu(), _oracle(ws, t.numel(), dtype, seed)), (
            dtype,
            t.numel(),
        )
    if graph is not None:
        bases = [len(ts) * r for r in range(1, REPLAYS + 1)]
        sources = [
            [_input(rank, t.numel(), dtype, s).cuda() for s, t in enumerate(ts, b)]
            for b in bases
        ]
        for base, outs in zip(bases, replay(graph, sources, ts, ts), strict=True):
            for seed, t in enumerate(outs, base):
                assert torch.equal(t.cpu(), _oracle(ws, t.numel(), dtype, seed))
    dist.barrier(group=group)
    dist.destroy_process_group(group)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dtype", _SUM_DTYPES, ids=str)
def test_sum_matches_the_domain_order_oracle(dtype: torch.dtype, mode: str) -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    ws = min(torch.cuda.device_count(), 4)
    mp.spawn(_sum_matches_oracle, args=(ws, store_path(), dtype, mode), nprocs=ws)


@dist_worker
def _min_max(rank: int, ws: int) -> None:
    group = _group()
    for seed, (op, name) in enumerate(
        [(dist.ReduceOp.MIN, "min"), (dist.ReduceOp.MAX, "max")]
    ):
        numel = 3 * _hybrid.SHARD_BYTES // 4
        t = _input(rank, numel, torch.float32, seed).cuda()
        dist.all_reduce(t, op=op, group=group)
        assert torch.equal(t.cpu(), _oracle(ws, numel, torch.float32, seed, name))
    dist.destroy_process_group(group)


def test_min_and_max() -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    ws = min(torch.cuda.device_count(), 4)
    mp.spawn(_min_max, args=(ws, store_path()), nprocs=ws)


@dist_worker
def _unsupported(rank: int, ws: int) -> None:
    group = _group()
    t = torch.ones(1024, device="cuda")
    with pytest.raises(NotImplementedError, match="no NVLS kernel"):
        dist.all_reduce(t, op=dist.ReduceOp.AVG, group=group)
    with pytest.raises(NotImplementedError, match="no NVLS kernel"):
        dist.all_reduce(torch.ones(3, device="cuda"), group=group)
    out = torch.empty(ws * 1024, device="cuda")
    with pytest.raises(NotImplementedError, match="spans NVLink domains"):
        dist.all_gather_into_tensor(out, t, group=group)
    dist.all_reduce(t, group=group)
    assert torch.equal(t.cpu(), torch.full((1024,), float(ws)))
    backend = group._get_backend(torch.device("cuda"))
    assert isinstance(backend, pyccl.PyCCLBackend)
    dist.destroy_process_group(group)


def test_other_ops_raise() -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    ws = min(torch.cuda.device_count(), 4)
    mp.spawn(_unsupported, args=(ws, store_path()), nprocs=ws)
