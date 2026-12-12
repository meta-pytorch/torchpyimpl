# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
from datetime import timedelta

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, nccl_calls, world_size

from torchpyimpl.distributed import NCCLBackend, NCCLOptions


pytestmark = pytest.mark.multi_gpu


def _pairs(ws: int) -> list[list[int]]:
    return [[r + 1, r] if r + 1 < ws else [r] for r in range(0, ws, 2)]


def _no_children_in_progress(group: dist.ProcessGroup | None = None) -> None:
    assert dist.get_backend_impl(group).comm._children_in_progress == []


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    calls = nccl_calls()
    even = [r for r in range(ws) if r % 2 == 0]
    odd = [r for r in range(ws) if r % 2]
    dist.split_group(split_ranks=[even, odd])
    dist.new_group(even, backend=BACKEND)
    assert calls == ["split", "split"]


def test_options_copy() -> None:
    opts = NCCLOptions(nccl.NCCLConfig(blocking=False), is_high_priority_stream=True)
    opts.global_ranks_in_group, opts.group_name = [2, 3], "g"
    other = copy.copy(opts)
    assert type(other) is NCCLOptions and other is not opts
    assert other.config is opts.config and other.is_high_priority_stream
    assert other.global_ranks_in_group == [2, 3] and other.group_name == "g"
    other.global_ranks_in_group.append(4)
    assert opts.global_ranks_in_group == [2, 3]


@dist_worker(backend=BACKEND)
def _split_group(rank: int, ws: int) -> None:
    parent = dist.get_backend_impl()
    parent_timeout = parent.options._timeout
    splits = _pairs(ws)
    pg = dist.split_group(split_ranks=splits, timeout=timedelta(seconds=45))
    _no_children_in_progress()
    mine = next(s for s in splits if rank in s)
    child = dist.get_backend_impl(pg)
    assert isinstance(child, NCCLBackend)
    assert (child.rank(), child.size()) == (mine.index(rank), len(mine))
    assert child.comm.nranks == len(mine) and child.device == parent.device
    assert child.options._timeout == timedelta(seconds=45)
    assert child.options.global_ranks_in_group == mine
    assert parent.options._timeout == parent_timeout
    t = torch.full((8,), float(rank), device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == sum(mine))
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _split_excludes_ranks(rank: int, ws: int) -> None:
    pg = dist.split_group(split_ranks=[[0, ws - 1]])
    _no_children_in_progress()
    if rank not in (0, ws - 1):
        assert pg is None or pg == dist.GroupMember.NON_GROUP_MEMBER
        return
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == 2)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _split_with_options(rank: int, ws: int) -> None:
    opts = NCCLOptions(nccl.NCCLConfig(blocking=False))
    pg = dist.split_group(split_ranks=_pairs(ws), pg_options=opts)
    t = torch.ones(4, device="cuda")
    for async_op in (False, True):
        work = dist.all_reduce(t, group=pg, async_op=async_op)
        if work is not None:
            work.wait()
    assert torch.all(t == dist.get_world_size(pg) ** 2)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _split_non_blocking_parent(rank: int, ws: int) -> None:
    opts = NCCLOptions(nccl.NCCLConfig(blocking=False))
    parent = dist.new_group(backend=BACKEND, pg_options=opts)
    pg = dist.split_group(parent_pg=parent, split_ranks=_pairs(ws))
    _no_children_in_progress(parent)
    for group, size in ((parent, ws), (pg, dist.get_world_size(pg))):
        t = torch.ones(4, device="cuda")
        dist.all_reduce(t, group=group)
        assert torch.all(t == size)
    dist.destroy_process_group(pg)
    dist.destroy_process_group(parent)


@dist_worker(backend=BACKEND)
def _new_group_splits(rank: int, ws: int) -> None:
    calls: list[str] = []
    split, nocolor = NCCLBackend._split_as, NCCLBackend.perform_nocolor_split
    NCCLBackend._split_as = lambda self, *a: (calls.append("split"), split(self, *a))[1]  # type: ignore[method-assign]
    NCCLBackend.perform_nocolor_split = lambda self, d: (
        calls.append("nocolor"),
        nocolor(self, d),
    )[1]  # type: ignore[method-assign]
    pg = dist.new_group(ranks=[0, 1])
    assert calls == (["split"] if rank < 2 else ["nocolor"])
    _no_children_in_progress()
    if rank < 2:
        t = torch.full((4,), rank + 1.0, device="cuda")
        dist.all_reduce(t, group=pg)
        assert torch.all(t == 3)
        dist.destroy_process_group(pg)


def test_split_group() -> None:
    ws = world_size()
    mp.spawn(_split_group, args=(ws, store_path()), nprocs=ws)


def test_split_excludes_ranks() -> None:
    ws = world_size()
    mp.spawn(_split_excludes_ranks, args=(ws, store_path()), nprocs=ws)


def test_split_with_non_blocking_options() -> None:
    ws = world_size()
    mp.spawn(_split_with_options, args=(ws, store_path()), nprocs=ws)


def test_new_group_splits_default_group() -> None:
    ws = world_size()
    mp.spawn(_new_group_splits, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)


def test_split_non_blocking_parent() -> None:
    ws = world_size()
    mp.spawn(_split_non_blocking_parent, args=(ws, store_path()), nprocs=ws)
