# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta
from importlib.metadata import entry_points

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, world_size

from torchpyimpl.distributed import NCCLBackend, NCCLOptions
from torchpyimpl.distributed.backends import register_backends
from torchpyimpl.distributed.symmetric_memory._comm import get_group_info


pytestmark = pytest.mark.multi_gpu


@dist_worker(backend=BACKEND)
def _default_backend(rank: int, ws: int) -> None:
    device = torch.device("cuda", rank)
    backend = dist.get_backend_impl()
    assert isinstance(backend, NCCLBackend)
    assert dist.get_backend() == "pynccl"
    assert backend.getBackendName() == "pynccl"
    assert backend.device == device
    assert (backend.rank(), backend.size()) == (rank, ws)
    assert (backend.comm.rank, backend.comm.nranks) == (rank, ws)
    assert backend.comm.device.device_id == rank
    assert backend.comm_ptr != 0
    assert isinstance(backend.options, NCCLOptions)
    timeout = dist.distributed_c10d._get_default_timeout("pynccl")
    assert backend.options._timeout == timeout
    assert f"comm=0x{backend.comm_ptr:x}" in repr(backend)
    info = get_group_info(dist.group.WORLD, device)
    assert info.comm_ptr == backend.comm_ptr
    assert info.timeout_ms == timeout.total_seconds() * 1000


@dist_worker(backend=BACKEND)
def _new_group_options(rank: int, ws: int) -> None:
    config = nccl.NCCLConfig(blocking=False)
    opts = NCCLOptions(config, is_high_priority_stream=True)
    pg = dist.new_group(
        backend="pynccl", pg_options=opts, timeout=timedelta(seconds=30)
    )
    backend = dist.get_backend_impl(pg)
    assert isinstance(backend, NCCLBackend)
    assert backend.comm_ptr not in (0, dist.get_backend_impl().comm_ptr)
    assert backend.options is not opts
    assert backend.options.config is config
    assert backend.options.is_high_priority_stream
    assert backend.options._timeout == timedelta(seconds=30)
    assert backend.options.global_ranks_in_group == list(range(ws))
    assert opts.global_ranks_in_group == []
    dist.destroy_process_group(pg)
    assert backend.comm_ptr == 0


@dist_worker(backend=BACKEND)
def _process_group_nccl_options(rank: int, ws: int) -> None:
    opts = dist.ProcessGroupNCCL.Options(is_high_priority_stream=True)
    opts.config.blocking = 0
    opts.config.max_ctas = 8
    pg = dist.new_group(backend="pynccl", pg_options=opts)
    backend = dist.get_backend_impl(pg)
    assert backend.options.is_high_priority_stream
    assert backend.options.config == nccl.NCCLConfig(blocking=False, max_ctas=8)
    assert backend.comm_ptr != 0
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _subgroup(rank: int, ws: int) -> None:
    pg = dist.new_group(ranks=[0], backend="pynccl")
    if rank != 0:
        assert pg == dist.GroupMember.NON_GROUP_MEMBER
        return
    backend = dist.get_backend_impl(pg)
    assert backend.comm.nranks == 1 and backend.size() == 1
    assert backend.options.global_ranks_in_group == [0]
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _bad_pg_options(rank: int, ws: int) -> None:
    dist.new_group(backend="pynccl", pg_options=object())  # pyrefly: ignore


@dist_worker(backend=BACKEND, bind_device=False)
def _unbound_device(rank: int, ws: int) -> None:
    device = torch.device("cuda", rank)
    assert dist.get_backend_impl().device == device
    assert dist.group.WORLD.bound_device_id == device


def test_register_is_idempotent() -> None:
    register_backends()
    register_backends()
    assert "pynccl" in dist.Backend.backend_list
    names = {ep.name for ep in entry_points(group="torch.distributed.backends")}
    assert "pynccl" in names


def test_default_backend() -> None:
    ws = world_size()
    mp.spawn(_default_backend, args=(ws, store_path()), nprocs=ws)


def test_new_group_copies_options() -> None:
    ws = world_size()
    mp.spawn(_new_group_options, args=(ws, store_path()), nprocs=ws)


def test_accepts_process_group_nccl_options() -> None:
    ws = world_size()
    mp.spawn(_process_group_nccl_options, args=(ws, store_path()), nprocs=ws)


def test_subgroup() -> None:
    ws = world_size()
    mp.spawn(_subgroup, args=(ws, store_path()), nprocs=ws)


def test_rejects_foreign_pg_options() -> None:
    ws = world_size()
    with pytest.raises(
        mp.ProcessRaisedException, match="pg_options must be NCCLOptions"
    ):
        mp.spawn(_bad_pg_options, args=(ws, store_path()), nprocs=ws)


def test_device_from_local_rank() -> None:
    ws = world_size()
    mp.spawn(_unbound_device, args=(ws, store_path()), nprocs=ws)
