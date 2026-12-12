# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed import NCCLBackend, NVLSBackend, NVLSOptions
from torchpyimpl.distributed.backends import register_backends


if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.multi_gpu


@dist_worker(backend="nvls")
def _default_backend(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    assert isinstance(backend, NVLSBackend)
    assert dist.get_backend() == "nvls"
    assert backend.getBackendName() == "nvls"
    t = torch.full((8,), rank + 1.0, device="cuda")
    dist.all_reduce(t)
    assert torch.all(t == ws * (ws + 1) / 2)


@dist_worker(backend="nvls")
def _subgroups_keep_the_class(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="nvls")
    assert isinstance(dist.get_backend_impl(pg), NVLSBackend)
    t = torch.ones(8, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend="pynccl")
def _nvls_under_pynccl(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="nvls")
    assert isinstance(dist.get_backend_impl(pg), NVLSBackend)
    t = torch.ones(8, device="cuda")
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend="nvls")
def _pynccl_under_nvls(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    assert type(dist.get_backend_impl(pg)) is NCCLBackend
    dist.destroy_process_group(pg)


@dist_worker(backend="nvls")
def _provider_reaches_subgroups(rank: int, ws: int) -> None:
    assert dist.get_backend_impl().provider == "cuda"
    plain = dist.new_group(backend="nvls")
    assert dist.get_backend_impl(plain).provider == "cuda"
    options = NVLSOptions(provider="nccl")
    pg = dist.new_group(backend="nvls", pg_options=options)
    assert dist.get_backend_impl(pg).provider == "nccl"
    child = dist.split_group(pg, [list(range(ws))])
    assert child is not None
    assert dist.get_backend_impl(child).provider == "nccl"
    for group in (child, pg, plain):
        dist.destroy_process_group(group)


def test_provider_option() -> None:
    assert NVLSOptions().provider is None
    options = NVLSOptions(provider="nccl")
    assert copy.copy(options).provider == "nccl"
    with pytest.raises(ValueError, match="provider must be one of"):
        NVLSOptions(provider="nvshmem")


def test_register_is_idempotent() -> None:
    register_backends()
    register_backends()
    assert "nvls" in dist.Backend.backend_list
    names = {ep.name for ep in entry_points(group="torch.distributed.backends")}
    assert "nvls" in names


def test_default_backend() -> None:
    ws = world_size()
    mp.spawn(_default_backend, args=(ws, store_path()), nprocs=ws)


def test_subgroups_keep_the_class() -> None:
    ws = world_size()
    mp.spawn(_subgroups_keep_the_class, args=(ws, store_path()), nprocs=ws)


@pytest.mark.parametrize("worker", [_nvls_under_pynccl, _pynccl_under_nvls])
def test_subgroups_get_the_requested_class(worker: Callable[..., None]) -> None:
    ws = world_size()
    mp.spawn(worker, args=(ws, store_path()), nprocs=ws)


def test_provider_reaches_subgroups() -> None:
    ws = world_size()
    mp.spawn(_provider_reaches_subgroups, args=(ws, store_path()), nprocs=ws)
