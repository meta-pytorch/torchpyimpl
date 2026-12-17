# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import entry_points
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed import NCCLBackend, PyCCLBackend
from torchpyimpl.distributed.backends import register_backends


if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.multi_gpu


@dist_worker(backend="pyccl")
def _default_backend(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    assert isinstance(backend, PyCCLBackend)
    assert dist.get_backend() == "pyccl"
    assert backend.getBackendName() == "pyccl"


@dist_worker(backend="pyccl")
def _ops_without_a_kernel(rank: int, ws: int) -> None:
    dist.all_reduce(torch.empty(0, device="cuda"))
    t = torch.ones(3, device="cuda")
    no_kernel = "pyccl broadcast: no NVLS kernel"
    with pytest.raises(NotImplementedError, match=no_kernel):
        dist.broadcast(t, src=0)
    batch = dist._coalescing_manager(device=torch.device("cuda"))
    with pytest.raises(NotImplementedError, match=no_kernel), batch:
        dist.broadcast(t, src=0, async_op=True)
    sizes = [0 if r == 0 else 4 for r in range(ws)]
    outputs = [torch.empty(n, device="cuda") for n in sizes]
    with pytest.raises(NotImplementedError, match="pyccl allgather: no NVLS kernel"):
        dist.all_gather(outputs, torch.empty(sizes[rank], device="cuda"))


@dist_worker(backend="pyccl")
def _sync_batch_on_the_caller_stream(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    assert isinstance(backend, PyCCLBackend)
    opts = dist.AllreduceOptions()
    opts.asyncOp = False
    backend.start_coalescing()
    backend.allreduce([torch.empty(0, device="cuda")], opts)
    assert backend.end_coalescing()._stream == torch.cuda.current_stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        backend.start_coalescing()
        backend.allreduce([torch.empty(0, device="cuda")], opts)
        work = backend.end_coalescing()
        assert work._stream == torch.cuda.current_stream()
    graph.replay()
    torch.cuda.synchronize()


@dist_worker(backend="pyccl")
def _subgroups_keep_the_class(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pyccl")
    assert isinstance(dist.get_backend_impl(pg), PyCCLBackend)
    dist.destroy_process_group(pg)


@dist_worker(backend="pynccl")
def _pyccl_under_pynccl(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pyccl")
    assert isinstance(dist.get_backend_impl(pg), PyCCLBackend)
    dist.destroy_process_group(pg)


@dist_worker(backend="pyccl")
def _pynccl_under_pyccl(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    assert type(dist.get_backend_impl(pg)) is NCCLBackend
    dist.destroy_process_group(pg)


def test_register_is_idempotent() -> None:
    register_backends()
    register_backends()
    assert "pyccl" in dist.Backend.backend_list
    names = {ep.name for ep in entry_points(group="torch.distributed.backends")}
    assert "pyccl" in names


def test_pynccl_does_not_import_pyccl() -> None:
    code = (
        "import sys\n"
        "import torchpyimpl.distributed.backends.nccl\n"
        "assert 'torchpyimpl.distributed.backends.pyccl' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.multicast
def test_default_backend() -> None:
    ws = world_size()
    mp.spawn(_default_backend, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_ops_without_a_kernel_raise() -> None:
    ws = world_size()
    mp.spawn(_ops_without_a_kernel, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_sync_batch_stays_on_the_caller_stream() -> None:
    ws = world_size()
    mp.spawn(_sync_batch_on_the_caller_stream, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
def test_subgroups_keep_the_class() -> None:
    ws = world_size()
    mp.spawn(_subgroups_keep_the_class, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multicast
@pytest.mark.parametrize("worker", [_pyccl_under_pynccl, _pynccl_under_pyccl])
def test_subgroups_get_the_requested_class(worker: Callable[..., None]) -> None:
    ws = world_size()
    mp.spawn(worker, args=(ws, store_path()), nprocs=ws)
