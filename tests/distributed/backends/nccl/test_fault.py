# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nccl.bindings.nccl import Result

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, nccl_calls, world_size

from torchpyimpl.distributed import NCCLBackend, NCCLOptions


pytestmark = pytest.mark.multi_gpu


@dist_worker(backend=BACKEND)
def _shrink(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    dropped = ws - 1
    if rank == dropped:
        dist.destroy_process_group(pg)
        return
    small = dist.shrink_group([dropped], group=pg)
    backend = dist.get_backend_impl(small)
    assert isinstance(backend, NCCLBackend)
    assert (backend.rank(), backend.size()) == (rank, ws - 1)
    assert backend.options.global_ranks_in_group == list(range(ws - 1))
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=small)
    assert torch.all(t == ws - 1)
    dist.destroy_process_group(small)


@dist_worker(backend=BACKEND)
def _shrink_abort_drops_failed_rank(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    dropped = ws - 1
    if rank == dropped:
        backend.abort()
        dist.destroy_process_group(pg)
        return
    work = dist.all_reduce(t, group=pg, async_op=True)
    time.sleep(1)
    assert not work.is_completed()
    small = dist.shrink_group(
        [dropped], group=pg, shrink_flags=dist.distributed_c10d.SHRINK_ABORT
    )
    torch.cuda.synchronize()
    assert backend.comm_ptr == 0
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=small)
    assert torch.all(t == ws - 1)
    dist.destroy_process_group(small)


@dist_worker(backend=BACKEND)
def _suspend_resume(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1 << 20, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    backend.suspend()
    backend.resume()
    t.fill_(1)
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _shrink_rejects_pending_work(rank: int, ws: int) -> None:
    store = dist.distributed_c10d._get_default_store()
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    t.fill_(1)
    if rank == ws - 1:
        store.wait([f"shrink_tried_{r}" for r in range(ws - 1)])
        work = dist.all_reduce(t, group=pg, async_op=True)
    else:
        work = dist.all_reduce(t, group=pg, async_op=True)
        with pytest.raises(RuntimeError, match="work is pending"):
            backend.shrink([ws - 1])
        store.set(f"shrink_tried_{rank}", "1")
    work.wait()
    torch.cuda.synchronize()
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _suspend_resume_non_blocking(rank: int, ws: int) -> None:
    opts = NCCLOptions(nccl.NCCLConfig(blocking=False))
    pg = dist.new_group(backend=BACKEND, pg_options=opts)
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1 << 20, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    backend.suspend()
    assert backend.comm.get_async_error() == Result.Success
    backend.resume()
    assert backend.comm.get_async_error() == Result.Success
    t.fill_(1)
    dist.all_reduce(t, group=pg)
    assert torch.all(t == ws)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _suspend_resume_after_abort(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    backend.abort()
    with pytest.raises(dist.DistBackendError, match="was aborted"):
        backend.suspend()
    with pytest.raises(dist.DistBackendError, match="was aborted"):
        backend.resume()
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _excluded_rank_rejected(rank: int, ws: int) -> None:
    with pytest.raises(ValueError, match="excluded ranks must not call"):
        dist.get_backend_impl().shrink([rank])


@dist_worker(backend=BACKEND)
def _calls_nccl4py(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    calls = nccl_calls(pg)
    backend = dist.get_backend_impl(pg)
    backend.suspend()
    backend.resume()
    assert calls == ["suspend", "resume"]
    calls.clear()
    if rank == ws - 1:
        dist.destroy_process_group(pg)
        return
    small = dist.shrink_group([ws - 1], group=pg)
    assert calls == ["shrink"]
    dist.destroy_process_group(small)


def test_shrink() -> None:
    ws = world_size()
    mp.spawn(_shrink, args=(ws, store_path()), nprocs=ws)


def test_shrink_abort_drops_failed_rank() -> None:
    ws = world_size()
    mp.spawn(_shrink_abort_drops_failed_rank, args=(ws, store_path()), nprocs=ws)


def test_suspend_resume() -> None:
    ws = world_size()
    mp.spawn(_suspend_resume, args=(ws, store_path()), nprocs=ws)


def test_excluded_rank_rejected() -> None:
    ws = world_size()
    mp.spawn(_excluded_rank_rejected, args=(ws, store_path()), nprocs=ws)


def test_calls_nccl4py() -> None:
    ws = world_size()
    mp.spawn(_calls_nccl4py, args=(ws, store_path()), nprocs=ws)


def test_shrink_rejects_pending_work() -> None:
    ws = world_size()
    mp.spawn(_shrink_rejects_pending_work, args=(ws, store_path()), nprocs=ws)


def test_suspend_resume_non_blocking() -> None:
    ws = world_size()
    mp.spawn(_suspend_resume_non_blocking, args=(ws, store_path()), nprocs=ws)


def test_suspend_resume_after_abort() -> None:
    ws = world_size()
    mp.spawn(_suspend_resume_after_abort, args=(ws, store_path()), nprocs=ws)
