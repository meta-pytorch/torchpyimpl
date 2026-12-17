# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.symmetric_memory import _symm_mem
from torchpyimpl.distributed.symmetric_memory._comm import get_group_info
from torchpyimpl.distributed.symmetric_memory._rdzv import (
    all_gather_object,
    default_rdzv_backend,
    rdzv_backend_key,
)


_CLEANED = _symm_mem.CleanupStatus.CLEANED
_TIMEOUT = timedelta(minutes=2)


def _gloo(store: dist.Store, rank: int, ws: int) -> dist.ProcessGroupGloo:
    return dist.ProcessGroupGloo(store, rank, ws, _TIMEOUT)


def _payload(rank: int) -> object:
    return {"rank": rank, "blob": bytes(range(256)) * (rank + 1), "none": None}


@dist_worker(backend="gloo")
def _objects(rank: int, ws: int, path: str) -> None:
    backend = _gloo(dist.FileStore(path, ws), rank, ws)
    expected = [_payload(r) for r in range(ws)]
    assert all_gather_object(backend, _payload(rank)) == expected
    assert all_gather_object(backend, rank == 0) == [r == 0 for r in range(ws)]


@dist_worker(backend="gloo")
def _defaults(rank: int, ws: int) -> None:
    world = dist.group.WORLD
    assert world is not None
    backend = default_rdzv_backend(world)
    assert default_rdzv_backend(world) is backend
    assert all_gather_object(backend, rank) == list(range(ws))
    evens = list(range(0, ws, 2))
    sub = dist.new_group(evens, timeout=timedelta(seconds=1234))
    if rank in evens:
        sub_backend = default_rdzv_backend(sub)
        assert all_gather_object(sub_backend, rank) == evens
        assert sub_backend.options._timeout == timedelta(seconds=1234)
    dist.destroy_process_group(sub)


def _release(handle: _symm_mem.SymmMemHandle) -> _symm_mem.CleanupStatus:
    allocator = _symm_mem.allocator_for(handle.data_ptr)
    return allocator.release_peers(handle.data_ptr, handle.comm_ptr)


def _read_peers(handle: _symm_mem.SymmMemHandle, ws: int) -> None:
    for peer in range(ws):
        remote = symm_mem.get_remote_tensor(handle, peer, (4,), torch.float32)
        assert torch.all(remote == peer)


@dist_worker
def _rendezvous_on_a_backend(rank: int, ws: int, path: str) -> None:
    backend = _gloo(dist.FileStore(path, ws), rank, ws)
    t = symm_mem.empty(4, device="cuda")
    t.fill_(rank)
    torch.cuda.synchronize()
    handle = symm_mem.rendezvous(t, rdzv_backend=backend)
    assert (handle.rank, handle.world_size, handle.group_name) == (rank, ws, "")
    assert symm_mem.rendezvous(t, rdzv_backend=backend) is handle
    backend.barrier().wait()
    _read_peers(handle, ws)
    backend.barrier().wait()
    rec, _ = _symm_mem.find_covering(t.data_ptr())
    assert rec is not None and list(rec.per_comm) == [rdzv_backend_key(backend)]
    assert _release(handle) is _CLEANED
    assert rec.per_comm == {} and rec.handles == {}
    assert _release(handle) is _CLEANED
    again = symm_mem.rendezvous(t, rdzv_backend=backend)
    assert torch.all(symm_mem.get_remote_tensor(again, 0, (4,), torch.float32) == 0)
    backend.barrier().wait()


@dist_worker
def _rendezvous_on_a_group(rank: int, ws: int, path: str) -> None:
    world = dist.group.WORLD
    assert world is not None
    explicit = _gloo(dist.FileStore(path, ws), rank, ws)
    for rdzv_backend in (None, explicit):
        t = symm_mem.empty(4, device="cuda")
        t.fill_(rank)
        torch.cuda.synchronize()
        handle = symm_mem.rendezvous(t, world, rdzv_backend=rdzv_backend)
        assert handle.group_name == world.group_name
        key = get_group_info(world, t.device, require_comm=False).comm_ptr
        rec, _ = _symm_mem.find_covering(t.data_ptr())
        assert rec is not None and key in rec.per_comm
        dist.barrier()
        _read_peers(handle, ws)
        dist.barrier()
        assert _release(handle) is _CLEANED
        assert key not in rec.per_comm
    lone = _gloo(dist.HashStore(), 0, 1)
    with pytest.raises(ValueError, match="but the group is rank"):
        symm_mem.rendezvous(symm_mem.empty(4, device="cuda"), world, lone)


@dist_worker
def _cuda_rdzv_backend(rank: int, ws: int) -> None:
    world = dist.group.WORLD
    assert world is not None
    cuda_backend = world._get_backend(torch.device("cuda"))
    with pytest.raises(ValueError, match="must run collectives on CPU tensors"):
        symm_mem.rendezvous(symm_mem.empty(4, device="cuda"), world, cuda_backend)


@dist_worker(backend="gloo")
def _slow_default(rank: int, ws: int) -> None:
    world = dist.group.WORLD
    assert world is not None
    sub = dist.new_group(list(range(ws)))
    entered = threading.Event()
    release = threading.Event()
    real = dist.ProcessGroupGloo

    def slow(*args: object) -> dist.ProcessGroupGloo:
        if not entered.is_set():
            entered.set()
            assert release.wait(60)
        return real(*args)

    dist.ProcessGroupGloo = slow
    with ThreadPoolExecutor(max_workers=1) as pool:
        stuck = pool.submit(default_rdzv_backend, sub)
        assert entered.wait(60)
        backend = default_rdzv_backend(world)
        release.set()
        assert stuck.result() is default_rdzv_backend(sub)
    assert all_gather_object(backend, rank) == list(range(ws))
    dist.destroy_process_group(sub)


def _spawn(fn: object, ws: int, *args: object) -> None:
    mp.spawn(fn, args=(ws, store_path(), *args), nprocs=ws)


def test_all_gather_object_on_a_backend() -> None:
    _spawn(_objects, 3, store_path())


def test_default_rdzv_backend_of_a_group() -> None:
    _spawn(_defaults, 4)


def test_slow_default_backend_does_not_block_other_groups() -> None:
    _spawn(_slow_default, 2)


class _RunsOnLoad:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (print, ("loaded",))


def test_all_gather_object_loads_only_allowed_types(
    capsys: pytest.CaptureFixture[str],
) -> None:
    backend = _gloo(dist.HashStore(), 0, 1)
    with pytest.raises(pickle.UnpicklingError):
        all_gather_object(backend, _RunsOnLoad())
    assert capsys.readouterr().out == ""


def test_one_key_for_each_rdzv_backend() -> None:
    backend = _gloo(dist.HashStore(), 0, 1)
    assert rdzv_backend_key(backend) == rdzv_backend_key(backend)
    assert rdzv_backend_key(_gloo(dist.HashStore(), 0, 1)) != rdzv_backend_key(backend)


def test_rendezvous_needs_a_group_or_an_rdzv_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _CudaAllocator:
        requires_nccl_comm = False

    monkeypatch.setattr(_symm_mem, "allocator_for", lambda _ptr: _CudaAllocator())
    with pytest.raises(ValueError, match="needs a group"):
        symm_mem.rendezvous(torch.empty(4))


def test_nccl_memory_takes_no_rdzv_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class _NcclAllocator:
        requires_nccl_comm = True

    monkeypatch.setattr(_symm_mem, "allocator_for", lambda _ptr: _NcclAllocator())
    backend = _gloo(dist.HashStore(), 0, 1)
    with pytest.raises(ValueError, match="takes no rdzv_backend"):
        symm_mem.rendezvous(torch.empty(4), rdzv_backend=backend)


@pytest.mark.multi_gpu
@pytest.mark.peer_access
def test_rendezvous_on_an_rdzv_backend_without_a_group() -> None:
    _spawn(_rendezvous_on_a_backend, torch.cuda.device_count(), store_path())


@pytest.mark.multi_gpu
@pytest.mark.peer_access
def test_rendezvous_on_a_group_with_and_without_an_rdzv_backend() -> None:
    _spawn(_rendezvous_on_a_group, torch.cuda.device_count(), store_path())


@pytest.mark.multi_gpu
def test_cuda_backend_is_not_a_rdzv_backend() -> None:
    _spawn(_cuda_rdzv_backend, torch.cuda.device_count())
