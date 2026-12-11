# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from nccl.bindings.nccl import Result

from tests.distributed._dist_worker import dist_worker, store_path

from torchpyimpl.distributed.backends.nccl._bootstrap import (
    create_communicator,
    destroy_communicator,
    resolve_device,
    wait_ready,
)
from torchpyimpl.distributed.backends.nccl._options import nccl_config, NCCLOptions


def _opts(pg: Any = None, ranks: list[int] | None = None, rank: int = 0) -> Any:
    return SimpleNamespace(
        process_group=pg, global_ranks_in_group=ranks or [], group_rank=rank
    )


class _FakeComm:
    def __init__(self, states: list[Any]) -> None:
        self._states = states
        self.is_valid = True
        self.calls: list[str] = []

    @property
    def aborted(self) -> bool:
        return "abort" in self.calls

    def get_async_error(self) -> Any:
        return self._states.pop(0) if len(self._states) > 1 else self._states[0]

    def get_last_error(self) -> str:
        return "remote peer went away"

    def abort(self) -> None:
        self.calls.append("abort")
        self.is_valid = False

    def finalize(self) -> None:
        self.calls.append("finalize")

    def destroy(self) -> None:
        self.calls.append("destroy")
        self.is_valid = False


def test_options_defaults() -> None:
    opts = NCCLOptions()
    assert opts.backend == "pynccl"
    assert opts.config is None and not opts.is_high_priority_stream
    assert opts._timeout == timedelta(minutes=10)
    config = nccl.NCCLConfig(blocking=False)
    opts = NCCLOptions(
        config, is_high_priority_stream=True, timeout=timedelta(seconds=5)
    )
    assert opts.config is config and opts.is_high_priority_stream
    assert opts._timeout == timedelta(seconds=5)


def test_process_group_nccl_config_translates() -> None:
    assert nccl_config(None) is None
    native = nccl.NCCLConfig(blocking=False)
    assert nccl_config(native) is native
    config = dist.ProcessGroupNCCL.Options().config
    assert nccl_config(config) == nccl.NCCLConfig()
    config.blocking = 0
    config.max_ctas = 8
    config.cta_policy = 1
    config.net_name = "Socket"
    assert nccl_config(config) == nccl.NCCLConfig(
        blocking=False, max_ctas=8, cta_policy=nccl.CTAPolicy(1), net_name="Socket"
    )
    with pytest.raises(TypeError, match="pynccl config must be"):
        nccl_config(object())


def test_resolve_device_prefers_bound_device() -> None:
    pg = SimpleNamespace(bound_device_id=torch.device("cuda", 3))
    assert resolve_device(_opts(pg)) == torch.device("cuda", 3)


def test_resolve_device_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="requires a CUDA device"):
        resolve_device(_opts())


def test_resolve_device_from_local_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setenv("LOCAL_RANK", "6")
    pg = SimpleNamespace(bound_device_id=None)
    assert resolve_device(_opts(pg)) == torch.device("cuda", 2)
    assert pg.bound_device_id == torch.device("cuda", 2)


def test_resolve_device_falls_back_to_global_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert resolve_device(_opts(ranks=[4, 5], rank=1)) == torch.device("cuda", 5)


def test_wait_ready_polls_until_success() -> None:
    comm = _FakeComm([Result.InProgress, Result.InProgress, Result.Success])
    wait_ready(comm, timedelta(seconds=5))  # pyrefly: ignore [bad-argument-type]
    assert not comm.aborted


def test_wait_ready_raises_and_aborts_on_error() -> None:
    comm = _FakeComm([Result.InProgress, Result.RemoteError])
    with pytest.raises(dist.DistBackendError, match="remote peer went away"):
        wait_ready(comm, timedelta(seconds=5))  # pyrefly: ignore [bad-argument-type]
    assert comm.aborted


def test_wait_ready_times_out() -> None:
    comm = _FakeComm([Result.InProgress])
    with pytest.raises(dist.DistBackendError, match="not ready within"):
        wait_ready(
            comm, timedelta(milliseconds=20)
        )  # pyrefly: ignore [bad-argument-type]
    assert comm.aborted


def test_wait_ready_leaves_the_abort_to_the_caller() -> None:
    comm = _FakeComm([Result.RemoteError])
    with pytest.raises(dist.DistBackendError, match="remote peer went away"):
        # pyrefly: ignore [bad-argument-type]
        wait_ready(comm, timedelta(seconds=5), abort=False)
    assert not comm.aborted


class _CountingLock:
    def __init__(self) -> None:
        self.depth = 0
        self.entries = 0

    def __enter__(self) -> None:
        self.depth += 1
        self.entries += 1

    def __exit__(self, *exc: object) -> None:
        self.depth -= 1


def test_wait_ready_takes_the_lock_for_each_poll() -> None:
    lock = _CountingLock()
    comm = _FakeComm([Result.InProgress, Result.InProgress, Result.Success])
    poll = comm.get_async_error
    depths: list[int] = []

    def get_async_error() -> Any:
        depths.append(lock.depth)
        return poll()

    comm.get_async_error = get_async_error  # type: ignore[method-assign]
    # pyrefly: ignore [bad-argument-type]
    wait_ready(comm, timedelta(seconds=5), abort=False, lock=lock)
    assert depths == [1, 1, 1] and lock.entries == 3 and lock.depth == 0


def test_wait_ready_raises_after_an_abort_between_polls() -> None:
    comm = _FakeComm([Result.InProgress])
    poll = comm.get_async_error

    def get_async_error() -> Any:
        state = poll()
        comm.is_valid = False
        return state

    comm.get_async_error = get_async_error  # type: ignore[method-assign]
    with pytest.raises(dist.DistBackendError, match="aborted or destroyed"):
        # pyrefly: ignore [bad-argument-type]
        wait_ready(comm, timedelta(seconds=5), abort=False, lock=_CountingLock())


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("state", "failed", "calls"),
    [
        (Result.Success, False, ["finalize", "destroy"]),
        (Result.RemoteError, False, ["abort"]),
        (Result.Success, True, ["abort"]),
    ],
    ids=["healthy", "async-error", "failed"],
)
def test_destroy_communicator_aborts_unhealthy_communicators(
    state: Any, failed: bool, calls: list[str]
) -> None:
    comm = _FakeComm([state])
    device = torch.device("cuda", 0)
    timeout = timedelta(seconds=5)
    # pyrefly: ignore [bad-argument-type]
    destroy_communicator(comm, device, timeout, failed=failed)
    assert comm.calls == calls


@dist_worker(backend="gloo")
def _create(rank: int, ws: int, blocking: bool) -> None:
    device = torch.device("cuda", rank)
    store = dist.PrefixStore(
        f"blocking={blocking}/", dist.distributed_c10d._get_default_store()
    )
    config = nccl.NCCLConfig(blocking=blocking)
    timeout = timedelta(seconds=60)
    comm = create_communicator(store, rank, ws, device, config, timeout)
    assert (comm.rank, comm.nranks, comm.device.device_id) == (rank, ws, rank)
    assert comm.get_async_error() == Result.Success
    t = torch.full((4,), rank + 1.0, device=device)
    comm.allreduce(t, t, nccl.SUM, stream=torch.cuda.current_stream(device).cuda_stream)
    wait_ready(comm, timeout)
    assert t.tolist() == [ws * (ws + 1) / 2] * 4
    destroy_communicator(comm, device, timeout)
    assert not comm.is_valid
    destroy_communicator(comm, device, timeout)


@pytest.mark.multi_gpu
@pytest.mark.parametrize("blocking", [True, False])
def test_create_communicator(blocking: bool) -> None:
    mp.spawn(_create, args=(2, store_path(), blocking), nprocs=2)
