# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import (
    BACKEND,
    py_work_overrides,
    world_size,
)
from torch._C import _distributed_c10d as c10d
from torch._C._distributed_c10d import ErrorType

from torchpyimpl.distributed.backends.nccl._watchdog import _Poller, Failure, OpWatch


if TYPE_CHECKING:
    from collections.abc import Callable

    import nccl.core as nccl


def test_failure_records_first_error_and_aborts_once() -> None:
    aborts: list[int] = []
    failure = Failure(lambda: aborts.append(1))
    failure.check()
    failure.fail(ErrorType.TIMEOUT, "first")
    failure.fail(ErrorType.COMM_ERROR, "second")
    assert failure.kind == ErrorType.TIMEOUT and aborts == [1]
    with pytest.raises(dist.DistBackendError, match="first"):
        failure.check()


class _Event:
    def __init__(self, done: bool = False) -> None:
        self.done = done

    def query(self) -> bool:
        return self.done


def _op_watch(
    async_error: Callable[[], tuple[ErrorType, str] | None] | None = None,
) -> tuple[OpWatch, list[tuple[ErrorType, str]]]:
    failures: list[tuple[ErrorType, str]] = []
    failure = Failure(lambda: None)
    failure.detected = lambda kind, msg: failures.append((kind, msg))  # type: ignore[method-assign]
    watch = OpWatch(failure, lambda op, seq: f"{op} #{seq}", 0, async_error)
    return watch, failures


@pytest.mark.parametrize(
    ("mode", "aborted", "torn_down"),
    [("0", False, False), ("1", True, True), ("2", True, False), ("3", False, True)],
)
def test_detected_failure_follows_async_error_handling(
    monkeypatch: pytest.MonkeyPatch, mode: str, aborted: bool, torn_down: bool
) -> None:
    events: list[str] = []
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", mode)
    monkeypatch.setattr(os, "abort", lambda: events.append("teardown"))
    failure = Failure(lambda: events.append("abort"))
    failure.detected(ErrorType.TIMEOUT, "late")
    failure.detected(ErrorType.COMM_ERROR, "again")
    assert events == ["abort"] * aborted + ["teardown"] * torn_down
    with pytest.raises(dist.DistBackendError, match="late"):
        failure.check()


def test_default_async_error_handling_tears_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    monkeypatch.delenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", raising=False)
    monkeypatch.setattr(os, "abort", lambda: events.append("teardown"))
    Failure(lambda: events.append("abort")).detected(ErrorType.TIMEOUT, "late")
    assert events == ["teardown"]


def test_mark_records_without_aborting() -> None:
    aborts: list[int] = []
    failure = Failure(lambda: aborts.append(1))
    failure.mark(ErrorType.COMM_ERROR, "aborted by the user")
    assert failure.kind == ErrorType.COMM_ERROR and aborts == []


@pytest.mark.parametrize(
    ("mode", "expected"), [("1", ["try_abort", "teardown"]), ("2", ["abort"])]
)
def test_tear_down_only_tries_to_abort(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: list[str]
) -> None:
    events: list[str] = []
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", mode)
    monkeypatch.setattr(os, "abort", lambda: events.append("teardown"))
    failure = Failure(
        lambda: events.append("abort"), lambda: events.append("try_abort")
    )
    failure.detected(ErrorType.TIMEOUT, "late")
    assert events == expected


def test_op_watch_reports_async_errors() -> None:
    errors: list[tuple[ErrorType, str]] = []
    watch, failures = _op_watch(lambda: errors[0] if errors else None)
    watch.poll(time.monotonic())
    assert failures == []
    errors.append((ErrorType.REMOTE_ERROR, "peer went away"))
    watch.poll(time.monotonic())
    assert failures == [(ErrorType.REMOTE_ERROR, "peer went away")]


def test_op_watch_fails_on_overdue_op() -> None:
    watch, failures = _op_watch()
    done, hung = _Event(done=True), _Event()
    watch.add(done, 1, timedelta(seconds=1), "broadcast", 1)  # pyrefly: ignore
    watch.add(hung, 1, timedelta(seconds=1), "allreduce", 2)  # pyrefly: ignore
    watch.poll(time.monotonic())
    assert failures == []
    watch.poll(time.monotonic() + 2)
    assert failures == [
        (ErrorType.TIMEOUT, "allreduce #2 did not complete within 0:00:01")
    ]


def test_op_watch_drops_completed_ops_per_stream() -> None:
    watch, failures = _op_watch()
    slow = _Event()
    watch.add(slow, 1, timedelta(hours=1), "allreduce", 1)  # pyrefly: ignore
    fast = [_Event(done=True) for _ in range(5)]
    for i, e in enumerate(fast):
        watch.add(e, 2, timedelta(hours=1), "allreduce", 2 + i)  # pyrefly: ignore
    watch.add(_Event(), 2, timedelta(hours=1), "allreduce", 7)  # pyrefly: ignore
    watch.poll(time.monotonic())
    assert [len(ops) for ops in watch._streams.values()] == [1, 1]
    slow.done = True
    watch.poll(time.monotonic())
    assert [len(ops) for ops in watch._streams.values()] == [0, 1]
    assert failures == []


def test_op_watch_trims_while_adding() -> None:
    watch, _ = _op_watch()
    for i in range(OpWatch._TRIM_EVERY * 4):
        watch.add(
            _Event(done=True), 1, timedelta(hours=1), "allreduce", i
        )  # pyrefly: ignore
    assert len(watch._streams[1]) < OpWatch._TRIM_EVERY


def test_closed_op_watch_reports_nothing() -> None:
    watch, failures = _op_watch(lambda: (ErrorType.REMOTE_ERROR, "peer went away"))
    watch.add(_Event(), 1, timedelta(seconds=1), "allreduce", 1)  # pyrefly: ignore
    watch.close()
    watch.poll(time.monotonic() + 2)
    assert failures == [] and watch._streams == {}
    assert watch not in watch._poller._watches


class _PendingCudaEvent:
    def __init__(self) -> None:
        self._event = torch.cuda.Event()
        self._event.record()

    def query(self) -> bool:
        self._event.query()
        return False


@pytest.mark.gpu
def test_poller_does_not_invalidate_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch, failures = _op_watch()
    monkeypatch.setattr(_Poller.get(0), "_interval", 1e-3)
    watch.add(
        _PendingCudaEvent(), 1, timedelta(hours=1), "allreduce", 1
    )  # pyrefly: ignore
    x = torch.zeros(1, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x.add_(1)
        time.sleep(1.2)
        x.add_(1)
    graph.replay()
    assert x.item() == 2
    assert failures == []


_EXIT_WITH_PENDING_OPS = """
import sys
import torch
import torch.distributed as dist
device = torch.device("cuda", 0)
torch.cuda.set_device(device)
store = dist.FileStore(sys.argv[1], 1)
dist.init_process_group(
    "pynccl", store=store, rank=0, world_size=1, device_id=device
)
t = torch.ones(1024, device=device)
for _ in range(2000):
    dist.all_reduce(t, async_op=True)
"""


@pytest.mark.gpu
def test_process_exits_cleanly_with_pending_ops() -> None:
    env = {**os.environ, "TORCH_WATCHDOG_POLL_INTERVAL_SECS": "0.0005"}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _EXIT_WITH_PENDING_OPS, store_path()],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    for proc in procs:
        _, err = proc.communicate(timeout=100)
        assert proc.returncode == 0, err[-4000:]


@dist_worker(backend=BACKEND)
def _hung_collective(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl", timeout=timedelta(seconds=2))
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    assert backend.get_error() == ErrorType.SUCCESS
    if rank == 0:
        work = dist.all_reduce(t, group=pg, async_op=True)
        deadline = time.monotonic() + 30
        while backend.comm_ptr != 0:
            assert time.monotonic() < deadline, "watchdog did not abort"
            time.sleep(0.05)
        assert backend.get_error() == ErrorType.TIMEOUT
        torch.cuda.synchronize()
        with pytest.raises(
            dist.DistBackendError, match=r"allreduce #2 on rank 0 .* within 0:00:02"
        ):
            work.wait()
        with pytest.raises(dist.DistBackendError, match="did not complete"):
            dist.all_reduce(t, group=pg)
    else:
        backend.abort()
    dist.barrier()
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _per_op_timeout_overrides_group(rank: int, ws: int) -> None:
    pg = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    dist.set_timeout(timedelta(seconds=7), pg)
    assert backend.options._timeout == timedelta(seconds=7)
    dist.all_reduce(torch.ones(4, device="cuda"), group=pg)
    assert backend.get_error() == ErrorType.SUCCESS
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _abort_fails_pending_work(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    if rank == 0:
        work = dist.all_reduce(t, group=pg, async_op=True)
        backend.abort()
        assert work.is_completed()
        with pytest.raises(dist.DistBackendError, match="was aborted"):
            work.wait()
        with pytest.raises(dist.DistBackendError, match="was aborted"):
            dist.all_reduce(t, group=pg)
    else:
        backend.abort()


@dist_worker(backend=BACKEND)
def _shutdown_aborts_failed_comm(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND, timeout=timedelta(seconds=2))
    backend = dist.get_backend_impl(pg)
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    if rank == 0:
        dist.all_reduce(t, group=pg, async_op=True)
        deadline = time.monotonic() + 30
        while backend.get_error() == ErrorType.SUCCESS:
            assert time.monotonic() < deadline, "watchdog did not find the hang"
            time.sleep(0.05)
        assert backend.get_error() == ErrorType.TIMEOUT
        assert backend.comm_ptr != 0
        backend.shutdown()
        assert backend.comm_ptr == 0
    else:
        backend.abort()
    dist.barrier()
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _abort_waits_for_an_nccl_call(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    dist.all_reduce(torch.ones(4, device="cuda"), group=pg)
    torch.cuda.synchronize()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with backend._free_lock:
            pool.submit(backend._try_abort_comm).result()
            assert backend.comm_ptr != 0
            aborted = pool.submit(backend.abort)
            time.sleep(0.2)
            assert not aborted.done() and backend.comm_ptr != 0
        aborted.result()
    assert backend.comm_ptr == 0
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _shutdown_stops_the_watch(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    watch = backend._watch
    assert watch in watch._poller._watches
    backend.shutdown()
    assert watch not in watch._poller._watches and watch._streams == {}
    with pytest.raises(dist.DistBackendError, match="is shut down"):
        backend.allreduce([t], c10d.AllreduceOptions())
    premul = c10d.AllreduceOptions()
    premul.reduceOp = dist._make_nccl_premul_sum(0.5)
    with pytest.raises(dist.DistBackendError, match="is shut down"):
        backend.allreduce([t], premul)
    dist.destroy_process_group(pg)


@dist_worker(backend=BACKEND)
def _premul_sum_op_holds_the_free_lock(rank: int, ws: int) -> None:
    pg = dist.new_group(backend=BACKEND)
    backend = dist.get_backend_impl(pg)
    comm = backend.comm
    create = comm.create_pre_mul_sum
    held: list[bool] = []

    def spy(*args: object) -> nccl.CustomRedOp:
        held.append(backend._free_lock._is_owned())
        custom = create(*args)
        close = custom.close

        def spy_close() -> None:
            held.append(backend._free_lock._is_owned())
            close()

        custom.close = spy_close
        return custom

    comm.create_pre_mul_sum = spy
    t = torch.ones(4, device="cuda")
    dist.all_reduce(t, op=dist._make_nccl_premul_sum(0.5), group=pg)
    assert held == [True, True]
    assert torch.all(t == ws * 0.5)
    dist.destroy_process_group(pg)


_PR_SET_DUMPABLE = 4


@dist_worker(backend=BACKEND)
def _hung_collective_tears_down(rank: int, ws: int) -> None:
    ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, 0)
    pg = dist.new_group(backend="pynccl", timeout=timedelta(seconds=2))
    t = torch.ones(1024, device="cuda")
    dist.all_reduce(t, group=pg)
    torch.cuda.synchronize()
    if rank == 0:
        dist.all_reduce(t, group=pg, async_op=True)
    time.sleep(60)


@pytest.mark.multi_gpu
def test_hung_collective_aborts_and_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "2")
    ws = world_size()
    mp.spawn(_hung_collective, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_hung_collective_tears_down_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", raising=False)
    ws = world_size()
    with pytest.raises(
        mp.ProcessExitedException, match="process 0 terminated with signal SIGABRT"
    ):
        mp.spawn(_hung_collective_tears_down, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_set_timeout() -> None:
    ws = world_size()
    mp.spawn(_per_op_timeout_overrides_group, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
@pytest.mark.skipif(not py_work_overrides(), reason="needs PyTorch #200849")
def test_abort_fails_pending_work() -> None:
    ws = world_size()
    mp.spawn(_abort_fails_pending_work, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_shutdown_aborts_a_failed_communicator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_NCCL_ASYNC_ERROR_HANDLING", "0")
    ws = world_size()
    mp.spawn(_shutdown_aborts_failed_comm, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_abort_waits_for_an_nccl_call() -> None:
    ws = world_size()
    mp.spawn(_abort_waits_for_an_nccl_call, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_shutdown_stops_the_watch_and_later_ops_raise() -> None:
    ws = world_size()
    mp.spawn(_shutdown_stops_the_watch, args=(ws, store_path()), nprocs=ws)


@pytest.mark.multi_gpu
def test_premul_sum_op_holds_the_free_lock() -> None:
    ws = world_size()
    mp.spawn(_premul_sum_op_holds_the_free_lock, args=(ws, store_path()), nprocs=ws)
