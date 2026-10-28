# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import atexit
import logging
import os
import threading
import time
import weakref
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from cuda.bindings import driver
from torch._C._distributed_c10d import ErrorType


if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import timedelta


logger: logging.Logger = logging.getLogger(__name__)


_NO_HANDLING, _TEAR_DOWN, _CLEAN_UP_ONLY, _SKIP_CLEAN_UP = range(4)


def _error_handling() -> int:
    return int(os.environ.get("TORCH_NCCL_ASYNC_ERROR_HANDLING", _SKIP_CLEAN_UP))


class Failure:
    def __init__(
        self,
        abort: Callable[[], None],
        try_abort: Callable[[], None] | None = None,
    ) -> None:
        self._abort = abort
        self._try_abort = abort if try_abort is None else try_abort
        self._lock = threading.Lock()
        self.kind: ErrorType = ErrorType.SUCCESS
        self.message = ""

    def _record(self, kind: ErrorType, message: str) -> bool:
        with self._lock:
            if self.kind != ErrorType.SUCCESS:
                return False
            self.kind, self.message = kind, message
            return True

    def fail(self, kind: ErrorType, message: str) -> None:
        if self._record(kind, message):
            logger.error("%s; aborting the communicator", message)
            self._abort()

    def mark(self, kind: ErrorType, message: str) -> None:
        self._record(kind, message)

    def detected(self, kind: ErrorType, message: str) -> None:
        if not self._record(kind, message):
            return
        mode = _error_handling()
        if mode in (_TEAR_DOWN, _CLEAN_UP_ONLY):
            logger.error("%s; aborting the communicator", message)
            (self._try_abort if mode == _TEAR_DOWN else self._abort)()
        if mode in (_TEAR_DOWN, _SKIP_CLEAN_UP):
            logger.critical(
                "%s; tearing down the process (TORCH_NCCL_ASYNC_ERROR_HANDLING=%d)",
                message,
                mode,
            )
            os.abort()
        if mode == _NO_HANDLING:
            logger.error("%s", message)

    def check(self) -> None:
        if self.kind != ErrorType.SUCCESS:
            raise dist.DistBackendError(self.message)


class OpWatch:
    _TRIM_EVERY = 32

    def __init__(
        self,
        failure: Failure,
        describe: Callable[[str, int], str],
        device: int,
        async_error: Callable[[], tuple[ErrorType, str] | None] | None = None,
    ) -> None:
        self._failure = failure
        self._describe = describe
        self._async_error = async_error
        self._lock = threading.Lock()
        self._streams: dict[int, list[_Op]] = {}
        self._poller = _Poller.get(device)
        self._poller.register(self)

    def add(
        self,
        event: torch.cuda.Event,
        stream: int,
        timeout: timedelta,
        op: str,
        seq: int,
    ) -> None:
        entry = (event, time.monotonic() + timeout.total_seconds(), op, seq, timeout)
        with self._lock:
            ops = self._streams.setdefault(stream, [])
            ops.append(entry)
            if len(ops) % self._TRIM_EVERY == 0:
                del ops[: _completed_prefix(ops)]

    def close(self) -> None:
        self._poller.unregister(self)
        with self._lock:
            self._async_error = None
            self._streams.clear()

    def idle(self) -> bool:
        with self._lock:
            return all(
                _completed_prefix(ops) == len(ops) for ops in self._streams.values()
            )

    def poll(self, now: float) -> None:
        async_error = self._async_error
        if async_error is not None and (error := async_error()):
            self._failure.detected(*error)
            return
        with self._lock:
            streams = {s: ops[:] for s, ops in self._streams.items()}
        done = {s: _completed_prefix(ops) for s, ops in streams.items()}
        for s, ops in streams.items():
            for _, deadline, op, seq, timeout in ops[done[s] :]:
                if now >= deadline:
                    message = (
                        f"{self._describe(op, seq)} did not complete within {timeout}"
                    )
                    self._failure.detected(ErrorType.TIMEOUT, message)
                    return
        with self._lock:
            for s, ops in self._streams.items():
                del ops[: min(done.get(s, 0), _completed_prefix(ops))]


_Op = tuple[torch.cuda.Event, float, str, int, "timedelta"]


def _completed_prefix(ops: list[_Op]) -> int:
    lo, hi = 0, len(ops)
    while lo < hi:
        mid = (lo + hi) // 2
        if ops[mid][0].query():
            lo = mid + 1
        else:
            hi = mid
    return lo


class _Poller:
    _instance: _Poller | None = None
    _instance_lock = threading.Lock()

    def __init__(self, device: int) -> None:
        self._interval = float(
            os.environ.get("TORCH_WATCHDOG_POLL_INTERVAL_SECS", "1.0")
        )
        self._watches: weakref.WeakSet[OpWatch] = weakref.WeakSet()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, args=(device,), daemon=True, name="pynccl_watchdog"
        )
        self._thread.start()
        atexit.register(self.stop)

    @classmethod
    def get(cls, device: int) -> _Poller:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = _Poller(device)
            return cls._instance

    def register(self, watch: OpWatch) -> None:
        with self._lock:
            self._watches.add(watch)

    def unregister(self, watch: OpWatch) -> None:
        with self._lock:
            self._watches.discard(watch)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def _run(self, device: int) -> None:
        torch.cuda.set_device(device)
        mode = driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
        (err, _) = driver.cuThreadExchangeStreamCaptureMode(mode)
        if err != driver.CUresult.CUDA_SUCCESS:
            logger.warning("pynccl watchdog: setting the capture mode failed: %s", err)
        while not self._stop.wait(self._interval):
            with self._lock:
                watches = list(self._watches)
            now = time.monotonic()
            for watch in watches:
                try:
                    watch.poll(now)
                except Exception:
                    logger.exception("pynccl watchdog poll failed")
