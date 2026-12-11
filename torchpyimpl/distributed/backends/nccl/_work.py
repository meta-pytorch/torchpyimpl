# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist


if TYPE_CHECKING:
    from collections.abc import Callable

_NO_TIMEOUT = timedelta(0)


class NCCLWork(dist.Work):
    def __init__(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event | None,
        result: list[torch.Tensor],
        check: Callable[[], None],
        *,
        sync_host: bool = False,
        stream_ordered: bool = False,
    ) -> None:
        super().__init__()
        self._device = device
        self._stream = stream
        self._event = event
        self._result = result
        self._check = check
        self._sync_host = sync_host
        self._stream_ordered = stream_ordered
        self._futures: list[torch.futures.Future[list[torch.Tensor]]] = []
        self._error: BaseException | None = None

    def wait(self, timeout: timedelta = _NO_TIMEOUT) -> bool:
        self._check()
        if self._error is not None:
            raise self._error
        if self._event is None and self._stream_ordered:
            return True
        event = self._recorded()
        if timeout > _NO_TIMEOUT:
            deadline = time.monotonic() + timeout.total_seconds()
            while not event.query():
                self._check()
                if time.monotonic() > deadline:
                    raise dist.DistBackendError(
                        f"pynccl: work did not complete within {timeout}"
                    )
                time.sleep(1e-4)
        current = torch.cuda.current_stream(self._device.index)
        current.wait_event(event)
        if self._sync_host and not current.is_capturing():
            event.synchronize()
            self._check()
        return True

    def synchronize(self) -> None:
        self.wait()

    def is_completed(self) -> bool:
        try:
            self._check()
        except dist.DistBackendError:
            return True
        if self._error is not None:
            return True
        return self._event is not None and self._event.query()

    def result(self) -> list[torch.Tensor]:
        return self._result

    def get_future(self) -> torch.futures.Future[list[torch.Tensor]]:
        fut: torch.futures.Future[list[torch.Tensor]] = torch.futures.Future(
            devices=[self._device]
        )
        if self._error is not None:
            # pyrefly: ignore [bad-argument-type]
            fut.set_exception(self._error)
        elif self._event is None:
            self._futures.append(fut)
        else:
            self._complete(fut)
        return fut

    def _launched(self, event: torch.cuda.Event, stream: torch.cuda.Stream) -> None:
        self._event, self._stream = event, stream
        for fut in self._futures:
            self._complete(fut)
        self._futures.clear()

    def _failed(self, error: BaseException) -> None:
        self._error = error
        for fut in self._futures:
            # pyrefly: ignore [bad-argument-type]
            fut.set_exception(error)
        self._futures.clear()

    def _complete(self, fut: torch.futures.Future[list[torch.Tensor]]) -> None:
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            fut.set_result(self._result)

    def _recorded(self) -> torch.cuda.Event:
        if self._event is None:
            raise RuntimeError(
                "pynccl: this op is in an open coalescing batch; wait on the "
                "work returned by end_coalescing"
            )
        return self._event
