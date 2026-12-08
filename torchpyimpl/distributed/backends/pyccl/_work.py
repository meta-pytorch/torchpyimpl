# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from datetime import timedelta

import torch
import torch.distributed as dist


_NO_TIMEOUT = timedelta(0)


class PycclWork(dist.Work):
    def __init__(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
        event: torch.cuda.Event | None,
        result: list[torch.Tensor],
        *,
        sync_host: bool = False,
        source: int | None = None,
    ) -> None:
        super().__init__()
        self._device = device
        self._stream = stream
        self._event = event
        self._result = result
        self._sync_host = sync_host
        self._source = source
        self._futures: list[torch.futures.Future[list[torch.Tensor]]] = []

    def wait(self, timeout: timedelta = _NO_TIMEOUT) -> bool:
        event = self._recorded()
        if timeout > _NO_TIMEOUT:
            deadline = time.monotonic() + timeout.total_seconds()
            while not event.query():
                if time.monotonic() > deadline:
                    raise dist.DistBackendError(
                        f"pyccl: the work did not complete in {timeout}"
                    )
                time.sleep(1e-4)
        current = torch.cuda.current_stream(self._device.index)
        current.wait_event(event)
        if self._sync_host and not current.is_capturing():
            event.synchronize()
        return True

    def synchronize(self) -> None:
        self.wait()

    def is_completed(self) -> bool:
        return self._event is not None and self._event.query()

    def result(self) -> list[torch.Tensor]:
        return self._result

    def source_rank(self) -> int:
        if self._source is None:
            raise RuntimeError(
                "pyccl: source_rank needs the work of a receive from any source"
            )
        return self._source

    def get_future(self) -> torch.futures.Future[list[torch.Tensor]]:
        fut: torch.futures.Future[list[torch.Tensor]] = torch.futures.Future(
            devices=[self._device]
        )
        if self._event is None:
            self._futures.append(fut)
        else:
            self._complete(fut)
        return fut

    def launched(self, event: torch.cuda.Event, stream: torch.cuda.Stream) -> None:
        self._event, self._stream = event, stream
        for fut in self._futures:
            self._complete(fut)
        self._futures.clear()

    def _complete(self, fut: torch.futures.Future[list[torch.Tensor]]) -> None:
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            fut.set_result(self._result)

    def _recorded(self) -> torch.cuda.Event:
        if self._event is None:
            raise RuntimeError(
                "pyccl: this op is in an open coalescing window; wait on the "
                "work that end_coalescing returns"
            )
        return self._event
