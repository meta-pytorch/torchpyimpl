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
        result: list[torch.Tensor],
        check: Callable[[], None],
        *,
        sync_host: bool = False,
    ) -> None:
        super().__init__()
        self._device = device
        self._stream = stream
        self._event = torch.cuda.Event()
        self._event.record(stream)
        self._result = result
        self._check = check
        self._sync_host = sync_host

    def wait(self, timeout: timedelta = _NO_TIMEOUT) -> bool:
        self._check()
        if timeout > _NO_TIMEOUT:
            deadline = time.monotonic() + timeout.total_seconds()
            while not self._event.query():
                self._check()
                if time.monotonic() > deadline:
                    raise dist.DistBackendError(
                        f"pynccl: work did not complete within {timeout}"
                    )
                time.sleep(1e-4)
        current = torch.cuda.current_stream(self._device)
        current.wait_event(self._event)
        if self._sync_host and not current.is_capturing():
            self._event.synchronize()
            self._check()
        return True

    def synchronize(self) -> None:
        self.wait()

    def is_completed(self) -> bool:
        try:
            self._check()
        except dist.DistBackendError:
            return True
        return self._event.query()

    def result(self) -> list[torch.Tensor]:
        return self._result

    def get_future(self) -> torch.futures.Future[list[torch.Tensor]]:
        fut: torch.futures.Future[list[torch.Tensor]] = torch.futures.Future(
            devices=[self._device]
        )
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            fut.set_result(self._result)
        return fut
