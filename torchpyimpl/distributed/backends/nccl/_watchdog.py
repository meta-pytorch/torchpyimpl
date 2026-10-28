# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

import torch.distributed as dist
from torch._C._distributed_c10d import ErrorType
from torch.distributed._watchdog import stream_timeout


if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import timedelta


logger: logging.Logger = logging.getLogger(__name__)


class Failure:
    def __init__(self, abort: Callable[[], None]) -> None:
        self._abort = abort
        self._lock = threading.Lock()
        self.kind: ErrorType = ErrorType.SUCCESS
        self.message = ""

    def fail(self, kind: ErrorType, message: str) -> None:
        with self._lock:
            if self.kind != ErrorType.SUCCESS:
                return
            self.kind, self.message = kind, message
        logger.error("%s; aborting the communicator", message)
        self._abort()

    def check(self) -> None:
        if self.kind != ErrorType.SUCCESS:
            raise dist.DistBackendError(self.message)


def watch(failure: Failure, describe: Callable[[], str], timeout: timedelta) -> None:
    def on_timeout() -> None:
        failure.fail(
            ErrorType.TIMEOUT, f"{describe()} did not complete within {timeout}"
        )

    stream_timeout(timeout, on_timeout)
