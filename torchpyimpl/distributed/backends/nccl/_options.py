# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.distributed.constants import default_pg_nccl_timeout

from torchpyimpl.distributed.backends._compat import BackendBase


if TYPE_CHECKING:
    from datetime import timedelta

    import nccl.core as nccl


BACKEND_NAME = "pynccl"


class NCCLOptions(BackendBase.Options):
    def __init__(
        self,
        config: nccl.NCCLConfig | None = None,
        *,
        is_high_priority_stream: bool = False,
        timeout: timedelta | None = None,
    ) -> None:
        super().__init__(BACKEND_NAME, timeout or default_pg_nccl_timeout)
        self.config = config
        self.is_high_priority_stream = is_high_priority_stream

    def __repr__(self) -> str:
        return (
            f"NCCLOptions(config={self.config!r}, "
            f"is_high_priority_stream={self.is_high_priority_stream}, "
            f"timeout={self._timeout})"
        )
