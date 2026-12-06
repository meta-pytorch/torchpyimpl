# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from torchpyimpl.distributed.backends.nccl._backend import (
    NCCLBackend,
    register_backend_class,
)


BACKEND_NAME = "nvls"


class NVLSBackend(NCCLBackend):
    def getBackendName(self) -> str:
        return BACKEND_NAME


def register() -> None:
    register_backend_class(BACKEND_NAME, NVLSBackend)
