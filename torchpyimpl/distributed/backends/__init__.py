# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchpyimpl.distributed.backends.nccl import (
    NCCLBackend,
    NCCLOptions,
    register as _register_nccl,
)
from torchpyimpl.distributed.backends.nvls import (
    NVLSBackend,
    NVLSOptions,
    register as _register_nvls,
)


def register_backends() -> None:
    _register_nccl()
    _register_nvls()


__all__ = [
    "NCCLBackend",
    "NCCLOptions",
    "NVLSBackend",
    "NVLSOptions",
    "register_backends",
]
