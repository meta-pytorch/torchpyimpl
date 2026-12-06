# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from torchpyimpl.distributed.backends.pyccl import (
    PycclBackend,
    register as _register_pyccl,
)


def register_backends() -> None:
    _register_pyccl()


__all__ = ["PycclBackend", "register_backends"]
