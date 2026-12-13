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


_PYCCL_EXPORTS = frozenset({"PyCCLBackend", "PyCCLOptions"})


def __getattr__(name: str) -> object:
    if name in _PYCCL_EXPORTS:
        from torchpyimpl.distributed.backends import pyccl

        return getattr(pyccl, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_backends() -> None:
    from torchpyimpl.distributed.backends.pyccl import register as register_pyccl

    _register_nccl()
    register_pyccl()


__all__ = [
    "NCCLBackend",
    "NCCLOptions",
    "PyCCLBackend",
    "PyCCLOptions",
    "register_backends",
]
