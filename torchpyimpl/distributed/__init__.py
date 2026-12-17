# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Distributed subsystems."""

_BACKEND_EXPORTS = frozenset(
    {"NCCLBackend", "NCCLOptions", "PyCCLBackend", "PyCCLOptions"}
)


def __getattr__(name: str) -> object:
    if name in _BACKEND_EXPORTS:
        from torchpyimpl.distributed import backends

        return getattr(backends, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["NCCLBackend", "NCCLOptions", "PyCCLBackend", "PyCCLOptions"]
