# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from torchpyimpl.distributed.comms.pyccl._communicator import Communicator
    from torchpyimpl.distributed.comms.pyccl._one_sided import Window
    from torchpyimpl.distributed.comms.pyccl._status import PycclError


def __getattr__(name: str) -> object:
    if name == "Communicator":
        from torchpyimpl.distributed.comms.pyccl._communicator import Communicator

        return Communicator
    if name == "PycclError":
        from torchpyimpl.distributed.comms.pyccl._status import PycclError

        return PycclError
    if name == "Window":
        from torchpyimpl.distributed.comms.pyccl._one_sided import Window

        return Window
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["Communicator", "PycclError", "Window"]
