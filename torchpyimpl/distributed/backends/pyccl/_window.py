# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch._C._distributed_c10d import WindowAccessType, WindowAttr

from torchpyimpl.distributed.backends.pyccl._backend import PycclBackend
from torchpyimpl.distributed.backends.pyccl._types import check_tensor
from torchpyimpl.distributed.symmetric_memory._api import _peer_tensor


if TYPE_CHECKING:
    from torch._C._distributed_c10d import PutOptions, SignalOptions, WaitSignalOptions

    from torchpyimpl.distributed.backends.pyccl._work import PycclWork
    from torchpyimpl.distributed.comms.pyccl._one_sided import Window


SIGNAL: int = 0


class PycclWindow:
    def __init__(
        self, backend: PycclBackend, tensor: torch.Tensor | None = None
    ) -> None:
        self._backend = backend
        self._window: Window | None = None
        if tensor is not None:
            self.tensor_register(tensor)

    @property
    def tensor(self) -> torch.Tensor | None:
        return None if self._window is None else self._window.tensor

    def tensor_register(self, tensor: torch.Tensor, owning: bool = True) -> None:
        if self._window is not None:
            raise RuntimeError(
                "pyccl window: the window has a tensor. Call tensor_deregister first"
            )
        check_tensor(tensor, self._backend.device, "tensor_register")
        self._window = self._backend.communicator.register_window(tensor)

    def tensor_deregister(self) -> None:
        window = self._registered("tensor_deregister")
        self._backend.communicator.deregister_window(window)
        self._window = None

    def put(
        self,
        tensor: torch.Tensor,
        dst_rank: int,
        target_offset_nelems: int,
        async_op: bool,
        opts: PutOptions | None = None,
    ) -> PycclWork:
        window = self._registered("put")
        self._check_options("put", opts)
        check_tensor(tensor, self._backend.device, "put")
        target = window.tensor
        if tensor.dtype != target.dtype:
            raise TypeError(
                f"pyccl window put: the tensor has dtype {tensor.dtype}, but the "
                f"window has dtype {target.dtype}"
            )
        offset = target_offset_nelems * target.element_size()
        comm = self._backend.communicator
        return self._backend._launch(
            async_op,
            lambda: comm.put_signal(tensor, dst_rank, window, offset, SIGNAL),
            [tensor],
        )

    def signal(
        self, peer_rank: int, async_op: bool, opts: SignalOptions | None = None
    ) -> PycclWork:
        self._check_options("signal", opts)
        comm = self._backend.communicator
        return self._backend._launch(
            async_op, lambda: comm.signal(peer_rank, SIGNAL), []
        )

    def wait_signal(
        self, peer_rank: int, async_op: bool, opts: WaitSignalOptions | None = None
    ) -> PycclWork:
        self._check_options("wait_signal", opts)
        comm = self._backend.communicator
        return self._backend._launch(
            async_op, lambda: comm.wait_signal([(peer_rank, SIGNAL, 1)]), []
        )

    def map_remote_tensor(self, rank: int) -> torch.Tensor:
        window = self._registered("map_remote_tensor")
        self._check_rank("map_remote_tensor", rank)
        tensor = window.tensor
        if rank == self._backend.rank():
            return tensor
        ptr = window.ptrs[rank]
        if not ptr:
            raise ValueError(
                f"pyccl window map_remote_tensor: rank {rank} is on a different "
                f"node. Only the windows of the ranks on this node have a mapping"
            )
        return _peer_tensor(
            ptr,
            tuple(tensor.shape),
            tensor.dtype,
            0,
            window.nbytes,
            tensor.device,
            "map_remote_tensor",
        )

    def get_attr(self, peer_rank: int) -> WindowAttr:
        self._check_rank("get_attr", peer_rank)
        attr = WindowAttr()
        attr.access_type = WindowAccessType.UNIFIED
        return attr

    def _registered(self, name: str) -> Window:
        if self._window is None:
            raise RuntimeError(
                f"pyccl window {name}: the window has no tensor. Call "
                f"tensor_register first"
            )
        return self._window

    def _check_rank(self, name: str, rank: int) -> None:
        size = self._backend.size()
        if not 0 <= rank < size:
            raise ValueError(
                f"pyccl window {name}: rank {rank} is not in a group of {size}"
            )

    def _check_options(
        self, name: str, opts: PutOptions | SignalOptions | WaitSignalOptions | None
    ) -> None:
        if opts is None:
            return
        if opts.hints:
            raise ValueError(
                f"pyccl window {name}: pyccl takes no hints, got {dict(opts.hints)}"
            )
        timeout = self._backend.options._timeout
        if opts.timeout >= timedelta(0) and opts.timeout != timeout:
            raise ValueError(
                f"pyccl window {name}: the one-sided calls use the timeout of the "
                f"group ({timeout}). Do not give a different timeout, got "
                f"{opts.timeout}"
            )


def new_window(
    tensor: torch.Tensor | None = None, group: dist.ProcessGroup | None = None
) -> PycclWindow:
    pg = group or dist.distributed_c10d._get_default_group()
    device = pg.bound_device_id
    if device is None:
        device = (
            tensor.device
            if tensor is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
    backend = pg._get_backend(device)
    if not isinstance(backend, PycclBackend):
        raise TypeError(
            f"pyccl new_window: the group uses {type(backend).__name__} on "
            f"{device}, not PycclBackend"
        )
    return PycclWindow(backend, tensor)
