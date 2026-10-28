# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed.backends._compat import BackendBase
from torchpyimpl.distributed.backends.nccl._bootstrap import (
    create_communicator,
    destroy_communicator,
    resolve_device,
)
from torchpyimpl.distributed.backends.nccl._options import (
    BACKEND_NAME,
    nccl_config,
    NCCLOptions,
)


if TYPE_CHECKING:
    import nccl.core as nccl
    from torch._C._distributed_c10d import _DistributedBackendOptions


class NCCLBackend(BackendBase):
    def __init__(
        self,
        store: dist.Store,
        rank: int,
        size: int,
        options: NCCLOptions,
        device: torch.device,
        *,
        comm: nccl.Communicator | None = None,
    ) -> None:
        super().__init__(rank, size)
        self._options = options
        self._device = device
        if comm is None:
            comm = create_communicator(
                store, rank, size, device, options.config, options._timeout
            )
        self._comm = comm

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(rank={self.rank()}, size={self.size()}, "
            f"device={self._device}, comm=0x{self.comm_ptr:x})"
        )

    @property
    def options(self) -> NCCLOptions:
        return self._options

    def getBackendName(self) -> str:
        return BACKEND_NAME

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def comm(self) -> nccl.Communicator:
        return self._comm

    @property
    def comm_ptr(self) -> int:
        return self._comm.ptr

    def shutdown(self) -> None:
        destroy_communicator(self._comm, self._device, self._options._timeout)

    def abort(self) -> None:
        if self._comm.is_valid:
            with torch.cuda.device(self._device):
                self._comm.abort()


def _backend_options(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> NCCLOptions:
    if pg_options is not None and not isinstance(pg_options, BackendBase.Options):
        raise TypeError(
            f"pynccl pg_options must be NCCLOptions, got {type(pg_options).__name__}"
        )
    if getattr(pg_options, "enable_reconfigure", False):
        raise NotImplementedError("pynccl does not support enable_reconfigure")
    options = NCCLOptions(
        nccl_config(getattr(pg_options, "config", None)),
        is_high_priority_stream=getattr(pg_options, "is_high_priority_stream", False),
        timeout=dist_opts.timeout,
    )
    options.global_ranks_in_group = dist_opts.global_ranks_in_group
    options.group_name = dist_opts.group_id
    return options


def _create_backend(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> NCCLBackend:
    return NCCLBackend(
        dist_opts.store,
        dist_opts.group_rank,
        dist_opts.group_size,
        _backend_options(dist_opts, pg_options),
        resolve_device(dist_opts),
    )


def register() -> None:
    if BACKEND_NAME in dist.Backend.backend_list:
        return
    dist.Backend.register_backend(
        BACKEND_NAME, _create_backend, extended_api=True, devices=["cuda"]
    )
