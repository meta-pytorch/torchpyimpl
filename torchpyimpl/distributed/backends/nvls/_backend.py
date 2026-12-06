# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed.backends.nccl._backend import _create_backend, NCCLBackend
from torchpyimpl.distributed.backends.nvls._buffers import create_workspace, Workspace
from torchpyimpl.distributed.backends.nvls._options import check_provider, NVLSOptions


if TYPE_CHECKING:
    import nccl.core as nccl
    from torch._C._distributed_c10d import _DistributedBackendOptions

    from torchpyimpl.distributed.backends._compat import BackendBase
    from torchpyimpl.distributed.backends.nccl._options import NCCLOptions


logger: logging.Logger = logging.getLogger(__name__)

BACKEND_NAME = "nvls"

_WORKSPACE_BYTES = 4 << 20

_warned_no_multicast = False


class NVLSBackend(NCCLBackend):
    def __init__(
        self,
        store: dist.Store | None,
        rank: int,
        size: int,
        options: NCCLOptions,
        device: torch.device,
        *,
        comm: nccl.Communicator | None = None,
        provider: str | None = None,
    ) -> None:
        provider = provider or getattr(options, "provider", None) or "cuda"
        self._provider = check_provider(provider)
        options = NVLSOptions.of(options, self._provider)
        super().__init__(store, rank, size, options, device, comm=comm)
        self._workspace: Workspace | None = None
        self._workspace_state = "unset"
        self._group: weakref.ref[dist.ProcessGroup] | None = None

    def getBackendName(self) -> str:
        return BACKEND_NAME

    @property
    def provider(self) -> str:
        return self._provider

    @classmethod
    def _options_for(cls, options: NCCLOptions, pg_options: object) -> NVLSOptions:
        provider = getattr(pg_options, "provider", None) or _default_provider()
        return NVLSOptions.of(options, provider)

    def _derive_options(
        self, ranks: list[int], opts: BackendBase.Options | None
    ) -> NVLSOptions:
        provider = getattr(opts, "provider", None) or self._provider
        return NVLSOptions.of(super()._derive_options(ranks, opts), provider)

    def workspace(self) -> Workspace | None:
        if self._workspace_state == "unset":
            if torch.cuda.is_current_stream_capturing():
                return None
            self._workspace_state = "creating"
            try:
                self._workspace = create_workspace(
                    self._process_group(),
                    self.device,
                    _WORKSPACE_BYTES,
                    self._provider,
                )
            finally:
                self._workspace_state = "ready"
            if self._workspace is None:
                _warn_no_multicast()
        return self._workspace

    def _process_group(self) -> dist.ProcessGroup:
        group = self._group() if self._group is not None else None
        if group is None:
            group = self._find_group()
            self._group = weakref.ref(group)
        return group

    def _find_group(self) -> dist.ProcessGroup:
        for group in list(dist.distributed_c10d._world.pg_map):
            try:
                backend = dist.get_backend_impl(group, self.device)
            except RuntimeError:
                continue
            if backend is self:
                return group
        raise RuntimeError("nvls: this backend belongs to no process group")

    def shutdown(self) -> None:
        self._workspace = None
        super().shutdown()


def _warn_no_multicast() -> None:
    global _warned_no_multicast
    if not _warned_no_multicast:
        _warned_no_multicast = True
        logger.warning(
            "nvls: these GPUs share no multicast memory, so nvls runs every op "
            "as pynccl"
        )


def _default_provider() -> str | None:
    if not dist.is_initialized():
        return None
    try:
        backend = dist.get_backend_impl()
    except RuntimeError:
        return None
    return backend.provider if isinstance(backend, NVLSBackend) else None


def _create(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> NVLSBackend | None:
    backend = _create_backend(NVLSBackend, dist_opts, pg_options)
    group = getattr(dist_opts, "process_group", None)
    if isinstance(backend, NVLSBackend) and group is not None:
        backend._group = weakref.ref(group)
    return backend


def register() -> None:
    if BACKEND_NAME in dist.Backend.backend_list:
        return
    dist.Backend.register_backend(
        BACKEND_NAME, _create, extended_api=True, devices=["cuda"]
    )
