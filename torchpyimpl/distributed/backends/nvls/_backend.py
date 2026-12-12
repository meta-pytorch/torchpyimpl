# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
import time
import weakref
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed.backends.nccl._backend import (
    _batchable,
    _create_backend,
    _SHRINK_ABORT,
    NCCLBackend,
)
from torchpyimpl.distributed.backends.nvls._buffers import create_workspace, Workspace
from torchpyimpl.distributed.backends.nvls._model import IN_PLACE, PerfModel
from torchpyimpl.distributed.backends.nvls._options import check_provider, NVLSOptions
from torchpyimpl.distributed.backends.nvls.kernels._ptx import DTYPES, VEC_BYTES
from torchpyimpl.distributed.backends.nvls.kernels.allreduce import one_shot_all_reduce
from torchpyimpl.distributed.backends.nvls.kernels.ht import (
    reduce_scatter,
    two_shot_all_reduce,
    two_shot_all_reduce_symmetric,
)
from torchpyimpl.distributed.backends.nvls.kernels.ll import (
    ll_all_gather,
    ll_all_reduce,
    ll_slot_bytes,
)
from torchpyimpl.distributed.symmetric_memory._api import find_rendezvous


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import timedelta
    from typing import Self

    import nccl.core as nccl
    from torch._C._distributed_c10d import (
        _DistributedBackendOptions,
        AllgatherOptions,
        AllreduceOptions,
        ReduceScatterOptions,
    )

    from torchpyimpl.distributed.backends._compat import BackendBase
    from torchpyimpl.distributed.backends.nccl._options import NCCLOptions
    from torchpyimpl.distributed.backends.nccl._work import NCCLWork


logger: logging.Logger = logging.getLogger(__name__)

BACKEND_NAME = "nvls"

_WORKSPACE_BYTES = 4 << 20
_MAX_VECS = 1 << 30

_RedOpType = dist.ReduceOp.RedOpType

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
        self._nvls_stream: torch.cuda.Stream | None = None
        self._nvls_done = torch.cuda.Event()
        self._group: weakref.ref[dist.ProcessGroup] | None = None
        self._model = PerfModel.from_env()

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

    @_batchable
    def allreduce(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceOptions
    ) -> NCCLWork:
        tensor = self._single(tensors, "allreduce")
        op = opts.reduceOp
        op = op if isinstance(op, _RedOpType) else op.op
        nbytes = tensor.numel() * tensor.element_size()
        ws = None
        if (
            self._batch is None
            and op == dist.ReduceOp.SUM
            and tensor.dtype in DTYPES
            and nbytes > 0
            and nbytes % VEC_BYTES == 0
        ):
            ws = self.workspace()
        if ws is None:
            return super().allreduce(tensors, opts)
        candidates = self._candidates("allreduce", nbytes, ws)
        mc_ptr = self._symmetric("allreduce", nbytes, candidates, tensor)
        algo = self._model.choose("allreduce", nbytes, candidates)
        if algo == "nccl":
            return super().allreduce(tensors, opts)
        timeout_ns = self._trap_after_ns(opts.timeout)
        if algo == "two_shot_symmetric":

            def in_place(stream: int) -> None:
                two_shot_all_reduce_symmetric(
                    tensor.data_ptr(),
                    mc_ptr,
                    nbytes,
                    tensor.dtype,
                    ws,
                    rank=self.rank(),
                    world_size=self.size(),
                    device=self.device.index,
                    stream=stream,
                    timeout_ns=timeout_ns,
                )

            return self._nvls_launch("allreduce", opts, in_place, tensor)
        all_reduce = {
            "ll": ll_all_reduce,
            "one_shot": one_shot_all_reduce,
            "two_shot": two_shot_all_reduce,
        }[algo]

        def kernel(stream: int) -> None:
            aligned = tensor.data_ptr() % VEC_BYTES == 0
            buf = tensor if aligned else tensor.clone()
            all_reduce(
                buf.data_ptr(),
                buf.data_ptr(),
                nbytes,
                tensor.dtype,
                ws,
                rank=self.rank(),
                world_size=self.size(),
                device=self.device.index,
                stream=stream,
                timeout_ns=timeout_ns,
            )
            if not aligned:
                tensor.copy_(buf)

        return self._nvls_launch("allreduce", opts, kernel, tensor)

    @_batchable
    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: AllgatherOptions
    ) -> NCCLWork:
        self._check_sharded(output, input, "all_gather_single")
        nbytes = input.numel() * input.element_size()
        ws = None
        if self._batch is None and nbytes > 0 and nbytes % VEC_BYTES == 0:
            ws = self.workspace()
        if (
            ws is None
            or self._model.choose(
                "all_gather", nbytes, self._candidates("all_gather", nbytes, ws)
            )
            == "nccl"
        ):
            return super().all_gather_single(output, input, opts)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            src = input if input.data_ptr() % VEC_BYTES == 0 else input.clone()
            aligned = output.data_ptr() % VEC_BYTES == 0
            dst = output if aligned else torch.empty_like(output)
            ll_all_gather(
                src.data_ptr(),
                dst.data_ptr(),
                nbytes,
                ws,
                rank=self.rank(),
                world_size=self.size(),
                device=self.device.index,
                stream=stream,
                timeout_ns=timeout_ns,
            )
            if not aligned:
                output.copy_(dst)

        return self._nvls_launch("all_gather_single", opts, kernel, input, output)

    @_batchable
    def reduce_scatter_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: ReduceScatterOptions
    ) -> NCCLWork:
        self._check_sharded(input, output, "reduce_scatter_single")
        op = opts.reduceOp
        op = op if isinstance(op, _RedOpType) else op.op
        nbytes = output.numel() * output.element_size()
        ws = None
        if (
            self._batch is None
            and op == dist.ReduceOp.SUM
            and output.dtype in DTYPES
            and nbytes > 0
            and nbytes % VEC_BYTES == 0
        ):
            ws = self.workspace()
        if ws is None:
            return super().reduce_scatter_single(output, input, opts)
        candidates = self._candidates("reduce_scatter", nbytes, ws)
        mc_ptr = self._symmetric("reduce_scatter", nbytes, candidates, input)
        algo = self._model.choose("reduce_scatter", nbytes, candidates)
        if algo == "nccl":
            return super().reduce_scatter_single(output, input, opts)
        mc_ptr = mc_ptr if algo == "symmetric" else 0
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            aligned_in = mc_ptr or input.data_ptr() % VEC_BYTES == 0
            src = input if aligned_in else input.clone()
            aligned = output.data_ptr() % VEC_BYTES == 0
            dst = output if aligned else torch.empty_like(output)
            reduce_scatter(
                src.data_ptr(),
                mc_ptr,
                dst.data_ptr(),
                nbytes,
                output.dtype,
                ws,
                rank=self.rank(),
                world_size=self.size(),
                device=self.device.index,
                stream=stream,
                timeout_ns=timeout_ns,
            )
            if not aligned:
                output.copy_(dst)

        return self._nvls_launch("reduce_scatter_single", opts, kernel, input, output)

    def _nvls_launch(
        self,
        op: str,
        opts: AllreduceOptions | AllgatherOptions | ReduceScatterOptions,
        kernel: Callable[[int], None],
        *tensors: torch.Tensor,
    ) -> NCCLWork:
        def enqueue(stream: int) -> None:
            current = torch.cuda.current_stream()
            last = self._nvls_stream
            capturing = torch.cuda.is_current_stream_capturing()
            if last is not None and last != current and not capturing:
                current.wait_stream(last)
            self._nvls_stream = current
            kernel(stream)
            self._nvls_done.record(current)

        return self._launch(
            op,
            opts.asyncOp,
            enqueue,
            tensors,
            result=[tensors[-1]],
            timeout=opts.timeout,
        )

    def _trap_after_ns(self, timeout: timedelta) -> int:
        if timeout.total_seconds() <= 0:
            timeout = self._options._timeout
        return int((2 * timeout.total_seconds() + 60) * 1e9)

    def _release_kernels(self) -> None:
        if self._workspace is None:
            return
        self._workspace.abort()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            try:
                if self._nvls_done.query():
                    return
            except RuntimeError:
                return
            time.sleep(1e-3)

    def _abort_comm(self) -> None:
        self._release_kernels()
        super()._abort_comm()

    def shrink(
        self,
        ranks_to_exclude: Sequence[int],
        shrink_flags: int = 0,
        opts_override: BackendBase.Options | None = None,
    ) -> Self:
        if shrink_flags & _SHRINK_ABORT:
            self._release_kernels()
        return super().shrink(ranks_to_exclude, shrink_flags, opts_override)

    def _candidates(self, op: str, nbytes: int, ws: Workspace) -> list[str]:
        fits_ll = nbytes <= ll_slot_bytes(ws, self.size())
        if op == "allreduce":
            staged = ["one_shot", "two_shot"] if nbytes <= ws.nbytes else []
            return ["nccl", *(["ll"] if fits_ll else []), *staged]
        if op == "all_gather":
            return ["nccl", "ll"] if fits_ll else ["nccl"]
        fits = self.size() * nbytes <= ws.nbytes
        return ["nccl", "staged"] if fits else ["nccl"]

    def _symmetric(
        self, op: str, nbytes: int, candidates: list[str], tensor: torch.Tensor
    ) -> int:
        model, algo = self._model, IN_PLACE[op]
        best = min(model.cost(op, a, nbytes) for a in candidates)
        if model.forced.get(op) != algo and model.cost(op, algo, nbytes) >= best:
            return 0
        mc_ptr = self._multicast_address(tensor)
        if mc_ptr:
            candidates.append(algo)
        return mc_ptr

    def _multicast_address(self, tensor: torch.Tensor) -> int:
        nbytes = tensor.numel() * tensor.element_size()
        if tensor.data_ptr() % VEC_BYTES or nbytes // VEC_BYTES > _MAX_VECS:
            return 0
        handle = find_rendezvous(tensor, self._process_group())
        return 0 if handle is None else handle.multicast_ptr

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
