# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import nccl.core as nccl
import torch
import torch.distributed as dist
from nccl.bindings.nccl import NCCLError, Result
from torch._C._distributed_c10d import ErrorType

from torchpyimpl.distributed.backends._compat import BackendBase
from torchpyimpl.distributed.backends.nccl._bootstrap import (
    create_communicator,
    destroy_communicator,
    resolve_device,
    wait_ready,
)
from torchpyimpl.distributed.backends.nccl._options import (
    BACKEND_NAME,
    nccl_config,
    NCCLOptions,
)
from torchpyimpl.distributed.backends.nccl._types import (
    check_tensor,
    nccl_view,
    single_tensor,
    to_nccl_reduce_op,
)
from torchpyimpl.distributed.backends.nccl._watchdog import Failure, watch
from torchpyimpl.distributed.backends.nccl._work import NCCLWork


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import timedelta

    from torch._C._distributed_c10d import (
        _DistributedBackendOptions,
        AllreduceOptions,
        BarrierOptions,
        BroadcastOptions,
        GatherOptions,
        ReduceOptions,
        ScatterOptions,
    )

    from torchpyimpl.distributed.backends.nccl._types import NcclReduceOp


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
        self._blocking = options.config is None or options.config.blocking is not False
        self._stream = torch.cuda.Stream(
            device=device, priority=-1 if options.is_high_priority_stream else 0
        )
        self._barrier_buf = torch.zeros(1, device=device)
        self._failure = Failure(self.abort)
        self._seq = 0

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

    def get_error(self) -> ErrorType:
        return self._failure.kind

    def set_timeout(self, timeout: timedelta) -> None:
        self._options._timeout = timeout

    def _single(self, tensors: Sequence[torch.Tensor], op: str) -> torch.Tensor:
        tensor = single_tensor(tensors, op)
        check_tensor(tensor, self._device)
        return tensor

    def _peer_tensors(
        self, tensors: Sequence[torch.Tensor], like: torch.Tensor, op: str
    ) -> list[torch.Tensor]:
        if len(tensors) != self.size():
            raise ValueError(
                f"pynccl {op} expects {self.size()} tensors, one per rank, got "
                f"{len(tensors)}"
            )
        for t in tensors:
            check_tensor(t, self._device)
            if t.dtype != like.dtype or t.numel() != like.numel():
                raise ValueError(
                    f"pynccl {op}: every tensor must match the {like.dtype} input "
                    f"of {like.numel()} elements, got {t.dtype} with {t.numel()}"
                )
        return list(tensors)

    def _op_stream(self, async_op: bool) -> torch.cuda.Stream:
        current = torch.cuda.current_stream(self._device)
        if not async_op:
            return current
        self._stream.wait_stream(current)
        return self._stream

    def _launch(
        self,
        op: str,
        async_op: bool,
        enqueue: Callable[[int], None],
        tensors: Sequence[torch.Tensor],
        *,
        reduce_op: NcclReduceOp | None = None,
        result: list[torch.Tensor] | None = None,
        sync_host: bool = False,
        timeout: timedelta | None = None,
    ) -> NCCLWork:
        self._failure.check()
        if timeout is None or timeout.total_seconds() <= 0:
            timeout = self._options._timeout
        self._seq += 1
        seq = self._seq
        stream = self._op_stream(async_op)
        try:
            with torch.cuda.device(self._device), torch.cuda.stream(stream):
                enqueue(stream.cuda_stream)
                if not self._blocking:
                    wait_ready(self._comm, timeout)
                watch(self._failure, lambda: self._describe(op, seq), timeout)
        except NCCLError as e:
            msg = f"{self._describe(op, seq)} failed: {e}"
            if e.status not in (Result.InvalidArgument, Result.InvalidUsage):
                remote = e.status == Result.RemoteError
                kind = ErrorType.REMOTE_ERROR if remote else ErrorType.COMM_ERROR
                self._failure.fail(kind, msg)
            raise dist.DistBackendError(msg) from e
        except dist.DistBackendError as e:
            self._failure.fail(ErrorType.COMM_ERROR, str(e))
            raise
        finally:
            if reduce_op is not None:
                reduce_op.close()
        if stream is self._stream:
            for t in tensors:
                t.record_stream(stream)
            if reduce_op is not None and reduce_op.scalar is not None:
                reduce_op.scalar.record_stream(stream)
        return NCCLWork(
            self._device,
            stream,
            result if result is not None else [],
            self._failure.check,
            sync_host=sync_host,
        )

    def _describe(self, op: str, seq: int) -> str:
        return (
            f"pynccl {op} #{seq} on rank {self.rank()} of group "
            f"{self._options.group_name!r}"
        )

    def allreduce(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceOptions
    ) -> NCCLWork:
        tensor = self._single(tensors, "allreduce")
        buf = nccl_view(tensor)
        op = to_nccl_reduce_op(self._comm, opts.reduceOp, tensor)
        return self._launch(
            "allreduce",
            opts.asyncOp,
            lambda s: self._comm.allreduce(buf, buf, op.op, stream=s),
            (tensor,),
            reduce_op=op,
            result=[tensor],
            timeout=opts.timeout,
        )

    def barrier(self, opts: BarrierOptions) -> NCCLWork:
        buf = self._barrier_buf
        return self._launch(
            "barrier",
            opts.asyncOp,
            lambda s: self._comm.allreduce(buf, buf, nccl.SUM, stream=s),
            (buf,),
            sync_host=True,
            timeout=opts.timeout,
        )

    def broadcast(
        self, tensors: Sequence[torch.Tensor], opts: BroadcastOptions
    ) -> NCCLWork:
        tensor = self._single(tensors, "broadcast")
        buf, root = nccl_view(tensor), opts.rootRank
        return self._launch(
            "broadcast",
            opts.asyncOp,
            lambda s: self._comm.broadcast(buf, buf, root, stream=s),
            (tensor,),
            result=[tensor],
            timeout=opts.timeout,
        )

    def reduce(self, tensors: Sequence[torch.Tensor], opts: ReduceOptions) -> NCCLWork:
        tensor = self._single(tensors, "reduce")
        buf, root = nccl_view(tensor), opts.rootRank
        op = to_nccl_reduce_op(self._comm, opts.reduceOp, tensor)
        return self._launch(
            "reduce",
            opts.asyncOp,
            lambda s: self._comm.reduce(buf, buf, op.op, root=root, stream=s),
            (tensor,),
            reduce_op=op,
            result=[tensor],
            timeout=opts.timeout,
        )

    def gather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: GatherOptions,
    ) -> NCCLWork:
        inp = self._single(input_tensors, "gather")
        root = opts.rootRank
        outputs = self._root_tensors(output_tensors, inp, root, "gather")

        def enqueue(s: int) -> None:
            with nccl.group():
                if self.rank() != root:
                    self._comm.send(nccl_view(inp), root, stream=s)
                    return
                for peer, out in enumerate(outputs):
                    if peer == root:
                        out.copy_(inp)
                    else:
                        self._comm.recv(nccl_view(out), peer, stream=s)

        return self._launch(
            "gather",
            opts.asyncOp,
            enqueue,
            (inp, *outputs),
            result=outputs,
            timeout=opts.timeout,
        )

    def gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: GatherOptions
    ) -> NCCLWork:
        check_tensor(input, self._device)
        root = opts.rootRank
        if self.rank() == root:
            check_tensor(output, self._device)
            if (
                output.dtype != input.dtype
                or output.numel() != self.size() * input.numel()
            ):
                raise ValueError(
                    "pynccl gather_single: output must have the input's dtype and "
                    "world_size times its elements"
                )
        send, recv = nccl_view(input), nccl_view(output)
        return self._launch(
            "gather_single",
            opts.asyncOp,
            lambda s: self._comm.gather(send, recv, root=root, stream=s),
            (input, output),
            result=[output],
            timeout=opts.timeout,
        )

    def scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ScatterOptions,
    ) -> NCCLWork:
        out = self._single(output_tensors, "scatter")
        root = opts.rootRank
        inputs = self._root_tensors(input_tensors, out, root, "scatter")

        def enqueue(s: int) -> None:
            with nccl.group():
                if self.rank() != root:
                    self._comm.recv(nccl_view(out), root, stream=s)
                    return
                for peer, t in enumerate(inputs):
                    if peer == root:
                        out.copy_(t)
                    else:
                        self._comm.send(nccl_view(t), peer, stream=s)

        return self._launch(
            "scatter",
            opts.asyncOp,
            enqueue,
            (out, *inputs),
            result=[out],
            timeout=opts.timeout,
        )

    def _root_tensors(
        self,
        lists: Sequence[Sequence[torch.Tensor]],
        like: torch.Tensor,
        root: int,
        op: str,
    ) -> list[torch.Tensor]:
        if self.rank() != root:
            if any(lists):
                raise ValueError(f"pynccl {op}: only the root rank takes a tensor list")
            return []
        if len(lists) != 1:
            raise ValueError(f"pynccl {op} expects one tensor list on the root rank")
        return self._peer_tensors(lists[0], like, op)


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
