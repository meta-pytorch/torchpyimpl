# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import functools
import logging
import threading
from dataclasses import dataclass, field
from typing import cast, TYPE_CHECKING

import nccl.core as nccl
import torch
import torch.distributed as dist
from nccl.bindings.nccl import NCCLError, Result
from torch._C import _distributed_c10d as c10d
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
from torchpyimpl.distributed.backends.nccl._watchdog import Failure, OpWatch
from torchpyimpl.distributed.backends.nccl._work import NCCLWork


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from datetime import timedelta
    from typing import Self

    from torch._C._distributed_c10d import (
        _DistributedBackendOptions,
        AllgatherOptions,
        AllreduceCoalescedOptions,
        AllreduceOptions,
        AllToAllOptions,
        BarrierOptions,
        BroadcastOptions,
        GatherOptions,
        ReduceOptions,
        ReduceScatterOptions,
        ScatterOptions,
    )

    from torchpyimpl.distributed.backends.nccl._types import NcclReduceOp


logger: logging.Logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _on_stream(device: int, stream: torch.cuda.Stream) -> Iterator[None]:
    prev_device = torch.cuda.current_device()
    if prev_device != device:
        torch.cuda.set_device(device)
    try:
        prev_stream = torch.cuda.current_stream(device)
        switch = prev_stream != stream
        if switch:
            torch.cuda.set_stream(stream)
        try:
            yield
        finally:
            if switch:
                torch.cuda.set_stream(prev_stream)
    finally:
        if prev_device != device:
            torch.cuda.set_device(prev_device)


@dataclass
class _Batch:
    streams: list[torch.cuda.Stream] = field(default_factory=list)
    ops: list[str] = field(default_factory=list)
    tensors: list[torch.Tensor] = field(default_factory=list)
    reduce_ops: list[NcclReduceOp] = field(default_factory=list)
    results: list[torch.Tensor] = field(default_factory=list)
    epilogues: list[tuple[torch.cuda.Stream, Callable[[], None]]] = field(
        default_factory=list
    )
    works: list[NCCLWork] = field(default_factory=list)
    error: Exception | None = None
    failed_op: str = ""


def _batchable[F: Callable[..., NCCLWork]](fn: F) -> F:
    @functools.wraps(fn)
    def op(self: NCCLBackend, *args: object, **kwargs: object) -> NCCLWork:
        batch = self._batch
        if batch is None:
            return fn(self, *args, **kwargs)
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:
            return self._defer(batch, fn.__name__, e)

    return cast("F", op)


def _raw(tensor: torch.Tensor) -> torch.Tensor:
    view = nccl_view(tensor)
    return view.as_strided((view.numel(),), (1,))


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    view = nccl_view(tensor)
    rows = tensor.size(0) if tensor.dim() else 1
    per_row = view.numel() // rows if rows else 0
    return view.as_strided((rows, per_row), (per_row, 1))


_SHRINK_ABORT = 0x01


class NCCLBackend(BackendBase):
    def __init__(
        self,
        store: dist.Store | None,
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
            if store is None:
                raise ValueError("pynccl: a store is required to create a communicator")
            comm = create_communicator(
                store, rank, size, device, options.config, options._timeout
            )
        self._comm = comm
        self._comm_lock = threading.RLock()
        self._free_lock = threading.RLock()
        blocking = None if options.config is None else options.config.blocking
        self._blocking = blocking is None or bool(blocking)
        self._stream = torch.cuda.Stream(
            device=device, priority=-1 if options.is_high_priority_stream else 0
        )
        self._barrier_buf = torch.zeros(1, device=device)
        self._failure = Failure(self._abort_comm, self._try_abort_comm)
        self._watch = OpWatch(
            self._failure, self._describe, device.index, self._async_error
        )
        self._seq = 0
        self._batch: _Batch | None = None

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
        failed = self._failure.kind != ErrorType.SUCCESS
        try:
            with self._comm_lock, self._free_lock:
                destroy_communicator(
                    self._comm, self._device, self._options._timeout, failed=failed
                )
        finally:
            self._watch.close()

    def abort(self) -> None:
        self._failure.mark(
            ErrorType.COMM_ERROR, f"pynccl: the communicator of {self} was aborted"
        )
        self._abort_comm()

    def _abort_comm(self) -> None:
        with self._free_lock:
            if self._comm.is_valid:
                with torch.cuda.device(self._device):
                    self._comm.abort()

    def _try_abort_comm(self) -> None:
        if not self._free_lock.acquire(blocking=False):
            logger.error(
                "pynccl: an NCCL call on %s is in progress; the process stops "
                "without an abort",
                self,
            )
            return
        try:
            self._abort_comm()
        finally:
            self._free_lock.release()

    def _check_comm(self) -> None:
        if not self._comm.is_valid:
            self._failure.check()
            raise dist.DistBackendError(
                f"pynccl: the communicator of {self} is shut down"
            )

    def _reduce_op(
        self, reduce_op: dist.ReduceOp | dist.ReduceOp.RedOpType, tensor: torch.Tensor
    ) -> NcclReduceOp:
        with self._free_lock:
            self._check_comm()
            return to_nccl_reduce_op(self._comm, reduce_op, tensor)

    def _async_error(self) -> tuple[ErrorType, str] | None:
        if not self._comm_lock.acquire(blocking=False):
            return None
        try:
            with self._free_lock:
                if not self._comm.is_valid:
                    return None
                state = self._comm.get_async_error()
                if state in (Result.Success, Result.InProgress):
                    return None
                reason = self._comm.get_last_error()
        finally:
            self._comm_lock.release()
        kind = (
            ErrorType.REMOTE_ERROR
            if state == Result.RemoteError
            else ErrorType.COMM_ERROR
        )
        return kind, f"pynccl: NCCL reported {state} on {self}: {reason}"

    def get_error(self) -> ErrorType:
        return self._failure.kind

    def set_timeout(self, timeout: timedelta) -> None:
        self._options._timeout = timeout

    @classmethod
    def _options_for(cls, options: NCCLOptions, pg_options: object) -> NCCLOptions:
        return options

    def _derive_options(
        self, ranks: list[int], opts: BackendBase.Options | None
    ) -> NCCLOptions:
        parent = self._options
        child = NCCLOptions(
            nccl_config(getattr(opts, "config", None)) or parent.config,
            is_high_priority_stream=getattr(
                opts, "is_high_priority_stream", parent.is_high_priority_stream
            ),
            timeout=opts._timeout if opts is not None else parent._timeout,
        )
        parent_global = parent.global_ranks_in_group
        child.global_ranks_in_group = (
            [parent_global[r] for r in ranks] if parent_global else ranks
        )
        child.group_name = opts.group_name if opts is not None else parent.group_name
        return child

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
        current = torch.cuda.current_stream(self._device.index)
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
        epilogue: Callable[[], None] | None = None,
    ) -> NCCLWork:
        self._failure.check()
        reduce_ops = [reduce_op] if reduce_op is not None else []
        epilogues = [epilogue] if epilogue is not None else []
        if self._batch is not None:
            return self._add_to_batch(
                self._batch,
                op,
                async_op,
                enqueue,
                tensors,
                reduce_ops,
                result,
                epilogues,
            )
        if timeout is None or timeout.total_seconds() <= 0:
            timeout = self._options._timeout
        seq = self._next_seq()
        stream = self._op_stream(async_op)
        with self._comm_lock, self._launching(op, seq, stream, reduce_ops):
            with self._free_lock:
                self._check_comm()
                enqueue(stream.cuda_stream)
            self._wait_ready(timeout)
            for e in epilogues:
                e()
        return self._complete(
            op, seq, stream, tensors, reduce_ops, result, sync_host, timeout
        )

    @property
    def supports_coalescing(self) -> bool:
        return True

    def start_coalescing(self) -> None:
        if self._batch is not None:
            raise RuntimeError("pynccl: start_coalescing called twice")
        nccl.group_start()
        self._comm_lock.acquire()
        self._free_lock.acquire()
        self._batch = _Batch()

    def end_coalescing(self) -> NCCLWork:
        batch = self._batch
        if batch is None:
            raise RuntimeError("pynccl: end_coalescing without start_coalescing")
        self._batch = None
        seq = self._next_seq()
        op = f"coalesced[{', '.join(batch.ops)}]"
        stream = self._stream
        timeout = self._options._timeout
        try:
            with self._launching(op, seq, stream, batch.reduce_ops):
                self._end_group()
                self._wait_ready(timeout)
                for s, e in batch.epilogues:
                    with _on_stream(self._device.index, s):
                        e()
                for s in batch.streams:
                    stream.wait_stream(s)
        except BaseException as e:
            error = e if batch.error is None else self._batch_error(batch)
            for pending in batch.works:
                pending._failed(error)
            if error is e:
                raise
            raise error from e
        finally:
            self._comm_lock.release()
        work = self._complete(
            op,
            seq,
            stream,
            batch.tensors,
            batch.reduce_ops,
            batch.results,
            False,
            timeout,
        )
        if batch.error is not None:
            error = self._batch_error(batch)
            for pending in batch.works:
                pending._failed(error)
            raise error
        for pending in batch.works:
            pending._launched(work._recorded(), stream)
        return work

    def _add_to_batch(
        self,
        batch: _Batch,
        op: str,
        async_op: bool,
        enqueue: Callable[[int], None],
        tensors: Sequence[torch.Tensor],
        reduce_ops: list[NcclReduceOp],
        result: list[torch.Tensor] | None,
        epilogues: list[Callable[[], None]],
    ) -> NCCLWork:
        batch.reduce_ops += reduce_ops
        if batch.error is not None:
            return self._defer(batch, op, None)
        stream = self._op_stream(async_op)
        try:
            self._check_comm()
            with _on_stream(self._device.index, stream):
                enqueue(stream.cuda_stream)
        except Exception as e:
            return self._defer(batch, op, e)
        except BaseException as e:
            self._batch = None
            with contextlib.suppress(NCCLError):
                self._end_group()
            self._comm_lock.release()
            with self._free_lock:
                for r in batch.reduce_ops:
                    r.close()
            msg = f"pynccl {op} failed in a coalescing batch: {e!r}"
            self._failure.fail(ErrorType.COMM_ERROR, msg)
            for pending in batch.works:
                pending._failed(e)
            raise
        if stream not in batch.streams:
            batch.streams.append(stream)
        batch.ops.append(op)
        batch.tensors += tensors
        batch.results += result or []
        batch.epilogues += [(stream, e) for e in epilogues]
        work = NCCLWork(
            self._device,
            stream,
            None,
            result or [],
            self._failure.check,
            stream_ordered=not async_op,
        )
        batch.works.append(work)
        return work

    def _defer(self, batch: _Batch, op: str, error: Exception | None) -> NCCLWork:
        if batch.error is None and error is not None:
            batch.error, batch.failed_op = error, op
        work = NCCLWork(self._device, self._stream, None, [], self._failure.check)
        batch.works.append(work)
        return work

    def _batch_error(self, batch: _Batch) -> Exception:
        e = cast("Exception", batch.error)
        if not isinstance(e, NCCLError | dist.DistBackendError):
            return e
        msg = f"pynccl {batch.failed_op} failed in a coalescing batch: {e}"
        caller = isinstance(e, NCCLError) and e.status in (
            Result.InvalidArgument,
            Result.InvalidUsage,
        )
        if not caller:
            remote = isinstance(e, NCCLError) and e.status == Result.RemoteError
            kind = ErrorType.REMOTE_ERROR if remote else ErrorType.COMM_ERROR
            self._failure.fail(kind, msg)
        error = dist.DistBackendError(msg)
        error.__cause__ = e
        return error

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _end_group(self) -> None:
        try:
            nccl.group_end()
        finally:
            self._free_lock.release()

    def _wait_ready(self, timeout: timedelta) -> None:
        if not self._blocking:
            wait_ready(self._comm, timeout, abort=False, lock=self._free_lock)

    def _poll_comm(self, timeout: timedelta) -> None:
        try:
            wait_ready(self._comm, timeout, abort=False, lock=self._free_lock)
        except dist.DistBackendError as e:
            self._failure.fail(ErrorType.COMM_ERROR, str(e))
            raise

    @contextlib.contextmanager
    def _launching(
        self,
        op: str,
        seq: int,
        stream: torch.cuda.Stream,
        reduce_ops: list[NcclReduceOp],
    ) -> Iterator[None]:
        try:
            with _on_stream(self._device.index, stream):
                yield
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
            if reduce_ops:
                with self._free_lock:
                    for r in reduce_ops:
                        r.close()

    def _complete(
        self,
        op: str,
        seq: int,
        stream: torch.cuda.Stream,
        tensors: Sequence[torch.Tensor],
        reduce_ops: list[NcclReduceOp],
        result: list[torch.Tensor] | None,
        sync_host: bool,
        timeout: timedelta,
    ) -> NCCLWork:
        if stream is self._stream:
            for t in tensors:
                t.record_stream(stream)
            for r in reduce_ops:
                if r.scalar is not None:
                    r.scalar.record_stream(stream)
        event = torch.cuda.Event()
        event.record(stream)
        if not stream.is_capturing():
            self._watch.add(event, stream.cuda_stream, timeout, op, seq)
        return NCCLWork(
            self._device,
            stream,
            event,
            result if result is not None else [],
            self._failure.check,
            sync_host=sync_host,
        )

    def _describe(self, op: str, seq: int) -> str:
        return (
            f"pynccl {op} #{seq} on rank {self.rank()} of group "
            f"{self._options.group_name!r}"
        )

    @_batchable
    def allreduce(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceOptions
    ) -> NCCLWork:
        tensor = self._single(tensors, "allreduce")
        buf = nccl_view(tensor)
        op = self._reduce_op(opts.reduceOp, tensor)
        return self._launch(
            "allreduce",
            opts.asyncOp,
            lambda s: self._comm.allreduce(buf, buf, op.op, stream=s),
            (tensor,),
            reduce_op=op,
            result=[tensor],
            timeout=opts.timeout,
        )

    @_batchable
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

    @_batchable
    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: AllgatherOptions
    ) -> NCCLWork:
        self._check_sharded(output, input, "all_gather_single")
        send, recv = nccl_view(input), nccl_view(output)
        return self._launch(
            "all_gather_single",
            opts.asyncOp,
            lambda s: self._comm.allgather(send, recv, stream=s),
            (input, output),
            result=[output],
            timeout=opts.timeout,
        )

    @_batchable
    def allgather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> NCCLWork:
        inp = self._single(input_tensors, "allgather")
        outputs = self._per_rank_list(output_tensors, inp, "allgather", any_device=True)
        local = [o for o in outputs if o.device == self._device]
        epilogue = None
        if all(o.numel() == inp.numel() for o in outputs):
            flat: list[torch.Tensor] = []

            def enqueue(s: int) -> None:
                buf = torch.empty(
                    self.size(),
                    _raw(inp).numel(),
                    dtype=_raw(inp).dtype,
                    device=self._device,
                )
                self._comm.allgather(_raw(inp), buf, stream=s)
                flat.append(buf)

            def epilogue() -> None:
                for out, chunk in zip(outputs, flat.pop()):
                    _raw(out).copy_(chunk)
        elif len(local) < len(outputs):
            raise ValueError(
                f"pynccl allgather: uneven outputs must all be on {self._device}"
            )
        else:

            def enqueue(s: int) -> None:
                with nccl.group():
                    for root, out in enumerate(outputs):
                        send = inp if root == self.rank() else out
                        self._comm.broadcast(
                            nccl_view(send), nccl_view(out), root, stream=s
                        )

        return self._launch(
            "allgather",
            opts.asyncOp,
            enqueue,
            (inp, *local),
            result=outputs,
            timeout=opts.timeout,
            epilogue=epilogue,
        )

    @_batchable
    def reduce_scatter_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: ReduceScatterOptions
    ) -> NCCLWork:
        self._check_sharded(input, output, "reduce_scatter_single")
        send, recv = nccl_view(input), nccl_view(output)
        op = self._reduce_op(opts.reduceOp, output)
        return self._launch(
            "reduce_scatter_single",
            opts.asyncOp,
            lambda s: self._reduce_scatter(send, recv, op.op, s),
            (input, output),
            reduce_op=op,
            result=[output],
            timeout=opts.timeout,
        )

    def _reduce_scatter(
        self,
        send: torch.Tensor,
        recv: torch.Tensor,
        op: nccl.NcclRedOp | nccl.CustomRedOp,
        stream: int,
    ) -> None:
        if recv.numel():
            self._comm.reduce_scatter(send, recv, op, stream=stream)

    @_batchable
    def reduce_scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ReduceScatterOptions,
    ) -> NCCLWork:
        out = self._single(output_tensors, "reduce_scatter")
        if len(input_tensors) != 1:
            raise ValueError("pynccl reduce_scatter expects one input tensor list")
        inputs = self._per_rank_list(input_tensors, out, "reduce_scatter")
        op = self._reduce_op(opts.reduceOp, out)
        epilogue = None
        if all(t.numel() == out.numel() for t in inputs):
            flat: list[torch.Tensor] = []

            def enqueue(s: int) -> None:
                flat.append(torch.cat([_raw(t) for t in inputs]))
                self._reduce_scatter(flat[0], _raw(out), op.op, s)

            epilogue = flat.clear
        else:

            def enqueue(s: int) -> None:
                with nccl.group():
                    for root, t in enumerate(inputs):
                        recv = out if root == self.rank() else t
                        self._comm.reduce(
                            nccl_view(t), nccl_view(recv), op.op, root=root, stream=s
                        )

        return self._launch(
            "reduce_scatter",
            opts.asyncOp,
            enqueue,
            (out, *inputs),
            reduce_op=op,
            result=[out],
            timeout=opts.timeout,
            epilogue=epilogue,
        )

    def _check_sharded(self, full: torch.Tensor, shard: torch.Tensor, op: str) -> None:
        check_tensor(full, self._device)
        check_tensor(shard, self._device)
        if op.startswith("all_gather"):
            same_type = "output tensor must have the same type as input tensor"
            same_size = (
                "output tensor size must be equal to world_size times input tensor size"
            )
        else:
            same_type = "input tensor must be the same type as the output tensor"
            same_size = (
                "input tensor must be the same size as output size times world size"
            )
        if full.dtype != shard.dtype:
            raise TypeError(
                f"pynccl {op}: {same_type}, got {full.dtype} and {shard.dtype}"
            )
        if full.numel() != self.size() * shard.numel():
            raise ValueError(
                f"pynccl {op}: {same_size}, got {full.numel()} and {shard.numel()} "
                "elements"
            )

    def _per_rank_list(
        self,
        lists: Sequence[Sequence[torch.Tensor]],
        own: torch.Tensor,
        op: str,
        *,
        any_device: bool = False,
    ) -> list[torch.Tensor]:
        if len(lists) != 1 or len(lists[0]) != self.size():
            raise ValueError(f"pynccl {op} expects one list of {self.size()} tensors")
        tensors = list(lists[0])
        for t in tensors:
            check_tensor(t, t.device if any_device and t.is_cuda else self._device)
            if t.dtype != own.dtype:
                raise ValueError(f"pynccl {op}: every tensor must be {own.dtype}")
        if tensors[self.rank()].numel() != own.numel():
            raise ValueError(
                f"pynccl {op}: this rank's entry must have {own.numel()} elements"
            )
        return tensors

    @_batchable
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

    @_batchable
    def reduce(self, tensors: Sequence[torch.Tensor], opts: ReduceOptions) -> NCCLWork:
        tensor = self._single(tensors, "reduce")
        buf, root = nccl_view(tensor), opts.rootRank
        op = self._reduce_op(opts.reduceOp, tensor)
        return self._launch(
            "reduce",
            opts.asyncOp,
            lambda s: self._comm.reduce(buf, buf, op.op, root=root, stream=s),
            (tensor,),
            reduce_op=op,
            result=[tensor],
            timeout=opts.timeout,
        )

    @_batchable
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
                        self._comm.send(nccl_view(inp), root, stream=s)
                    self._comm.recv(nccl_view(out), peer, stream=s)

        return self._launch(
            "gather",
            opts.asyncOp,
            enqueue,
            (inp, *outputs),
            result=outputs,
            timeout=opts.timeout,
        )

    @_batchable
    def gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: GatherOptions
    ) -> NCCLWork:
        check_tensor(input, self._device)
        root = opts.rootRank
        is_root = self.rank() == root
        if is_root:
            check_tensor(output, self._device)
            if (
                output.dtype != input.dtype
                or output.numel() != self.size() * input.numel()
            ):
                raise ValueError(
                    "pynccl gather_single: output must have the input's dtype and "
                    "world_size times its elements"
                )
        send = nccl_view(input)
        recv = nccl_view(output) if is_root else None
        return self._launch(
            "gather_single",
            opts.asyncOp,
            lambda s: self._comm.gather(send, recv, root=root, stream=s),
            (input, output) if is_root else (input,),
            result=[output],
            timeout=opts.timeout,
        )

    @_batchable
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
                    self._comm.send(nccl_view(t), peer, stream=s)
                    if peer == root:
                        self._comm.recv(nccl_view(out), root, stream=s)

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

    @_batchable
    def send(self, tensors: Sequence[torch.Tensor], dstRank: int, tag: int) -> NCCLWork:
        tensor = self._single(tensors, "send")
        buf = nccl_view(tensor)
        return self._launch(
            "send", True, lambda s: self._comm.send(buf, dstRank, stream=s), (tensor,)
        )

    @_batchable
    def recv(self, tensors: Sequence[torch.Tensor], srcRank: int, tag: int) -> NCCLWork:
        tensor = self._single(tensors, "recv")
        buf = nccl_view(tensor)
        return self._launch(
            "recv",
            True,
            lambda s: self._comm.recv(buf, srcRank, stream=s),
            (tensor,),
            result=[tensor],
        )

    @_batchable
    def alltoall(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[torch.Tensor],
        opts: AllToAllOptions,
    ) -> NCCLWork:
        if len(input_tensors) != self.size() or len(output_tensors) != self.size():
            raise ValueError(
                f"pynccl alltoall expects {self.size()} inputs and outputs"
            )
        for t in (*input_tensors, *output_tensors):
            check_tensor(t, self._device)
            if t.dtype != input_tensors[0].dtype:
                raise ValueError("pynccl alltoall: all tensors must share a dtype")

        def enqueue(s: int) -> None:
            with nccl.group():
                for peer, (out, inp) in enumerate(zip(output_tensors, input_tensors)):
                    self._comm.send(nccl_view(inp), peer, stream=s)
                    self._comm.recv(nccl_view(out), peer, stream=s)

        return self._launch(
            "alltoall",
            opts.asyncOp,
            enqueue,
            (*input_tensors, *output_tensors),
            result=list(output_tensors),
            timeout=opts.timeout,
        )

    @_batchable
    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: Sequence[int],
        input_split_sizes: Sequence[int],
        opts: AllToAllOptions,
    ) -> NCCLWork:
        check_tensor(input, self._device)
        check_tensor(output, self._device)
        if input.dtype != output.dtype:
            raise ValueError("pynccl all_to_all_single: input and output dtypes differ")
        if not output_split_sizes and not input_split_sizes:
            enqueue = self._even_all_to_all(output, input)
        else:
            enqueue = self._uneven_all_to_all(
                output, input, output_split_sizes, input_split_sizes
            )
        return self._launch(
            "all_to_all_single",
            opts.asyncOp,
            enqueue,
            (input, output),
            result=[output],
            timeout=opts.timeout,
        )

    def _even_all_to_all(
        self, output: torch.Tensor, input: torch.Tensor
    ) -> Callable[[int], None]:
        if input.numel() != output.numel():
            raise RuntimeError(
                "pynccl all_to_all_single: input and output need the same number "
                "of elements"
            )
        for name, t in (("input", input), ("output", output)):
            self._check_divisible(t.size(0) if t.dim() else 1, name)
        send, recv = nccl_view(input), nccl_view(output)
        if send.numel() == 0:
            return lambda s: None
        return lambda s: self._comm.alltoall(send, recv, stream=s)

    def _uneven_all_to_all(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: Sequence[int],
        input_split_sizes: Sequence[int],
    ) -> Callable[[int], None]:
        send_rows, recv_rows = _rows(input), _rows(output)
        send_splits = self._splits(input_split_sizes, send_rows, "input")
        recv_splits = self._splits(output_split_sizes, recv_rows, "output")
        send_chunks = send_rows.split(send_splits)
        recv_chunks = recv_rows.split(recv_splits)

        def enqueue(s: int) -> None:
            with nccl.group():
                for peer in range(self.size()):
                    if send_splits[peer]:
                        self._comm.send(send_chunks[peer], peer, stream=s)
                    if recv_splits[peer]:
                        self._comm.recv(recv_chunks[peer], peer, stream=s)

        return enqueue

    def _splits(self, sizes: Sequence[int], rows: torch.Tensor, name: str) -> list[int]:
        if not sizes:
            self._check_divisible(rows.size(0), name)
            return [rows.size(0) // self.size()] * self.size()
        if (
            len(sizes) != self.size()
            or any(s < 0 for s in sizes)
            or sum(sizes) != rows.size(0)
        ):
            raise RuntimeError(
                f"pynccl all_to_all_single: {name} split sizes {list(sizes)} must "
                f"be one non-negative entry per rank summing to {rows.size(0)} rows"
            )
        return list(sizes)

    def _check_divisible(self, rows: int, name: str) -> None:
        if rows % self.size():
            raise RuntimeError(
                f"pynccl all_to_all_single: {name} dim 0 ({rows}) does not divide "
                f"equally across group size {self.size()}"
            )

    @_batchable
    def allreduce_coalesced(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceCoalescedOptions
    ) -> NCCLWork:
        self._check_all(tensors)
        single = c10d.AllreduceOptions()
        single.reduceOp, single.timeout = opts.reduceOp, opts.timeout
        single.asyncOp = opts.asyncOp

        def issue() -> None:
            for t in tensors:
                self.allreduce([t], single)

        return self._coalesce(issue)

    @_batchable
    def allgather_coalesced(
        self,
        output_lists: Sequence[Sequence[torch.Tensor]],
        inputs: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> NCCLWork:
        self._check_all([*inputs, *(t for outs in output_lists for t in outs)])

        def issue() -> None:
            for outs, inp in zip(output_lists, inputs, strict=True):
                self.allgather([outs], [inp], opts)

        return self._coalesce(issue)

    @_batchable
    def all_gather_single_coalesced(
        self,
        outputs: Sequence[torch.Tensor],
        inputs: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> NCCLWork:
        for out, inp in zip(outputs, inputs, strict=True):
            self._check_sharded(out, inp, "all_gather_single_coalesced")

        def issue() -> None:
            for out, inp in zip(outputs, inputs):
                self.all_gather_single(out, inp, opts)

        return self._coalesce(issue)

    @_batchable
    def reduce_scatter_single_coalesced(
        self,
        outputs: Sequence[torch.Tensor],
        inputs: Sequence[torch.Tensor],
        opts: ReduceScatterOptions,
    ) -> NCCLWork:
        for out, inp in zip(outputs, inputs, strict=True):
            self._check_sharded(inp, out, "reduce_scatter_single_coalesced")

        def issue() -> None:
            for out, inp in zip(outputs, inputs):
                self.reduce_scatter_single(out, inp, opts)

        return self._coalesce(issue)

    def _check_all(self, tensors: Sequence[torch.Tensor]) -> None:
        for t in tensors:
            check_tensor(t, self._device)

    def _coalesce(self, issue: Callable[[], None]) -> NCCLWork:
        batch = self._batch
        if batch is None:
            self.start_coalescing()
            try:
                issue()
            except BaseException:
                if self._batch is not None:
                    self.end_coalescing()
                raise
            return self.end_coalescing()
        first = len(batch.works)
        issue()
        works = batch.works[first:]
        combined = NCCLWork(
            self._device,
            works[0]._stream if works else self._stream,
            None,
            [t for w in works for t in w._result],
            self._failure.check,
            stream_ordered=all(w._stream_ordered for w in works),
        )
        batch.works.append(combined)
        return combined

    @property
    def supports_splitting(self) -> bool:
        return True

    def eager_connect_single_device(self, device: torch.device | None) -> None:
        pass

    def split(
        self,
        store: dist.Store,
        ranks: Sequence[int],
        opts: BackendBase.Options | None,
    ) -> Self | None:
        return self._split_as(type(self), store, ranks, opts)

    def _split_as[B: NCCLBackend](
        self,
        cls: type[B],
        store: dist.Store,
        ranks: Sequence[int],
        opts: BackendBase.Options | None,
    ) -> B | None:
        self._failure.check()
        ranks = list(ranks)
        options = self._derive_options(ranks, opts)
        member = self.rank() in ranks
        with self._comm_lock, torch.cuda.device(self._device):
            with self._free_lock:
                self._check_comm()
                comm = self._comm.split(
                    color=min(ranks) if member else None,
                    key=ranks.index(self.rank()) if member else 0,
                    config=options.config,
                )
            self._poll_comm(options._timeout)
            if not member:
                return None
            wait_ready(comm, options._timeout)
        return cls(
            store,
            ranks.index(self.rank()),
            len(ranks),
            options,
            self._device,
            comm=comm,
        )

    def perform_nocolor_split(self, device: torch.device) -> None:
        self._failure.check()
        with self._comm_lock, torch.cuda.device(self._device):
            with self._free_lock:
                self._check_comm()
                self._comm.split(color=None)
            self._poll_comm(self._options._timeout)

    @property
    def supports_shrinking(self) -> bool:
        return True

    def shrink(
        self,
        ranks_to_exclude: Sequence[int],
        shrink_flags: int = 0,
        opts_override: BackendBase.Options | None = None,
    ) -> Self:
        excluded = sorted(set(ranks_to_exclude))
        if self.rank() in excluded:
            raise ValueError("pynccl shrink: excluded ranks must not call shrink")
        abort = bool(shrink_flags & _SHRINK_ABORT)
        if not abort:
            self._failure.check()
            if not self._watch.idle():
                raise RuntimeError(
                    "pynccl shrink: the communicator cannot shrink while work is "
                    "pending"
                )
        remaining = [r for r in range(self.size()) if r not in excluded]
        options = self._derive_options(remaining, opts_override)
        flag = nccl.CommShrinkFlag.ABORT if abort else nccl.CommShrinkFlag.DEFAULT
        with self._comm_lock, torch.cuda.device(self._device):
            with self._free_lock:
                self._check_comm()
                comm = self._comm.shrink(excluded, config=options.config, flag=flag)
            if not abort:
                self._poll_comm(options._timeout)
            wait_ready(comm, options._timeout)
        if abort:
            self.abort()
        return type(self)(
            None,
            remaining.index(self.rank()),
            len(remaining),
            options,
            self._device,
            comm=comm,
        )

    def suspend(self) -> None:
        self._failure.check()
        with self._comm_lock, torch.cuda.device(self._device):
            with self._free_lock:
                self._check_comm()
                self._comm.suspend(nccl.CommSuspendFlag.MEM)
            self._poll_comm(self._options._timeout)

    def resume(self) -> None:
        self._failure.check()
        with self._comm_lock, torch.cuda.device(self._device):
            with self._free_lock:
                self._check_comm()
                self._comm.resume()
            self._poll_comm(self._options._timeout)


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
    cls: type[NCCLBackend],
    dist_opts: _DistributedBackendOptions,
    pg_options: object,
) -> NCCLBackend | None:
    options = cls._options_for(_backend_options(dist_opts, pg_options), pg_options)
    parent = dist_opts.split_from
    if parent is not None:
        if not isinstance(parent, NCCLBackend):
            raise TypeError(f"pynccl cannot split from {type(parent).__name__}")
        return parent._split_as(
            cls, dist_opts.store, dist_opts.global_ranks_in_group, options
        )
    return cls(
        dist_opts.store,
        dist_opts.group_rank,
        dist_opts.group_size,
        options,
        resolve_device(dist_opts),
    )


def register_backend_class(name: str, cls: type[NCCLBackend]) -> None:
    if name in dist.Backend.backend_list:
        return
    dist.Backend.register_backend(
        name,
        functools.partial(_create_backend, cls),
        extended_api=True,
        devices=["cuda"],
    )


def register() -> None:
    register_backend_class(BACKEND_NAME, NCCLBackend)
