# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import contextlib
import functools
import logging
import math
import os
import time
import weakref
from dataclasses import dataclass, field
from datetime import timedelta
from typing import cast, TYPE_CHECKING

import torch
import torch.distributed as dist
from torch._C import _distributed_c10d as c10d
from torch._C._distributed_c10d import ErrorType

from torchpyimpl.distributed.backends._compat import BackendBase
from torchpyimpl.distributed.backends._watchdog import Failure, OpWatch
from torchpyimpl.distributed.backends._work import Work
from torchpyimpl.distributed.backends.nccl._bootstrap import resolve_device
from torchpyimpl.distributed.backends.nccl._types import (
    check_tensor,
    nccl_view,
    single_tensor,
)
from torchpyimpl.distributed.backends.pyccl._buffers import create_workspace, Workspace
from torchpyimpl.distributed.backends.pyccl._hybrid import find_topology, Hybrid
from torchpyimpl.distributed.backends.pyccl._model import (
    Algo,
    COST_MODEL_ENV,
    IN_PLACE,
    Op,
    PerfModel,
)
from torchpyimpl.distributed.backends.pyccl._options import BACKEND_NAME, PyCCLOptions
from torchpyimpl.distributed.backends.pyccl.kernels._ops import VEC_BYTES
from torchpyimpl.distributed.backends.pyccl.kernels._reduce import (
    Reduction,
    reduction,
    Scale,
    sum_reduction,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import barrier
from torchpyimpl.distributed.backends.pyccl.kernels.allreduce import one_shot_all_reduce
from torchpyimpl.distributed.backends.pyccl.kernels.ht import (
    reduce_scatter,
    two_shot_all_reduce,
    two_shot_all_reduce_symmetric,
    two_shot_reduce,
)
from torchpyimpl.distributed.backends.pyccl.kernels.ll import (
    ll_all_gather,
    ll_all_reduce,
    ll_all_to_all,
    ll_broadcast,
    ll_gather,
    ll_reduce,
    ll_reduce_scatter,
    ll_scatter,
    ll_slot_bytes,
)
from torchpyimpl.distributed.backends.pyccl.kernels.p2p import (
    Message,
    p2p_all_to_all,
    p2p_messages,
)
from torchpyimpl.distributed.backends.pyccl.kernels.staged import (
    staged_all_gather,
    staged_broadcast,
    staged_scatter,
    symmetric_all_gather,
    symmetric_broadcast,
)
from torchpyimpl.distributed.symmetric_memory import _symm_mem
from torchpyimpl.distributed.symmetric_memory._api import find_rendezvous


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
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

    _Options = (
        AllreduceOptions
        | AllgatherOptions
        | AllToAllOptions
        | BarrierOptions
        | BroadcastOptions
        | GatherOptions
        | ReduceOptions
        | ReduceScatterOptions
        | ScatterOptions
    )


logger = logging.getLogger(__name__)

_SHRINK_ABORT = 0x01

_WORKSPACE_BYTES = 4 << 20
_SPANS_DOMAINS = (
    "pyccl: on a group that spans NVLink domains, only all_reduce and barrier "
    "run. See docs/backends/pyccl.md."
)
_MAX_VECS = 1 << 30

_ROOTED = (Op.BROADCAST, Op.REDUCE, Op.GATHER)
_CHUNKED = (Op.SCATTER, Op.ALL_TO_ALL)
_STAGED = (Op.BROADCAST, Op.GATHER, Op.SCATTER)


@dataclass(frozen=True)
class _P2POptions:
    asyncOp: bool = True
    timeout: timedelta = timedelta(0)


_P2P = _P2POptions()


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


def _op_name(op: object) -> str:
    kind = getattr(op, "op", op)
    return str(getattr(kind, "name", kind))


@dataclass
class _Batch:
    streams: list[torch.cuda.Stream] = field(default_factory=list)
    ops: list[str] = field(default_factory=list)
    tensors: list[torch.Tensor] = field(default_factory=list)
    works: list[Work] = field(default_factory=list)
    error: Exception | None = None
    p2p: list[Message] = field(default_factory=list)


def _batchable[F: Callable[..., Work]](fn: F) -> F:
    @functools.wraps(fn)
    def op(self: PyCCLBackend, *args: object, **kwargs: object) -> Work:
        batch = self._batch
        if batch is None:
            return fn(self, *args, **kwargs)
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:
            return self._defer(batch, e)

    return cast("F", op)


class PyCCLBackend(BackendBase):
    def __init__(
        self,
        store: dist.Store,
        rank: int,
        size: int,
        options: PyCCLOptions,
        device: torch.device,
    ) -> None:
        super().__init__(rank, size)
        self._options = options
        self._model = PerfModel.from_env()
        self._device = device
        self._store = store
        self._shrinks = 0
        self._stream = torch.cuda.Stream(
            device=device, priority=-1 if options.is_high_priority_stream else 0
        )
        self._failure = Failure(self._abort_comm)
        self._watch = OpWatch(self._failure, self._describe, device.index)
        self._seq = 0
        self._batch: _Batch | None = None
        self._group: weakref.ref[dist.ProcessGroup] | None = None
        self._workspace: Workspace | None = None
        self._hybrid: Hybrid | None = None
        self._token: torch.Tensor | None = None
        self._nvls_stream: torch.cuda.Stream | None = None
        self._nvls_done = torch.cuda.Event()
        try:
            self._cpu = dist.ProcessGroupGloo(
                dist.PrefixStore("pyccl/cpu", store), rank, size, options._timeout
            )
            self._model = self._agreed_model(
                options.cost_model or os.environ.get(COST_MODEL_ENV)
            )
            topo = find_topology(self._cpu, rank, options.net)
            if topo.num_domains > 1:
                self._hybrid = Hybrid(
                    store,
                    topo,
                    device,
                    self._cpu,
                    _WORKSPACE_BYTES,
                    options.net,
                    options._timeout,
                )
                self._token = torch.zeros(
                    topo.domain_size * VEC_BYTES, dtype=torch.uint8, device=device
                )
            else:
                self._workspace = create_workspace(self._cpu, device, _WORKSPACE_BYTES)
        except BaseException:
            self._watch.close()
            raise

    def __repr__(self) -> str:
        return (
            f"PyCCLBackend(rank={self.rank()}, size={self.size()}, "
            f"device={self._device})"
        )

    def workspace(self) -> Workspace | None:
        return self._workspace

    def _agreed_model(self, path: str | os.PathLike[str] | None) -> PerfModel:
        # All ranks must select the same algorithms. Each rank loads its model
        # and keeps a local error. Then the ranks compare the digests of
        # their models, so that all ranks raise or no rank raises.
        model, error = self._model, None
        if path:
            try:
                name = torch.cuda.get_device_name(self._device)
                loaded = PerfModel.load(path, name, self.size(), model.forced)
                if loaded is None:
                    logger.warning(
                        "pyccl: %s has no curves for %s with %d ranks. The group "
                        "uses the default curves.",
                        path,
                        name,
                        self.size(),
                    )
                else:
                    model = loaded
            except Exception as e:
                error = e
        digest = "" if error is not None else model.digest()
        mine = torch.tensor(list(digest.encode().ljust(64, b"-")), dtype=torch.uint8)
        out = [torch.empty_like(mine) for _ in range(self.size())]
        # pyrefly: ignore [missing-attribute]
        self._cpu.allgather([out], [mine]).wait()
        if error is not None:
            raise error
        digests = [bytes(t.tolist()).decode() for t in out]
        if any(d.startswith("-") for d in digests):
            raise RuntimeError(
                f"pyccl: a peer rank could not load the cost model {path}; see the "
                "error of that rank"
            )
        if len(set(digests)) > 1:
            raise ValueError(
                "pyccl: the ranks of the group have different cost models or "
                "TORCHPYIMPL_PYCCL_ALGOS values. All ranks must select the same "
                "algorithms."
            )
        return model

    def _ws(self) -> Workspace:
        if self._hybrid is not None:
            raise NotImplementedError(_SPANS_DOMAINS)
        ws = self._workspace
        if ws is None:
            raise dist.DistBackendError(f"pyccl: {self} is shut down")
        return ws

    @property
    def options(self) -> PyCCLOptions:
        return self._options

    def getBackendName(self) -> str:
        return BACKEND_NAME

    @property
    def device(self) -> torch.device:
        return self._device

    def get_error(self) -> ErrorType:
        return self._failure.kind

    def set_timeout(self, timeout: timedelta) -> None:
        self._options._timeout = timeout

    def abort(self) -> None:
        self._failure.mark(ErrorType.COMM_ERROR, f"pyccl: {self} was aborted")
        self._abort_comm()

    def _abort_comm(self) -> None:
        self._release_kernels()

    def shutdown(self) -> None:
        try:
            if self._failure.kind != ErrorType.SUCCESS:
                self._release_kernels()
            else:
                self._wait_device()
            ws, self._workspace = self._workspace, None
            if ws is not None:
                ws.close()
            hybrid, self._hybrid = self._hybrid, None
            if hybrid is not None:
                hybrid.close()
        finally:
            self._watch.close()

    def _no_kernel(
        self,
        op: str,
        *tensors: torch.Tensor,
        reduce_op: object = None,
    ) -> NotImplementedError:
        what = ", ".join(f"{t.dtype} {tuple(t.shape)}" for t in tensors) or "this call"
        if reduce_op is not None:
            what += f" with {_op_name(reduce_op)}"
        return NotImplementedError(
            f"pyccl {op}: no NVLS kernel for {what}. See the Limitations section of "
            "docs/backends/pyccl.md."
        )

    def _single(self, tensors: Sequence[torch.Tensor], op: str) -> torch.Tensor:
        tensor = single_tensor(tensors, op)
        check_tensor(tensor, self._device)
        return tensor

    def _peer_tensors(
        self, tensors: Sequence[torch.Tensor], like: torch.Tensor, op: str
    ) -> list[torch.Tensor]:
        if len(tensors) != self.size():
            raise ValueError(
                f"pyccl {op} expects {self.size()} tensors, one per rank, got "
                f"{len(tensors)}"
            )
        for t in tensors:
            check_tensor(t, self._device)
            if t.dtype != like.dtype or t.numel() != like.numel():
                raise ValueError(
                    f"pyccl {op}: every tensor must match the {like.dtype} input "
                    f"of {like.numel()} elements, got {t.dtype} with {t.numel()}"
                )
        return list(tensors)

    def _check_sharded(self, full: torch.Tensor, shard: torch.Tensor, op: str) -> None:
        check_tensor(full, self._device)
        check_tensor(shard, self._device)
        if full.dtype != shard.dtype:
            raise TypeError(
                f"pyccl {op}: the tensors must have the same type, got {full.dtype} "
                f"and {shard.dtype}"
            )
        if full.numel() != self.size() * shard.numel():
            raise ValueError(
                f"pyccl {op}: the full tensor must have world_size times the elements "
                f"of the shard, got {full.numel()} and {shard.numel()}"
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
            raise ValueError(f"pyccl {op} expects one list of {self.size()} tensors")
        tensors = list(lists[0])
        for t in tensors:
            check_tensor(t, t.device if any_device and t.is_cuda else self._device)
            if t.dtype != own.dtype:
                raise ValueError(f"pyccl {op}: every tensor must be {own.dtype}")
        if tensors[self.rank()].numel() != own.numel():
            raise ValueError(
                f"pyccl {op}: this rank's entry must have {own.numel()} elements"
            )
        return tensors

    def _root_tensors(
        self,
        lists: Sequence[Sequence[torch.Tensor]],
        like: torch.Tensor,
        root: int,
        op: str,
    ) -> list[torch.Tensor]:
        if self.rank() != root:
            if any(lists):
                raise ValueError(f"pyccl {op}: only the root rank takes a tensor list")
            return []
        if len(lists) != 1:
            raise ValueError(f"pyccl {op} expects one tensor list on the root rank")
        return self._peer_tensors(lists[0], like, op)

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
        result: list[torch.Tensor] | None = None,
        sync_host: bool = False,
        timeout: timedelta | None = None,
    ) -> Work:
        self._failure.check()
        if self._batch is not None:
            return self._add_to_batch(
                self._batch, op, async_op, enqueue, tensors, result
            )
        if timeout is None or timeout.total_seconds() <= 0:
            timeout = self._options._timeout
        seq = self._next_seq()
        stream = self._op_stream(async_op)
        with _on_stream(self._device.index, stream):
            enqueue(stream.cuda_stream)
        return self._complete(op, seq, stream, tensors, result, sync_host, timeout)

    def _complete(
        self,
        op: str,
        seq: int,
        stream: torch.cuda.Stream,
        tensors: Sequence[torch.Tensor],
        result: list[torch.Tensor] | None,
        sync_host: bool,
        timeout: timedelta,
    ) -> Work:
        if stream is self._stream:
            for t in tensors:
                t.record_stream(stream)
        event = torch.cuda.Event()
        event.record(stream)
        if not stream.is_capturing():
            self._watch.add(event, stream.cuda_stream, timeout, op, seq)
        return Work(
            self._device,
            stream,
            event,
            result if result is not None else [],
            self._failure.check,
            sync_host=sync_host,
        )

    def _describe(self, op: str, seq: int) -> str:
        return (
            f"pyccl {op} #{seq} on rank {self.rank()} of group "
            f"{self._options.group_name!r}"
        )

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    @property
    def supports_coalescing(self) -> bool:
        return True

    def start_coalescing(self) -> None:
        if self._batch is not None:
            raise RuntimeError("pyccl: start_coalescing called twice")
        self._batch = _Batch()

    def end_coalescing(self) -> Work:
        batch = self._batch
        if batch is None:
            raise RuntimeError("pyccl: end_coalescing without start_coalescing")
        self._flush_p2p(batch)
        self._batch = None
        seq = self._next_seq()
        if len(batch.streams) == 1:
            stream = batch.streams[0]
        else:
            stream = self._stream
            for s in batch.streams:
                stream.wait_stream(s)
        complete = functools.partial(
            self._complete,
            f"coalesced[{', '.join(batch.ops)}]",
            seq,
            stream,
            batch.tensors,
            None,
            False,
            self._options._timeout,
        )
        if batch.error is not None:
            if batch.ops:
                complete()
            for pending in batch.works:
                pending._failed(batch.error)
            raise batch.error
        if not batch.ops:
            self._failure.check()
        work = complete()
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
        result: list[torch.Tensor] | None,
    ) -> Work:
        self._flush_p2p(batch)
        if batch.error is not None:
            return self._defer(batch, None)
        stream = self._op_stream(async_op)
        try:
            with _on_stream(self._device.index, stream):
                enqueue(stream.cuda_stream)
        except Exception as e:
            return self._defer(batch, e)
        if stream not in batch.streams:
            batch.streams.append(stream)
        batch.ops.append(op)
        batch.tensors += tensors
        work = Work(
            self._device,
            stream,
            None,
            result or [],
            self._failure.check,
            stream_ordered=not async_op,
        )
        batch.works.append(work)
        return work

    def _defer(self, batch: _Batch, error: Exception | None) -> Work:
        if batch.error is None and error is not None:
            batch.error = error
        work = Work(self._device, self._stream, None, [], self._failure.check)
        batch.works.append(work)
        return work

    def _coalesce(self, issue: Callable[[], None]) -> Work:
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
        combined = Work(
            self._device,
            works[0]._stream if works else self._stream,
            None,
            [t for w in works for t in w._result],
            self._failure.check,
            stream_ordered=all(w._stream_ordered for w in works),
        )
        batch.works.append(combined)
        return combined

    @_batchable
    def allreduce_coalesced(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceCoalescedOptions
    ) -> Work:
        for t in tensors:
            check_tensor(t, self._device)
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
    ) -> Work:
        for t in [*inputs, *(t for outs in output_lists for t in outs)]:
            check_tensor(t, self._device)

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
    ) -> Work:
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
    ) -> Work:
        for out, inp in zip(outputs, inputs, strict=True):
            self._check_sharded(inp, out, "reduce_scatter_single_coalesced")

        def issue() -> None:
            for out, inp in zip(outputs, inputs):
                self.reduce_scatter_single(out, inp, opts)

        return self._coalesce(issue)

    @_batchable
    def send(self, tensors: Sequence[torch.Tensor], dstRank: int, tag: int) -> Work:
        tensor = self._single(tensors, "send")
        peer = self._peer(dstRank, "send")
        nbytes = tensor.numel() * tensor.element_size()
        message = Message.send(peer, tensor.data_ptr(), nbytes)
        return self._p2p("send", message, tensor, [])

    @_batchable
    def recv(self, tensors: Sequence[torch.Tensor], srcRank: int, tag: int) -> Work:
        tensor = self._single(tensors, "recv")
        peer = self._peer(srcRank, "recv")
        nbytes = tensor.numel() * tensor.element_size()
        message = Message.recv(peer, tensor.data_ptr(), nbytes)
        return self._p2p("recv", message, tensor, [tensor])

    def _peer(self, peer: int, op: str) -> int:
        if not 0 <= peer < self.size() or peer == self.rank():
            raise ValueError(
                f"pyccl {op}: the peer must be another rank in [0, {self.size()}), "
                f"got {peer}"
            )
        return peer

    def _p2p(
        self,
        op: str,
        message: Message,
        tensor: torch.Tensor,
        result: list[torch.Tensor],
    ) -> Work:
        batch = self._batch
        if batch is not None:
            self._failure.check()
            if batch.error is not None:
                return self._defer(batch, None)
            self._stream.wait_stream(torch.cuda.current_stream(self._device.index))
            if message.nbytes:
                batch.p2p.append(message)
            batch.ops.append(op)
            batch.tensors.append(tensor)
            work = Work(
                self._device,
                self._stream,
                None,
                result,
                self._failure.check,
                stream_ordered=False,
            )
            batch.works.append(work)
            return work
        if not message.nbytes:
            return self._nvls_empty(op, _P2P, tensor, result=result)
        return self._launch_messages(op, _P2P, [message], [tensor], result)

    def _flush_p2p(self, batch: _Batch) -> None:
        messages, batch.p2p = batch.p2p, []
        if batch.error is not None or not messages:
            return
        stream = self._stream
        try:
            ws, timeout_ns = self._ws(), self._trap_after_ns(_P2P.timeout)

            def kernel(s: int) -> None:
                p2p_messages(messages, ws, **self._where(s, timeout_ns))

            with _on_stream(self._device.index, stream):
                self._nvls_enqueue(kernel)(stream.cuda_stream)
        except Exception as e:
            batch.error = e
            return
        if stream not in batch.streams:
            batch.streams.append(stream)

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
        self._failure.check()
        ranks = list(ranks)
        if self.rank() not in ranks:
            return None
        return type(self)(
            store,
            ranks.index(self.rank()),
            len(ranks),
            self._options.derive(ranks, opts),
            self._device,
        )

    def perform_nocolor_split(self, device: torch.device) -> None:
        self._failure.check()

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
            raise ValueError("pyccl shrink: excluded ranks must not call shrink")
        if shrink_flags & _SHRINK_ABORT:
            self.abort()
        else:
            self._failure.check()
            if not self._watch.idle():
                raise RuntimeError(
                    "pyccl shrink: the group can not shrink while work is pending"
                )
        remaining = [r for r in range(self.size()) if r not in excluded]
        self._shrinks += 1
        store = dist.PrefixStore(f"shrink{self._shrinks}", self._store)
        return type(self)(
            store,
            remaining.index(self.rank()),
            len(remaining),
            self._options.derive(remaining, opts_override),
            self._device,
        )

    @_batchable
    def allreduce(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceOptions
    ) -> Work:
        tensor = self._single(tensors, "allreduce")
        nbytes = tensor.numel() * tensor.element_size()
        if not nbytes:
            return self._nvls_empty("allreduce", opts, tensor)
        if self._hybrid is not None:
            return self._hybrid_all_reduce(tensor, nbytes, opts)
        found = self._reduction(tensor.dtype, opts.reduceOp, nbytes)
        if found is None:
            raise self._no_kernel("allreduce", tensor, reduce_op=opts.reduceOp)
        ws = self._ws()
        red: Reduction = found
        candidates = self._candidates(Op.ALLREDUCE, nbytes, ws, red.multimem)
        mc_ptr = 0
        if red.in_place:
            mc_ptr = self._symmetric(Op.ALLREDUCE, nbytes, candidates, tensor)
        algo = self._model.choose(Op.ALLREDUCE, nbytes, candidates)
        if algo is None:
            raise self._no_kernel("allreduce", tensor, reduce_op=opts.reduceOp)
        timeout_ns = self._trap_after_ns(opts.timeout)
        if algo == Algo.TWO_SHOT_SYMMETRIC:

            def in_place(stream: int) -> None:
                two_shot_all_reduce_symmetric(
                    tensor.data_ptr(),
                    mc_ptr,
                    nbytes,
                    red,
                    ws,
                    rank=self.rank(),
                    world_size=self.size(),
                    device=self.device.index,
                    stream=stream,
                    timeout_ns=timeout_ns,
                )

            return self._nvls_launch("allreduce", opts, in_place, tensor)
        all_reduce = {
            Algo.LL: ll_all_reduce,
            Algo.ONE_SHOT: one_shot_all_reduce,
            Algo.TWO_SHOT: two_shot_all_reduce,
        }[algo]

        def kernel(stream: int) -> None:
            buf = _aligned(tensor)
            all_reduce(
                buf.data_ptr(),
                buf.data_ptr(),
                nbytes,
                red,
                ws,
                rank=self.rank(),
                world_size=self.size(),
                device=self.device.index,
                stream=stream,
                timeout_ns=timeout_ns,
            )
            if buf is not tensor:
                tensor.copy_(buf)

        return self._nvls_launch("allreduce", opts, kernel, tensor)

    @_batchable
    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: AllgatherOptions
    ) -> Work:
        self._check_sharded(output, input, "all_gather_single")
        nbytes = input.numel() * input.element_size()
        if not nbytes:
            return self._nvls_empty("all_gather_single", opts, input, output)
        algo, ws, mc_ptr = self._route(Op.ALL_GATHER, nbytes, output)
        if ws is None:
            raise self._no_kernel("all_gather_single", input)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            src = _aligned(input)
            where = self._where(stream, timeout_ns)
            if algo == Algo.SYMMETRIC:
                symmetric_all_gather(src.data_ptr(), mc_ptr, nbytes, ws, **where)
                return
            dst = _aligned(output, copy=False)
            gather = ll_all_gather if algo == Algo.LL else staged_all_gather
            gather(src.data_ptr(), dst.data_ptr(), nbytes, ws, **where)
            if dst is not output:
                output.copy_(dst)

        return self._nvls_launch("all_gather_single", opts, kernel, input, output)

    @_batchable
    def allgather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> Work:
        inp = self._single(input_tensors, "allgather")
        outputs = self._per_rank_list(output_tensors, inp, "allgather", any_device=True)
        nbytes = inp.numel() * inp.element_size()
        if not any(t.numel() for t in (inp, *outputs)):
            return self._nvls_empty("allgather", opts, inp, *outputs, result=outputs)
        algo, ws = None, None
        if all(o.device == self.device and o.numel() == inp.numel() for o in outputs):
            algo, ws, _ = self._route(Op.ALL_GATHER, nbytes)
        if ws is None:
            raise self._no_kernel("allgather", inp, *outputs)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            src = _aligned(inp)
            flat = torch.empty(
                self.size(), nbytes, dtype=torch.uint8, device=self.device
            )
            where = self._where(stream, timeout_ns)
            gather = ll_all_gather if algo == Algo.LL else staged_all_gather
            gather(src.data_ptr(), flat.data_ptr(), nbytes, ws, **where)
            torch._foreach_copy_([_bytes(o) for o in outputs], list(flat))

        return self._nvls_launch(
            "allgather", opts, kernel, inp, *outputs, result=outputs
        )

    @_batchable
    def reduce_scatter_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: ReduceScatterOptions
    ) -> Work:
        self._check_sharded(input, output, "reduce_scatter_single")
        nbytes = output.numel() * output.element_size()
        if not nbytes:
            return self._nvls_empty("reduce_scatter_single", opts, input, output)
        found = self._reduction(output.dtype, opts.reduceOp, nbytes)
        if found is None:
            raise self._no_kernel(
                "reduce_scatter_single", input, reduce_op=opts.reduceOp
            )
        ws = self._ws()
        red: Reduction = found
        candidates = self._candidates(Op.REDUCE_SCATTER, nbytes, ws, red.multimem)
        mc_ptr = 0
        if red.in_place:
            mc_ptr = self._symmetric(Op.REDUCE_SCATTER, nbytes, candidates, input)
        algo = self._model.choose(Op.REDUCE_SCATTER, nbytes, candidates)
        if algo is None:
            raise self._no_kernel(
                "reduce_scatter_single", input, reduce_op=opts.reduceOp
            )
        mc_ptr = mc_ptr if algo == Algo.SYMMETRIC else 0
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            src = input if mc_ptr else _aligned(input)
            self._reduce_scatter_kernel(
                algo, src, mc_ptr, output, red, ws, stream, timeout_ns
            )

        return self._nvls_launch("reduce_scatter_single", opts, kernel, input, output)

    @_batchable
    def reduce_scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ReduceScatterOptions,
    ) -> Work:
        out = self._single(output_tensors, "reduce_scatter")
        inputs = self._per_rank_list(input_tensors, out, "reduce_scatter")
        nbytes = out.numel() * out.element_size()
        if all(t.numel() == out.numel() for t in inputs) and not nbytes:
            return self._nvls_empty("reduce_scatter", opts, *inputs, out)
        found = None
        if all(t.numel() == out.numel() for t in inputs):
            found = self._reduction(out.dtype, opts.reduceOp, nbytes)
        if found is None:
            raise self._no_kernel("reduce_scatter", *inputs, reduce_op=opts.reduceOp)
        ws = self._ws()
        red: Reduction = found
        candidates = self._candidates(Op.REDUCE_SCATTER, nbytes, ws, red.multimem)
        algo = self._model.choose(Op.REDUCE_SCATTER, nbytes, candidates)
        if algo is None:
            raise self._no_kernel("reduce_scatter", *inputs, reduce_op=opts.reduceOp)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            flat = torch.cat([_bytes(t) for t in inputs])
            self._reduce_scatter_kernel(algo, flat, 0, out, red, ws, stream, timeout_ns)

        return self._nvls_launch("reduce_scatter", opts, kernel, *inputs, out)

    def _reduce_scatter_kernel(
        self,
        algo: Algo | None,
        src: torch.Tensor,
        mc_ptr: int,
        output: torch.Tensor,
        red: Reduction,
        ws: Workspace,
        stream: int,
        timeout_ns: int,
    ) -> None:
        nbytes = output.numel() * output.element_size()
        dst = _aligned(output, copy=False)
        where = self._where(stream, timeout_ns)
        if algo == Algo.LL:
            ll_reduce_scatter(src.data_ptr(), dst.data_ptr(), nbytes, red, ws, **where)
        else:
            reduce_scatter(
                src.data_ptr(), mc_ptr, dst.data_ptr(), nbytes, red, ws, **where
            )
        if dst is not output:
            output.copy_(dst)

    @_batchable
    def broadcast(
        self, tensors: Sequence[torch.Tensor], opts: BroadcastOptions
    ) -> Work:
        tensor = self._single(tensors, "broadcast")
        nbytes = tensor.numel() * tensor.element_size()
        self._check_root(opts.rootRank, "broadcast")
        if not nbytes:
            return self._nvls_empty("broadcast", opts, tensor)
        algo, ws, mc_ptr = self._route(Op.BROADCAST, nbytes, tensor)
        if ws is None:
            raise self._no_kernel("broadcast", tensor)
        root, timeout_ns = opts.rootRank, self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            where = self._where(stream, timeout_ns)
            if algo == Algo.SYMMETRIC:
                ptr = tensor.data_ptr()
                symmetric_broadcast(ptr, mc_ptr, nbytes, ws, root=root, **where)
                return
            buf = _aligned(tensor)
            send = ll_broadcast if algo == Algo.LL else staged_broadcast
            send(buf.data_ptr(), nbytes, ws, root=root, **where)
            if buf is not tensor:
                tensor.copy_(buf)

        return self._nvls_launch("broadcast", opts, kernel, tensor)

    @_batchable
    def reduce(self, tensors: Sequence[torch.Tensor], opts: ReduceOptions) -> Work:
        tensor = self._single(tensors, "reduce")
        nbytes = tensor.numel() * tensor.element_size()
        self._check_root(opts.rootRank, "reduce")
        if not nbytes:
            return self._nvls_empty("reduce", opts, tensor)
        found = self._reduction(tensor.dtype, opts.reduceOp, nbytes)
        if found is None:
            raise self._no_kernel("reduce", tensor, reduce_op=opts.reduceOp)
        red: Reduction = found
        ws = self._ws()
        candidates = self._candidates(Op.REDUCE, nbytes, ws, red.multimem)
        algo = self._model.choose(Op.REDUCE, nbytes, candidates)
        if algo is None:
            raise self._no_kernel("reduce", tensor, reduce_op=opts.reduceOp)
        root, timeout_ns = opts.rootRank, self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            buf = _aligned(tensor)
            where = self._where(stream, timeout_ns)
            ptr = buf.data_ptr()
            if algo == Algo.LL:
                ll_reduce(ptr, ptr, nbytes, red, ws, root=root, **where)
            else:
                two_shot_reduce(ptr, ptr, nbytes, red, ws, root=root, **where)
            if buf is not tensor and self.rank() == root:
                tensor.copy_(buf)

        return self._nvls_launch("reduce", opts, kernel, tensor)

    @_batchable
    def gather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: GatherOptions,
    ) -> Work:
        inp = self._single(input_tensors, "gather")
        root = opts.rootRank
        self._check_root(root, "gather")
        outputs = self._root_tensors(output_tensors, inp, root, "gather")
        nbytes = inp.numel() * inp.element_size()
        if not nbytes:
            return self._nvls_empty("gather", opts, inp, *outputs, result=outputs)
        algo, ws, _ = self._route(Op.GATHER, nbytes)
        if ws is None:
            raise self._no_kernel("gather", inp)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            src = _aligned(inp)
            flat = None
            if outputs:
                flat = torch.empty(
                    self.size(), nbytes, dtype=torch.uint8, device=self.device
                )
            dst = 0 if flat is None else flat.data_ptr()
            where = self._where(stream, timeout_ns)
            gather = ll_gather if algo == Algo.LL else staged_all_gather
            gather(src.data_ptr(), dst, nbytes, ws, root=root, **where)
            if flat is not None:
                torch._foreach_copy_([_bytes(o) for o in outputs], list(flat))

        return self._nvls_launch("gather", opts, kernel, inp, *outputs, result=outputs)

    @_batchable
    def scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ScatterOptions,
    ) -> Work:
        out = self._single(output_tensors, "scatter")
        root = opts.rootRank
        self._check_root(root, "scatter")
        inputs = self._root_tensors(input_tensors, out, root, "scatter")
        nbytes = out.numel() * out.element_size()
        if not nbytes:
            return self._nvls_empty("scatter", opts, out, *inputs, result=[out])
        algo, ws, _ = self._route(Op.SCATTER, nbytes)
        if ws is None:
            raise self._no_kernel("scatter", out)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            flat = torch.cat([_bytes(t) for t in inputs]) if inputs else None
            src = 0 if flat is None else flat.data_ptr()
            dst = _aligned(out, copy=False)
            where = self._where(stream, timeout_ns)
            send = ll_scatter if algo == Algo.LL else staged_scatter
            send(src, dst.data_ptr(), nbytes, ws, root=root, **where)
            if dst is not out:
                out.copy_(dst)

        return self._nvls_launch("scatter", opts, kernel, out, *inputs, result=[out])

    @_batchable
    def alltoall(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[torch.Tensor],
        opts: AllToAllOptions,
    ) -> Work:
        if not len(input_tensors) == self.size() == len(output_tensors):
            raise ValueError(
                f"pyccl alltoall expects {self.size()} input and output tensors, got "
                f"{len(input_tensors)} and {len(output_tensors)}"
            )
        tensors = (*input_tensors, *output_tensors)
        for t in tensors:
            check_tensor(t, self.device)
            if t.dtype != input_tensors[0].dtype:
                raise ValueError("pyccl alltoall: all tensors must have one dtype")
        messages = self._all_to_all_messages(
            "alltoall",
            [t.data_ptr() for t in input_tensors],
            [t.data_ptr() for t in output_tensors],
            [t.numel() * t.element_size() for t in input_tensors],
            [t.numel() * t.element_size() for t in output_tensors],
        )
        return self._launch_messages(
            "alltoall", opts, messages, tensors, list(output_tensors)
        )

    @_batchable
    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: Sequence[int],
        input_split_sizes: Sequence[int],
        opts: AllToAllOptions,
    ) -> Work:
        check_tensor(input, self.device)
        check_tensor(output, self.device)
        if input.dtype != output.dtype:
            raise ValueError(
                "pyccl all_to_all_single: the input and the output must have the "
                f"same type, got {input.dtype} and {output.dtype}"
            )
        if output_split_sizes or input_split_sizes:
            return self._uneven_all_to_all(
                output, input, output_split_sizes, input_split_sizes, opts
            )
        rows = input.size(0) if input.dim() else 1
        out_rows = output.size(0) if output.dim() else 1
        if input.numel() != output.numel():
            raise ValueError(
                "pyccl all_to_all_single: the input and the output must have the "
                f"same size, got {input.numel()} and {output.numel()}"
            )
        if rows % self.size() or out_rows % self.size():
            raise RuntimeError(
                f"pyccl all_to_all_single: dim 0 ({rows} and {out_rows}) does "
                f"not divide equally across group size {self.size()}"
            )
        nbytes = input.numel() * input.element_size() // self.size()
        if not nbytes:
            return self._nvls_empty("all_to_all_single", opts, input, output)
        ws = self._ws()
        candidates = [Algo.P2P]
        if nbytes % VEC_BYTES == 0:
            candidates = self._candidates(Op.ALL_TO_ALL, nbytes, ws)
        algo = self._model.choose(Op.ALL_TO_ALL, nbytes, candidates)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            where = self._where(stream, timeout_ns)
            if algo == Algo.P2P:
                p2p_all_to_all(input.data_ptr(), output.data_ptr(), nbytes, ws, **where)
                return
            src = _aligned(input)
            dst = _aligned(output, copy=False)
            ll_all_to_all(src.data_ptr(), dst.data_ptr(), nbytes, ws, **where)
            if dst is not output:
                output.copy_(dst)

        return self._nvls_launch("all_to_all_single", opts, kernel, input, output)

    def _uneven_all_to_all(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: Sequence[int],
        input_split_sizes: Sequence[int],
        opts: AllToAllOptions,
    ) -> Work:
        row_in, ins = self._split_bytes(input, input_split_sizes, "input")
        row_out, outs = self._split_bytes(output, output_split_sizes, "output")
        if row_in != row_out and input.numel() and output.numel():
            raise ValueError(
                "pyccl all_to_all_single: the rows of the input and the output must "
                f"have the same size, got {row_in} and {row_out} bytes"
            )
        in_offsets = [sum(ins[:p]) for p in range(self.size())]
        out_offsets = [sum(outs[:p]) for p in range(self.size())]
        messages = self._all_to_all_messages(
            "all_to_all_single",
            [input.data_ptr() + off for off in in_offsets],
            [output.data_ptr() + off for off in out_offsets],
            ins,
            outs,
        )
        return self._launch_messages(
            "all_to_all_single", opts, messages, (input, output), [output]
        )

    def _split_bytes(
        self, tensor: torch.Tensor, sizes: Sequence[int], name: str
    ) -> tuple[int, list[int]]:
        rows = tensor.size(0) if tensor.dim() else 1
        row = tensor.numel() * tensor.element_size() // rows if rows else 0
        if not sizes:
            if rows % self.size():
                raise RuntimeError(
                    f"pyccl all_to_all_single: {name} dim 0 ({rows}) does not "
                    f"divide equally across group size {self.size()}"
                )
            return row, [rows // self.size() * row] * self.size()
        if len(sizes) != self.size() or any(s < 0 for s in sizes) or sum(sizes) != rows:
            raise RuntimeError(
                f"pyccl all_to_all_single: {name} split sizes {list(sizes)} must be "
                f"one non-negative entry per rank summing to {rows} rows"
            )
        return row, [s * row for s in sizes]

    def _all_to_all_messages(
        self,
        op: str,
        srcs: Sequence[int],
        dsts: Sequence[int],
        send_bytes: Sequence[int],
        recv_bytes: Sequence[int],
    ) -> list[Message]:
        me = self.rank()
        if send_bytes[me] != recv_bytes[me]:
            raise ValueError(
                f"pyccl {op}: this rank sends {send_bytes[me]} bytes to itself but "
                f"receives {recv_bytes[me]}"
            )
        messages = []
        for peer in range(self.size()):
            if peer == me:
                messages.append(Message.copy(me, srcs[me], dsts[me], send_bytes[me]))
            else:
                messages.append(Message.send(peer, srcs[peer], send_bytes[peer]))
                messages.append(Message.recv(peer, dsts[peer], recv_bytes[peer]))
        return [m for m in messages if m.nbytes]

    def _launch_messages(
        self,
        op: str,
        opts: _Options | _P2POptions,
        messages: list[Message],
        tensors: Sequence[torch.Tensor],
        result: list[torch.Tensor],
    ) -> Work:
        if not messages:
            return self._nvls_empty(op, opts, *tensors, result=result)
        ws, timeout_ns = self._ws(), self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            p2p_messages(messages, ws, **self._where(stream, timeout_ns))

        return self._nvls_launch(op, opts, kernel, *tensors, result=result)

    @_batchable
    def _hybrid_all_reduce(
        self, tensor: torch.Tensor, nbytes: int, opts: AllreduceOptions
    ) -> Work:
        hybrid = self._hybrid
        if hybrid is None:
            raise dist.DistBackendError(f"pyccl: {self} is shut down")
        found = reduction(tensor.dtype, opts.reduceOp, self.size())
        # The steps do not apply a factor yet, so AVG and PREMUL_SUM raise.
        unit = hybrid.topology.domain_size * VEC_BYTES
        first = min(nbytes, hybrid.chunks())
        if (
            found is None
            or found.kind.scale != Scale.NONE
            or nbytes % unit
            or (not found.multimem and first > hybrid.node_ll_bytes() > 0)
        ):
            raise self._no_kernel("allreduce", tensor, reduce_op=opts.reduceOp)
        red: Reduction = found
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            buf = _aligned(tensor)
            hybrid.all_reduce(buf.data_ptr(), nbytes, red, stream, timeout_ns)
            if buf is not tensor:
                tensor.copy_(buf)

        return self._nvls_launch("allreduce", opts, kernel, tensor)

    def _hybrid_barrier(self, hybrid: Hybrid, opts: BarrierOptions) -> Work:
        token = self._token
        if token is None:
            raise dist.DistBackendError(f"pyccl: {self} is shut down")
        red = sum_reduction(torch.uint8)
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            hybrid.all_reduce(token.data_ptr(), token.numel(), red, stream, timeout_ns)

        return self._nvls_launch("barrier", opts, kernel, sync_host=True)

    def barrier(self, opts: BarrierOptions) -> Work:
        if self._hybrid is not None:
            return self._hybrid_barrier(self._hybrid, opts)
        ws = self._ws()
        timeout_ns = self._trap_after_ns(opts.timeout)

        def kernel(stream: int) -> None:
            barrier(
                ws.counters.data_ptr(),
                ws.mc_pad,
                ws.pad,
                ws.abort_flag.data_ptr(),
                self.rank(),
                self.size(),
                self.device.index,
                stream,
                timeout_ns,
            )

        return self._nvls_launch("barrier", opts, kernel, sync_host=True)

    def _nvls_launch(
        self,
        op: str,
        opts: _Options | _P2POptions,
        kernel: Callable[[int], None],
        *tensors: torch.Tensor,
        result: list[torch.Tensor] | None = None,
        sync_host: bool = False,
    ) -> Work:
        if result is None:
            result = [tensors[-1]] if tensors else []
        return self._launch(
            op,
            opts.asyncOp,
            self._nvls_enqueue(kernel),
            tensors,
            result=result,
            sync_host=sync_host,
            timeout=opts.timeout,
        )

    def _nvls_enqueue(self, kernel: Callable[[int], None]) -> Callable[[int], None]:
        def enqueue(stream: int) -> None:
            if torch.cuda.is_current_stream_capturing():
                kernel(stream)
                return
            current = torch.cuda.current_stream()
            last = self._nvls_stream
            if last is not None and last != current:
                current.wait_event(self._nvls_done)
            self._nvls_stream = current
            kernel(stream)
            self._nvls_done.record(current)

        return enqueue

    def _nvls_empty(
        self,
        op: str,
        opts: _Options | _P2POptions,
        *tensors: torch.Tensor,
        result: list[torch.Tensor] | None = None,
    ) -> Work:
        # An op on empty tensors starts no kernel and does not synchronize the
        # ranks. NCCL does the same: it returns at once for a count of 0. The
        # op gives a completed Work, so it is not a barrier.
        if result is None:
            result = [tensors[-1]] if tensors else []
        return self._launch(
            op,
            opts.asyncOp,
            lambda _stream: None,
            tensors,
            result=result,
            timeout=opts.timeout,
        )

    def _check_root(self, root: int, op: str) -> None:
        if not 0 <= root < self.size():
            raise ValueError(
                f"pyccl {op}: the root rank must be in [0, {self.size()}), got {root}"
            )

    def _trap_after_ns(self, timeout: timedelta) -> int:
        if timeout.total_seconds() <= 0:
            timeout = self._options._timeout
        return int((2 * timeout.total_seconds() + 60) * 1e9)

    def _release_kernels(self) -> None:
        ws, hybrid = self._workspace, self._hybrid
        if ws is None and hybrid is None:
            return
        if ws is not None:
            ws.abort()
        if hybrid is not None:
            hybrid.abort()
        self._wait_kernels(limit=10.0)

    def _wait_device(self) -> None:
        # A replay of a CUDA graph does not record _nvls_done. Thus wait for
        # all work on the device before the workspace memory is unmapped.
        with contextlib.suppress(RuntimeError):
            torch.cuda.synchronize(self._device)

    def _wait_kernels(self, limit: float | None = None) -> None:
        deadline = None if limit is None else time.monotonic() + limit
        while deadline is None or time.monotonic() < deadline:
            try:
                if self._nvls_done.query():
                    return
            except RuntimeError:
                return
            time.sleep(1e-3)

    def _reduction(
        self,
        dtype: torch.dtype,
        op: dist.ReduceOp | dist.ReduceOp.RedOpType,
        nbytes: int,
    ) -> Reduction | None:
        if nbytes == 0 or nbytes % VEC_BYTES:
            return None
        return reduction(dtype, op, self.size())

    def _where(self, stream: int, timeout_ns: int) -> dict[str, int]:
        return {
            "rank": self.rank(),
            "world_size": self.size(),
            "device": self.device.index,
            "stream": stream,
            "timeout_ns": timeout_ns,
        }

    def _ll_workspace(self, op: Op, nbytes: int) -> Workspace | None:
        algo, ws, _ = self._route(op, nbytes)
        return ws if algo == Algo.LL else None

    def _route(
        self, op: Op, nbytes: int, symmetric: torch.Tensor | None = None
    ) -> tuple[Algo | None, Workspace | None, int]:
        ws = self._ws()
        if nbytes <= 0 or nbytes % VEC_BYTES:
            return None, None, 0
        candidates = self._candidates(op, nbytes, ws)
        mc_ptr = 0
        if symmetric is not None and op in IN_PLACE:
            mc_ptr = self._symmetric(op, nbytes, candidates, symmetric)
        algo = self._model.choose(op, nbytes, candidates)
        if algo is None:
            return None, None, 0
        return algo, ws, mc_ptr if algo == IN_PLACE.get(op) else 0

    def _candidates(
        self, op: Op, nbytes: int, ws: Workspace, multimem: bool = True
    ) -> list[Algo]:
        slot = ll_slot_bytes(ws, self.size())
        if op in _ROOTED or op in _CHUNKED:
            used = nbytes if op in _ROOTED else self.size() * nbytes
            algos = [Algo.LL] if used <= slot else []
            if op in _STAGED:
                algos.append(Algo.STAGED)
            if op == Op.ALL_TO_ALL:
                algos.append(Algo.P2P)
            if op == Op.REDUCE and multimem:
                algos.append(Algo.TWO_SHOT)
            return algos
        if op == Op.ALLREDUCE:
            one_shot = [Algo.ONE_SHOT] if nbytes <= ws.nbytes else []
            ll = [Algo.LL] if nbytes <= slot else []
            return [*ll, *([*one_shot, Algo.TWO_SHOT] if multimem else [])]
        if op == Op.ALL_GATHER:
            return [*([Algo.LL] if nbytes <= slot else []), Algo.STAGED]
        ll = [Algo.LL] if self.size() * nbytes <= slot else []
        return [*ll, *([Algo.STAGED] if multimem else [])]

    def _symmetric(
        self, op: Op, nbytes: int, candidates: list[Algo], tensor: torch.Tensor
    ) -> int:
        model, algo = self._model, IN_PLACE[op]
        best = min((model.cost(op, a, nbytes) for a in candidates), default=math.inf)
        if model.forced.get(op) != algo and model.cost(op, algo, nbytes) >= best:
            return 0
        mc_ptr = self._multicast_address(tensor)
        if mc_ptr:
            candidates.append(algo)
        return mc_ptr

    def _multicast_address(self, tensor: torch.Tensor) -> int:
        # All ranks must select the same kernel, so this check uses only
        # values that are the same on all ranks. A rendezvous on the group is
        # a promise that each rank gives a view at the same offset in the
        # allocation. Thus the check uses the offset, not the local address.
        # Each allocation starts at an aligned address, so an aligned offset
        # gives an aligned address. A view at an unaligned offset goes to the
        # staged kernel on all ranks.
        nbytes = tensor.numel() * tensor.element_size()
        if nbytes // VEC_BYTES > _MAX_VECS:
            return 0
        allocator, rec, offset = _symm_mem.find_owner(int(tensor.data_ptr()))
        if rec is None or allocator.requires_nccl_comm or offset % VEC_BYTES:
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
        raise RuntimeError("pyccl: this backend belongs to no process group")


def _aligned(tensor: torch.Tensor, copy: bool = True) -> torch.Tensor:
    # The kernels need 16-byte aligned addresses. Only a view at an unaligned
    # offset gets a copy. clone() keeps the dense layout, and the kernels read
    # the elements in storage order. For an output, copy=False gives an empty
    # buffer of the same layout.
    if tensor.data_ptr() % VEC_BYTES == 0:
        return tensor
    return tensor.clone() if copy else torch.empty_like(tensor)


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    view = nccl_view(tensor)
    return view.as_strided((view.numel(),), (1,)).view(torch.uint8)


def _backend_options(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> PyCCLOptions:
    if pg_options is not None and not isinstance(pg_options, BackendBase.Options):
        raise TypeError(
            f"pyccl pg_options must be PyCCLOptions, got {type(pg_options).__name__}"
        )
    options = PyCCLOptions(
        is_high_priority_stream=getattr(pg_options, "is_high_priority_stream", False),
        timeout=dist_opts.timeout,
        cost_model=getattr(pg_options, "cost_model", None),
        net=getattr(pg_options, "net", None),
    )
    options.global_ranks_in_group = dist_opts.global_ranks_in_group
    options.group_name = dist_opts.group_id
    return options


def _create(dist_opts: _DistributedBackendOptions, pg_options: object) -> PyCCLBackend:
    backend = PyCCLBackend(
        dist_opts.store,
        dist_opts.group_rank,
        dist_opts.group_size,
        _backend_options(dist_opts, pg_options),
        resolve_device(dist_opts),
    )
    group = getattr(dist_opts, "process_group", None)
    if group is not None:
        backend._group = weakref.ref(group)
    return backend


def register() -> None:
    if BACKEND_NAME in dist.Backend.backend_list:
        return
    dist.Backend.register_backend(
        BACKEND_NAME, _create, extended_api=True, devices=["cuda"]
    )
