# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import dataclasses
import logging
import os
import sys
import threading
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends._compat import BackendBase
from torchpyimpl.distributed.backends.pyccl._options import (
    agree,
    BACKEND_NAME,
    PycclOptions,
    SETTINGS,
)
from torchpyimpl.distributed.backends.pyccl._types import check_tensor, flat, reduction
from torchpyimpl.distributed.backends.pyccl._work import PycclWork
from torchpyimpl.distributed.comms.pyccl._multinode import MultiNodeCommunicator


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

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


SHRINK_DEFAULT: int = 0
SHRINK_ABORT: int = 1
ERROR_HANDLING_ENV: str = "PYCCL_ASYNC_ERROR_HANDLING"
WATCHDOG_INTERVAL_S: float = 0.1
logger: logging.Logger = logging.getLogger(__name__)


class _Watchdog:
    def __init__(self, comm: MultiNodeCommunicator, *, teardown: bool) -> None:
        self._comm = comm
        self._teardown = teardown
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="pyccl-watchdog", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not threading.current_thread():
            self._thread.join()

    def _run(self) -> None:
        while not self._stop.wait(WATCHDOG_INTERVAL_S):
            error = self._comm.error()
            if error is None or not error.code:
                continue
            logger.error("%s", error)
            if self._teardown:
                logger.error(
                    "pyccl: the watchdog stops the process. Set %s=0 to keep the "
                    "process and get the error from the next call",
                    ERROR_HANDLING_ENV,
                )
                sys.stderr.flush()
                os.abort()
            return


@dataclasses.dataclass
class _Window:
    sends: list[tuple[torch.Tensor, int]] = dataclasses.field(default_factory=list)
    recvs: list[tuple[torch.Tensor, int]] = dataclasses.field(default_factory=list)
    tensors: list[torch.Tensor] = dataclasses.field(default_factory=list)
    works: list[PycclWork] = dataclasses.field(default_factory=list)


class PycclBackend(BackendBase):
    Options = PycclOptions

    def __init__(
        self,
        store: dist.Store | None,
        rank: int,
        size: int,
        device: torch.device,
        *,
        timeout: timedelta,
        name: str = BACKEND_NAME,
        options: PycclOptions | None = None,
        teardown: bool = True,
        comm: MultiNodeCommunicator | None = None,
    ) -> None:
        super().__init__(rank, size)
        own: PycclOptions = PycclOptions() if options is None else copy.copy(options)
        settings = own.settings()
        own._timeout = timeout
        self._device = device
        self._name = name
        self._timeout = timeout
        self._options = own
        self._teardown = teardown
        if comm is None:
            if store is None:
                raise ValueError("PycclBackend needs a store or a communicator")
            agree(store, f"{name}/options", rank, size, own)
            comm = MultiNodeCommunicator(
                store, rank, size, device, name=name, timeout=timeout, **settings
            )
        self._comm = comm
        self._splits = 0
        self._stream = torch.cuda.Stream(device=device)
        self._window: _Window | None = None
        self._watchdog = _Watchdog(self._comm, teardown=teardown)

    def __repr__(self) -> str:
        return f"PycclBackend(rank={self.rank()}, size={self.size()}, device={self._device})"

    def getBackendName(self) -> str:
        return BACKEND_NAME

    def shutdown(self) -> None:
        self._watchdog.stop()
        self._comm.close()

    def abort(self) -> None:
        self._watchdog.stop()
        self._comm.abort()

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def communicator(self) -> MultiNodeCommunicator:
        return self._comm

    @property
    def supports_coalescing(self) -> bool:
        return True

    @property
    def options(self) -> PycclOptions:
        return self._options

    @property
    def supports_splitting(self) -> bool:
        return True

    @property
    def supports_shrinking(self) -> bool:
        return True

    def comm_split_count(self) -> int:
        return self._splits

    def perform_nocolor_split(self, device: torch.device) -> None:
        pass

    def split(
        self, store: dist.Store, ranks: Sequence[int], opts: object
    ) -> PycclBackend | None:
        options = self._inherit(opts)
        split = self._splits
        self._splits += 1
        members = list(ranks)
        if self.rank() not in members:
            return None
        group = getattr(opts, "group_name", "") or "group"
        return self._derived(
            store,
            members.index(self.rank()),
            len(members),
            f"{self._comm.name}/split{split}/{group}",
            _timeout(opts, self._timeout),
            options,
        )

    def merge(
        self, store: dist.Store, opts: object, rank: int, size: int
    ) -> PycclBackend:
        return self._derived(
            store,
            rank,
            size,
            "pyccl/merge",
            _timeout(opts, self._timeout),
            self._inherit(opts),
        )

    def shrink(
        self,
        ranks_to_exclude: Sequence[int],
        shrink_flags: int = 0,
        opts_override: object = None,
    ) -> PycclBackend:
        if opts_override is not None:
            self._check_shrink_options(opts_override)
        if shrink_flags not in (SHRINK_DEFAULT, SHRINK_ABORT):
            raise ValueError(f"pyccl: unknown shrink flags {shrink_flags}")
        abort = shrink_flags == SHRINK_ABORT
        if abort:
            self._watchdog.stop()
        comm = self._comm.shrink(ranks_to_exclude, abort=abort)
        return PycclBackend(
            None,
            comm.rank,
            comm.world_size,
            self._device,
            timeout=self._timeout,
            name=comm.name,
            options=self._options,
            teardown=self._teardown,
            comm=comm,
        )

    def _derived(
        self,
        store: dist.Store,
        rank: int,
        size: int,
        name: str,
        timeout: timedelta,
        options: PycclOptions,
    ) -> PycclBackend:
        return PycclBackend(
            store,
            rank,
            size,
            self._device,
            timeout=timeout,
            name=name,
            options=options,
            teardown=self._teardown,
        )

    def _inherit(self, opts: object) -> PycclOptions:
        if isinstance(opts, PycclOptions):
            return opts
        if opts is None or type(opts) is BackendBase.Options:
            return self._options
        raise TypeError(
            f"pyccl takes PycclBackend.Options as pg_options, got {type(opts).__name__}"
        )

    def _check_shrink_options(self, opts: object) -> None:
        theirs = self._inherit(opts).settings()
        mine = self._options.settings()
        differ = [
            f"{name}={theirs[name]!r} (parent {mine[name]!r})"
            for name in (*SETTINGS, "node")
            if theirs[name] != mine[name]
        ]
        if differ:
            raise ValueError(
                "pyccl: shrink_group keeps the options of the parent group. These "
                f"pg_options are different: {', '.join(differ)}"
            )

    def supports_tensor_alloc(self, device: torch.device | int) -> bool:
        if isinstance(device, int):
            return device == self._device.index
        device = torch.device(device)
        index = torch.cuda.current_device() if device.index is None else device.index
        return device.type == "cuda" and index == self._device.index

    def allocate_tensor(
        self, size: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        if not self.supports_tensor_alloc(device):
            raise ValueError(
                f"pyccl allocate_tensor: the device is {device}, but the group uses "
                f"{self._device}"
            )
        return symm_mem.empty(size, dtype=dtype, device=self._device)

    def allreduce(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceOptions
    ) -> PycclWork:
        tensor = self._single(tensors, "allreduce")
        view, op, factor = reduction(opts.reduceOp, tensor)
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.all_reduce(view, op, factor=factor),
            [tensor],
        )

    def allreduce_coalesced(
        self, tensors: Sequence[torch.Tensor], opts: AllreduceCoalescedOptions
    ) -> PycclWork:
        for t in tensors:
            check_tensor(t, self._device, "allreduce_coalesced")
        plans = [reduction(opts.reduceOp, t) for t in tensors]

        def run() -> None:
            for view, op, factor in plans:
                self._comm.all_reduce(view, op, factor=factor)

        return self._launch(opts.asyncOp, run, list(tensors))

    def broadcast(
        self, tensors: Sequence[torch.Tensor], opts: BroadcastOptions
    ) -> PycclWork:
        tensor = self._single(tensors, "broadcast")
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.broadcast(flat(tensor), opts.rootRank),
            [tensor],
        )

    def reduce(self, tensors: Sequence[torch.Tensor], opts: ReduceOptions) -> PycclWork:
        tensor = self._single(tensors, "reduce")
        view, op, factor = reduction(opts.reduceOp, tensor)
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.reduce(view, opts.rootRank, op, factor=factor),
            [tensor],
        )

    def all_gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: AllgatherOptions
    ) -> PycclWork:
        self._check(output, input, op="all_gather_single")
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.all_gather(flat(output), flat(input)),
            [output],
            keep=[input],
        )

    def all_gather_single_coalesced(
        self,
        outputs: Sequence[torch.Tensor],
        inputs: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> PycclWork:
        self._check(*outputs, *inputs, op="all_gather_single_coalesced")

        def run() -> None:
            for out, inp in zip(outputs, inputs):
                self._comm.all_gather(flat(out), flat(inp))

        return self._launch(opts.asyncOp, run, list(outputs), keep=list(inputs))

    def allgather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: AllgatherOptions,
    ) -> PycclWork:
        inp = self._single(input_tensors, "allgather")
        outs = self._per_rank(self._single_list(output_tensors, "allgather"), inp)
        if all(o.numel() == inp.numel() for o in outs):

            def run() -> None:
                buf = torch.empty(
                    (self.size(), *inp.shape), dtype=inp.dtype, device=self._device
                )
                self._comm.all_gather(flat(buf), flat(inp))
                for out, part in zip(outs, buf):
                    out.copy_(part)

        else:

            def run() -> None:
                peers = [p for p in range(self.size()) if p != self.rank()]
                sends = [(flat(inp), p) for p in peers]
                recvs = [(flat(outs[p]), p) for p in peers]
                self._comm.batch_p2p(sends, recvs)
                outs[self.rank()].copy_(inp)

        return self._launch(opts.asyncOp, run, outs, keep=[inp])

    def reduce_scatter_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: ReduceScatterOptions
    ) -> PycclWork:
        self._check(output, input, op="reduce_scatter_single")
        view, op, factor = reduction(opts.reduceOp, output)
        source, _, _ = reduction(opts.reduceOp, input)
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.reduce_scatter(view, source, op, factor=factor),
            [output],
            keep=[input],
        )

    def reduce_scatter_single_coalesced(
        self,
        outputs: Sequence[torch.Tensor],
        inputs: Sequence[torch.Tensor],
        opts: ReduceScatterOptions,
    ) -> PycclWork:
        self._check(*outputs, *inputs, op="reduce_scatter_single_coalesced")
        plans = [
            (reduction(opts.reduceOp, o), reduction(opts.reduceOp, i)[0])
            for o, i in zip(outputs, inputs)
        ]

        def run() -> None:
            for (view, op, factor), source in plans:
                self._comm.reduce_scatter(view, source, op, factor=factor)

        return self._launch(opts.asyncOp, run, list(outputs), keep=list(inputs))

    def reduce_scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ReduceScatterOptions,
    ) -> PycclWork:
        out = self._single(output_tensors, "reduce_scatter")
        ins = self._per_rank(self._single_list(input_tensors, "reduce_scatter"), out)
        view, op, factor = reduction(opts.reduceOp, out)

        def run() -> None:
            source = torch.cat([i.reshape(-1) for i in ins])
            self._comm.reduce_scatter(
                view, reduction(opts.reduceOp, source)[0], op, factor=factor
            )

        return self._launch(opts.asyncOp, run, [out], keep=ins)

    def all_to_all_single(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_split_sizes: list[int],
        input_split_sizes: list[int],
        opts: AllToAllOptions,
    ) -> PycclWork:
        self._check(output, input, op="all_to_all_single")
        if not output_split_sizes and not input_split_sizes:
            return self._launch(
                opts.asyncOp,
                lambda: self._comm.all_to_all(flat(output), flat(input)),
                [output],
                keep=[input],
            )
        out_splits = _element_splits(output, output_split_sizes, self.size())
        in_splits = _element_splits(input, input_split_sizes, self.size())
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.all_to_allv(
                flat(output), flat(input), out_splits, in_splits
            ),
            [output],
            keep=[input],
        )

    def alltoall(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[torch.Tensor],
        opts: AllToAllOptions,
    ) -> PycclWork:
        if len(output_tensors) != self.size() or len(input_tensors) != self.size():
            raise ValueError(
                f"pyccl all_to_all needs {self.size()} tensors on each side"
            )
        self._check(*output_tensors, *input_tensors, op="all_to_all")
        outs, ins = list(output_tensors), list(input_tensors)
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.all_to_allv_list(
                [_bytes(t) for t in outs], [_bytes(t) for t in ins]
            ),
            outs,
            keep=ins,
        )

    def gather(
        self,
        output_tensors: Sequence[Sequence[torch.Tensor]],
        input_tensors: Sequence[torch.Tensor],
        opts: GatherOptions,
    ) -> PycclWork:
        inp = self._single(input_tensors, "gather")
        root = opts.rootRank
        if self.rank() != root:
            return self._launch(
                opts.asyncOp,
                lambda: self._comm.gather(None, flat(inp), root),
                [],
                keep=[inp],
            )
        outs = self._per_rank(self._single_list(output_tensors, "gather"), inp)

        def run() -> None:
            buf = torch.empty(
                (self.size(), *inp.shape), dtype=inp.dtype, device=self._device
            )
            self._comm.gather(flat(buf), flat(inp), root)
            for out, part in zip(outs, buf):
                out.copy_(part)

        return self._launch(opts.asyncOp, run, outs, keep=[inp])

    def gather_single(
        self, output: torch.Tensor, input: torch.Tensor, opts: GatherOptions
    ) -> PycclWork:
        check_tensor(input, self._device, "gather_single")
        root = opts.rootRank
        if self.rank() != root:
            return self._launch(
                opts.asyncOp,
                lambda: self._comm.gather(None, flat(input), root),
                [],
                keep=[input],
            )
        check_tensor(output, self._device, "gather_single")
        return self._launch(
            opts.asyncOp,
            lambda: self._comm.gather(flat(output), flat(input), root),
            [output],
            keep=[input],
        )

    def scatter(
        self,
        output_tensors: Sequence[torch.Tensor],
        input_tensors: Sequence[Sequence[torch.Tensor]],
        opts: ScatterOptions,
    ) -> PycclWork:
        out = self._single(output_tensors, "scatter")
        root = opts.rootRank
        if self.rank() != root:
            return self._launch(
                opts.asyncOp, lambda: self._comm.scatter(flat(out), None, root), [out]
            )
        ins = self._per_rank(self._single_list(input_tensors, "scatter"), out)

        def run() -> None:
            source = torch.cat([flat(i) for i in ins])
            self._comm.scatter(flat(out), source, root)

        return self._launch(opts.asyncOp, run, [out], keep=ins)

    def barrier(self, opts: BarrierOptions) -> PycclWork:
        return self._launch(opts.asyncOp, self._comm.barrier, [], sync_host=True)

    def send(
        self, tensors: Sequence[torch.Tensor], dstRank: int, tag: int
    ) -> PycclWork:
        tensor = self._single(tensors, "send")
        return self._p2p(sends=[(flat(tensor), dstRank)], tensor=tensor)

    def recv(
        self, tensors: Sequence[torch.Tensor], srcRank: int, tag: int
    ) -> PycclWork:
        tensor = self._single(tensors, "recv")
        return self._p2p(recvs=[(flat(tensor), srcRank)], tensor=tensor)

    def recv_anysource(self, tensors: Sequence[torch.Tensor], tag: int) -> PycclWork:
        tensor = self._single(tensors, "recv_anysource")
        if self._window is not None:
            raise RuntimeError(
                "pyccl: a receive from any source cannot be in a coalescing window"
            )
        return self._launch(True, lambda: self._comm.recv_any(flat(tensor)), [tensor])

    recvAnysource = recv_anysource

    def start_coalescing(self) -> None:
        if self._window is not None:
            raise RuntimeError("pyccl: start_coalescing called two times")
        self._window = _Window()

    def end_coalescing(self) -> PycclWork:
        window = self._window
        if window is None:
            raise RuntimeError("pyccl: end_coalescing with no start_coalescing")
        self._window = None
        work = self._launch(
            True,
            lambda: self._comm.batch_p2p(window.sends, window.recvs),
            window.tensors,
        )
        for pending in window.works:
            pending.launched(work._recorded(), self._stream)
        return work

    def _p2p(
        self,
        *,
        tensor: torch.Tensor,
        sends: list[tuple[torch.Tensor, int]] | None = None,
        recvs: list[tuple[torch.Tensor, int]] | None = None,
    ) -> PycclWork:
        sends, recvs = sends or [], recvs or []
        window = self._window
        if window is None:
            return self._launch(
                True, lambda: self._comm.batch_p2p(sends, recvs), [tensor]
            )
        window.sends += sends
        window.recvs += recvs
        window.tensors.append(tensor)
        work = PycclWork(self._device, self._stream, None, [tensor])
        window.works.append(work)
        return work

    _allgather_base = all_gather_single
    allgather_into_tensor_coalesced = all_gather_single_coalesced
    _reduce_scatter_base = reduce_scatter_single
    reduce_scatter_tensor_coalesced = reduce_scatter_single_coalesced
    alltoall_base = all_to_all_single

    def _launch(
        self,
        async_op: bool,
        run: Callable[[], int | None],
        result: list[torch.Tensor],
        *,
        keep: Sequence[torch.Tensor] = (),
        sync_host: bool = False,
    ) -> PycclWork:
        current = torch.cuda.current_stream(self._device.index)
        stream = current
        if async_op:
            self._stream.wait_stream(current)
            stream = self._stream
        with torch.cuda.device(self._device), torch.cuda.stream(stream):
            source = run()
        if stream is not current:
            for t in (*result, *keep):
                t.record_stream(stream)
        event = torch.cuda.Event()
        event.record(stream)
        return PycclWork(
            self._device, stream, event, result, sync_host=sync_host, source=source
        )

    def _single(self, tensors: Sequence[torch.Tensor], op: str) -> torch.Tensor:
        if len(tensors) != 1:
            raise ValueError(
                f"pyccl {op} needs one tensor for each process, got {len(tensors)}"
            )
        check_tensor(tensors[0], self._device, op)
        return tensors[0]

    def _single_list(
        self, lists: Sequence[Sequence[torch.Tensor]], op: str
    ) -> list[torch.Tensor]:
        if len(lists) != 1:
            raise ValueError(
                f"pyccl {op} needs one tensor list for each process, got {len(lists)}"
            )
        return list(lists[0])

    def _per_rank(
        self, tensors: list[torch.Tensor], like: torch.Tensor
    ) -> list[torch.Tensor]:
        if len(tensors) != self.size():
            raise ValueError(
                f"pyccl needs {self.size()} tensors, one for each rank, got {len(tensors)}"
            )
        for t in tensors:
            check_tensor(t, self._device, "collective")
            if t.dtype != like.dtype:
                raise TypeError(f"pyccl: dtype {t.dtype} is not {like.dtype}")
        return tensors

    def _check(self, *tensors: torch.Tensor, op: str) -> None:
        for t in tensors:
            check_tensor(t, self._device, op)


def _element_splits(
    tensor: torch.Tensor, sizes: list[int], world_size: int
) -> list[int]:
    rows = tensor.shape[0] if tensor.dim() else 1
    if not sizes and rows % world_size == 0:
        sizes = [rows // world_size] * world_size
    if len(sizes) != world_size or sum(sizes) != rows:
        raise ValueError(
            f"pyccl all_to_all_single: split sizes {sizes} do not match "
            f"{rows} rows and {world_size} ranks"
        )
    per_row = flat(tensor).numel() // rows if rows else 0
    return [n * per_row for n in sizes]


def _bytes(tensor: torch.Tensor) -> torch.Tensor:
    return flat(tensor).view(torch.uint8)


def resolve_device(opts: _DistributedBackendOptions) -> torch.device:
    pg = opts.process_group
    if pg is not None and pg.bound_device_id is not None:
        return pg.bound_device_id
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("pyccl needs a CUDA device")
    ranks = opts.global_ranks_in_group
    global_rank = ranks[opts.group_rank] if ranks else opts.group_rank
    local_rank = dist.get_node_local_rank(fallback_rank=global_rank)
    device = torch.device("cuda", local_rank % count)
    if pg is not None:
        pg.bound_device_id = device
    return device


def _timeout(opts: object, default: timedelta) -> timedelta:
    timeout = getattr(opts, "_timeout", None)
    return (
        timeout
        if isinstance(timeout, timedelta) and timeout > timedelta(0)
        else default
    )


def _group_name(dist_opts: _DistributedBackendOptions) -> str:
    parent = getattr(dist_opts.split_from, "communicator", None)
    if parent is None:
        return f"pyccl/{dist_opts.group_id}"
    return f"{parent.name}/{dist_opts.group_id}"


def _options_for(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> PycclOptions:
    if isinstance(pg_options, PycclOptions):
        return pg_options
    if pg_options is not None and type(pg_options) is not BackendBase.Options:
        raise TypeError(
            f"pyccl takes PycclBackend.Options as pg_options, got "
            f"{type(pg_options).__name__}"
        )
    parent = dist_opts.split_from
    if isinstance(parent, PycclBackend):
        return parent.options
    return PycclOptions()


def _create_backend(
    dist_opts: _DistributedBackendOptions, pg_options: object
) -> PycclBackend:
    backend = PycclBackend(
        dist_opts.store,
        dist_opts.group_rank,
        dist_opts.group_size,
        resolve_device(dist_opts),
        timeout=dist_opts.timeout,
        name=_group_name(dist_opts),
        options=_options_for(dist_opts, pg_options),
        teardown=os.environ.get(ERROR_HANDLING_ENV, "1") != "0",
    )
    backend.options.group_name = dist_opts.group_id
    backend.options.global_ranks_in_group = dist_opts.global_ranks_in_group
    return backend


def register() -> None:
    if BACKEND_NAME in dist.Backend.backend_list:
        return
    dist.Backend.register_backend(
        BACKEND_NAME, _create_backend, extended_api=True, devices=["cuda"]
    )
