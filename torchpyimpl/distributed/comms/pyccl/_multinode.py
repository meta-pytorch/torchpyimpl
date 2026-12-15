# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import timedelta

import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import _ops
from torchpyimpl.distributed.comms.pyccl._communicator import (
    _device_index,
    Communicator,
    DEFAULT_SCRATCH_BYTES,
    DEFAULT_TIMEOUT,
)
from torchpyimpl.distributed.comms.pyccl._ops import LEVEL_ONE_OPS, ReduceOp
from torchpyimpl.distributed.comms.pyccl._streams import StreamOrder
from torchpyimpl.distributed.comms.pyccl.algorithms import net
from torchpyimpl.distributed.comms.pyccl.algorithms._common import VEC_BYTES


DEFAULT_NET_CHUNK_BYTES: int = 4 << 20
DEFAULT_LL_BYTES: int = 256 << 10
DEFAULT_NET_LAG: int = 2


@dataclass(frozen=True)
class Topology:
    rank: int
    world_size: int
    nodes: tuple[tuple[int, ...], ...]

    @property
    def node(self) -> int:
        return next(i for i, ranks in enumerate(self.nodes) if self.rank in ranks)

    @property
    def local_rank(self) -> int:
        return self.nodes[self.node].index(self.rank)

    @property
    def local_size(self) -> int:
        return len(self.nodes[self.node])

    @property
    def rail(self) -> tuple[int, ...]:
        return tuple(ranks[self.local_rank] for ranks in self.nodes)


def discover(
    store: dist.Store, prefix: str, rank: int, world_size: int, node: str
) -> Topology:
    store.set(f"{prefix}/node/{rank}", node)
    names = [store.get(f"{prefix}/node/{r}").decode() for r in range(world_size)]
    groups: dict[str, list[int]] = {}
    for r, name in enumerate(names):
        groups.setdefault(name, []).append(r)
    nodes = tuple(tuple(g) for g in sorted(groups.values(), key=lambda g: g[0]))
    sizes = {len(g) for g in nodes}
    if len(sizes) != 1:
        raise RuntimeError(
            f"pyccl: all nodes must have the same number of ranks, got "
            f"{[len(g) for g in nodes]}"
        )
    return Topology(rank, world_size, nodes)


def _round_up(n: int, unit: int) -> int:
    return (n + unit - 1) // unit * unit


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _aligned(t: torch.Tensor, unit: int) -> torch.Tensor:
    if t.data_ptr() % unit == 0:
        return t
    staging = torch.empty_like(t)
    staging.copy_(t)
    return staging


class MultiNodeCommunicator:
    def __init__(
        self,
        store: dist.Store,
        rank: int,
        world_size: int,
        device: torch.device | int,
        *,
        name: str = "pyccl",
        node: str | None = None,
        scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
        net_chunk_bytes: int = DEFAULT_NET_CHUNK_BYTES,
        ll_bytes: int = DEFAULT_LL_BYTES,
        net_lag: int = DEFAULT_NET_LAG,
        timeout: timedelta = DEFAULT_TIMEOUT,
    ) -> None:
        index = _device_index(device)
        self.name = name
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", index)
        self._index = index
        self.topology = discover(
            store,
            f"{name}/topology",
            rank,
            world_size,
            node or os.environ.get("PYCCL_NODE") or socket.gethostname(),
        )
        topo = self.topology
        self.nodes = len(topo.nodes)
        self.local_size = topo.local_size
        self._timeout_ns = int(timeout.total_seconds() * 1e9)
        self._lag = net_lag
        self._bounded = self._timeout_ns > 0
        self._order = StreamOrder(index)
        self._loaded: dict[tuple[Any, ...], Callable[..., None]] = {}
        self.local: Communicator | None = None
        if self.local_size > 1 or self.nodes == 1:
            self.local = Communicator(
                dist.PrefixStore(f"{name}/local{topo.node}", store),
                topo.local_rank,
                self.local_size,
                index,
                name=f"{name}.local{topo.node}",
                scratch_bytes=scratch_bytes,
                timeout=timeout,
            )
        self.transport: Any = None
        self.layout: net.Layout | None = None
        if self.nodes > 1:
            from torchpyimpl.distributed.comms.pyccl.net._transport import Transport

            self.layout = net.layout(self.nodes, net_chunk_bytes, ll_bytes, net_lag)
            self.transport = Transport(
                store,
                f"{name}/net/rail{topo.local_rank}",
                topo.node,
                self.nodes,
                index,
                self.layout.nbytes,
            )
            self._region = self.transport.region.tensor
        self._order_index = torch.tensor(
            [
                topo.nodes[m][l]
                for l in range(self.local_size)
                for m in range(self.nodes)
            ],
            dtype=torch.int64,
            device=self.device,
        )

    def __repr__(self) -> str:
        return (
            f"MultiNodeCommunicator(name={self.name!r}, rank={self.rank}, "
            f"world_size={self.world_size}, nodes={self.nodes}, "
            f"local_size={self.local_size}, device={self.device})"
        )

    def close(self) -> None:
        if self.transport is not None:
            self.transport.close()
            self.transport = None

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        self._check("all_reduce", tensor)
        _ops.check("all_reduce", op, tensor.dtype, factor)
        if not tensor.numel():
            return
        if self.nodes == 1:
            self._local().all_reduce(tensor, op, factor=factor)
            return
        with torch.cuda.device(self._index):
            self._all_reduce(tensor, op, factor or 1.0)

    def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        self._check("all_gather", output, input)
        self._check_sizes("all_gather", output, input)
        if not input.numel():
            return
        if self.nodes == 1:
            self._local().all_gather(output, input)
            return
        with torch.cuda.device(self._index):
            self._all_gather(output.view(-1), input.view(-1))

    def reduce_scatter(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        self._check("reduce_scatter", output, input)
        self._check_sizes("reduce_scatter", input, output)
        _ops.check("reduce_scatter", op, output.dtype, factor)
        if not output.numel():
            return
        if self.nodes == 1:
            self._local().reduce_scatter(output, input, op, factor=factor)
            return
        with torch.cuda.device(self._index):
            self._reduce_scatter(output.view(-1), input.view(-1), op, factor or 1.0)

    def broadcast(self, tensor: torch.Tensor, root: int) -> None:
        self._check("broadcast", tensor)
        self._check_root("broadcast", root)
        if not tensor.numel():
            return
        topo = self.topology
        root_node = next(m for m, ranks in enumerate(topo.nodes) if root in ranks)
        root_local = topo.nodes[root_node].index(root)
        with torch.cuda.device(self._index):
            if self.nodes > 1 and topo.local_rank == root_local:
                self._net_broadcast(tensor.view(-1), root_node)
            if self.local is not None:
                self.local.broadcast(tensor, root_local)

    def reduce(
        self,
        tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        if self.nodes == 1:
            self._local().reduce(tensor, root, op, factor=factor)
            return
        self._check_root("reduce", root)
        work = tensor if self.rank == root else tensor.clone()
        self.all_reduce(work, op, factor=factor)

    def gather(
        self, output: torch.Tensor | None, input: torch.Tensor, root: int
    ) -> None:
        if self.nodes == 1:
            self._local().gather(output, input, root)
            return
        self._check_root("gather", root)
        if self.rank != root:
            output = None
        elif output is None:
            raise ValueError("gather: the root needs an output tensor")
        if output is None:
            output = torch.empty(
                self.world_size * input.numel(), dtype=input.dtype, device=self.device
            )
        self.all_gather(output, input)

    def scatter(
        self, output: torch.Tensor, input: torch.Tensor | None, root: int
    ) -> None:
        if self.nodes == 1:
            self._local().scatter(output, input, root)
            return
        self._check_root("scatter", root)
        n = output.numel()
        if self.rank != root:
            input = None
        elif input is None:
            raise ValueError("scatter: the root needs an input tensor")
        if input is None:
            input = torch.empty(
                self.world_size * n, dtype=output.dtype, device=self.device
            )
        else:
            self._check("scatter", input)
            self._check_sizes("scatter", input, output)
            input = input.clone()
        self.broadcast(input, root)
        output.view(-1).copy_(input.view(-1)[self.rank * n : (self.rank + 1) * n])

    def all_to_all(self, output: torch.Tensor, input: torch.Tensor) -> None:
        self._one_node("all_to_all").all_to_all(output, input)

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([(tensor, peer)], [])

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([], [(tensor, peer)])

    def batch_p2p(
        self,
        sends: Sequence[tuple[torch.Tensor, int]],
        recvs: Sequence[tuple[torch.Tensor, int]],
    ) -> None:
        self._one_node("batch_p2p").batch_p2p(sends, recvs)

    def barrier(self) -> None:
        if self.nodes == 1:
            self._local().barrier()
            return
        if self.local is not None:
            self.local.barrier()
        with torch.cuda.device(self._index):
            self._exchange(net.Phase.ALL_GATHER, 0, self._stream())
        if self.local is not None:
            self.local.barrier()

    def _all_reduce(self, tensor: torch.Tensor, op: ReduceOp, scale: float) -> None:
        if self.local is None:
            self._net_all_reduce(tensor, op, scale)
            return
        local_size = self.local_size
        align = local_size * max(1, VEC_BYTES // tensor.element_size())
        padded = -(-tensor.numel() // align) * align
        work = tensor
        if padded != tensor.numel() or tensor.data_ptr() % VEC_BYTES:
            work = torch.empty(padded, dtype=tensor.dtype, device=self.device)
            work[: tensor.numel()].copy_(tensor.view(-1))
            work[tensor.numel() :].zero_()
        shard = torch.empty(
            padded // local_size, dtype=tensor.dtype, device=self.device
        )
        level_one = LEVEL_ONE_OPS.get(op, op)
        self.local.reduce_scatter(shard, work.view(-1), level_one)
        self._net_all_reduce(shard, op, scale)
        self.local.all_gather(work.view(-1), shard)
        if work is not tensor:
            tensor.view(-1).copy_(work[: tensor.numel()])

    def _all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if self.local is None:
            self._net_all_gather(output.view(torch.uint8), input.view(torch.uint8))
            return
        n = input.numel()
        rail = torch.empty(self.nodes * n, dtype=input.dtype, device=self.device)
        self._net_all_gather(rail.view(torch.uint8), input.view(torch.uint8))
        gathered = torch.empty(
            self.local_size * self.nodes * n, dtype=input.dtype, device=self.device
        )
        self.local.all_gather(gathered, rail)
        output.view(self.world_size, n).index_copy_(
            0, self._order_index, gathered.view(-1, n)
        )

    def _reduce_scatter(
        self, output: torch.Tensor, input: torch.Tensor, op: ReduceOp, scale: float
    ) -> None:
        if self.local is None:
            self._net_reduce_scatter(output, input, op, scale)
            return
        n = output.numel()
        ordered = input.view(self.world_size, n).index_select(0, self._order_index)
        rail = torch.empty(self.nodes * n, dtype=input.dtype, device=self.device)
        self.local.reduce_scatter(rail, ordered.view(-1), LEVEL_ONE_OPS.get(op, op))
        self._net_reduce_scatter(output, rail, op, scale)

    def _net_all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        layout, t = self._net()
        self._exchange_kernel(net.Phase.ALL_GATHER)
        stream = self._stream()
        region = self._region
        nbytes = input.numel()
        for off in range(0, nbytes, layout.span):
            size = min(layout.span, nbytes - off)
            region[layout.ag_send : layout.ag_send + size].copy_(
                input[off : off + size]
            )
            self._exchange(net.Phase.ALL_GATHER, self.nodes * size, stream, size)
            for m in range(self.nodes):
                dst = output[m * nbytes + off : m * nbytes + off + size]
                if m == t.me:
                    dst.copy_(input[off : off + size])
                else:
                    start = layout.ag + m * layout.span
                    dst.copy_(region[start : start + size])

    def _net_broadcast(self, tensor: torch.Tensor, root_node: int) -> None:
        layout, t = self._net()
        self._exchange_kernel(net.Phase.ALL_GATHER)
        stream = self._stream()
        region = self._region
        raw = tensor.view(torch.uint8)
        nbytes = raw.numel()
        for off in range(0, nbytes, layout.span):
            size = min(layout.span, nbytes - off)
            if t.me == root_node:
                region[layout.ag_send : layout.ag_send + size].copy_(
                    raw[off : off + size]
                )
                self._exchange(net.Phase.ALL_GATHER, (t.me + 1) * size, stream, size)
            else:
                self._exchange(net.Phase.ALL_GATHER, 0, stream, size)
                start = layout.ag + root_node * layout.span
                raw[off : off + size].copy_(region[start : start + size])

    def _net_reduce_scatter(
        self, output: torch.Tensor, input: torch.Tensor, op: ReduceOp, scale: float
    ) -> None:
        layout, t = self._net()
        itemsize = output.element_size()
        work = _aligned(output, VEC_BYTES)
        n = output.numel()
        per = layout.span // itemsize
        region = self._region
        raw = input.view(torch.uint8)
        for start in range(0, n, per):
            count = min(per, n - start)
            size = count * itemsize
            split = _round_up(size, VEC_BYTES)
            unit = VEC_BYTES if size % VEC_BYTES == 0 else itemsize
            reduce = self._reduce_kernel(output.dtype, unit, op)
            self._exchange_kernel(net.Phase.REDUCE_SCATTER)
            stream = self._stream()
            for m in range(self.nodes):
                src = (m * n + start) * itemsize
                dst = layout.send + m * split
                region[dst : dst + size].copy_(raw[src : src + size])
            self._exchange(net.Phase.REDUCE_SCATTER, self.nodes * split, stream, split)
            self._reduce_into(
                reduce,
                work.data_ptr() + start * itemsize,
                size // unit,
                split,
                scale,
                stream,
            )
        if work is not output:
            output.copy_(work)

    def _reduce_kernel(
        self, dtype: torch.dtype, unit: int, op: ReduceOp
    ) -> Callable[..., None]:
        return self._kernel(
            net.reduce_kernel,
            self.nodes,
            self.world_size,
            dtype,
            unit // dtype.itemsize,
            int(op),
        )

    def _exchange_kernel(self, phase: net.Phase) -> Callable[..., None]:
        _, t = self._net()
        return self._kernel(
            net.exchange_kernel, phase, self.nodes, t.qps_per_peer, self._bounded
        )

    def _reduce_into(
        self,
        kernel: Callable[..., None],
        out: int,
        count: int,
        split: int,
        scale: float,
        stream: int,
    ) -> None:
        layout, t = self._net()
        kernel(
            t.region.ptr,
            out,
            t.me,
            count,
            split,
            layout.span,
            layout.send,
            layout.rs,
            layout.ag_send,
            scale,
            net.reduce_blocks(count),
            stream,
        )

    def _net_all_reduce(self, tensor: torch.Tensor, op: ReduceOp, scale: float) -> None:
        layout, _ = self._net()
        nbytes = _nbytes(tensor)
        flat = tensor.view(-1)
        if nbytes <= layout.ll_cap and nbytes % 4 == 0:
            work = _aligned(flat, VEC_BYTES)
            self._ll(work, nbytes, op, scale)
        else:
            work = _aligned(flat, VEC_BYTES)
            self._pipelined(work, nbytes, op, scale)
        if work is not flat:
            flat.copy_(work)

    def _kernel(
        self, fn: Callable[..., Callable[..., None]], *key: Any
    ) -> Callable[..., None]:
        kernel = self._loaded.get((fn, *key))
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"pyccl: the first call of {fn.__name__} {key} is in a CUDA graph "
                    f"capture. Do the same call one time before the capture"
                )
            torch.cuda.synchronize(self._index)
            kernel = fn(*key, self._index)
            self._loaded[(fn, *key)] = kernel
        return kernel

    def _one_node(self, name: str) -> Communicator:
        if self.nodes > 1:
            raise NotImplementedError(
                f"pyccl: {name} between nodes is not available. Use NCCL for this "
                f"operation."
            )
        return self._local()

    def _check_root(self, name: str, root: int) -> None:
        if not 0 <= root < self.world_size:
            raise ValueError(
                f"{name}: rank {root} is not in a world of {self.world_size}"
            )

    def _local(self) -> Communicator:
        if self.local is None:
            raise RuntimeError("pyccl: this communicator has one rank on each node")
        return self.local

    def _net(self) -> tuple[net.Layout, Any]:
        if self.layout is None or self.transport is None:
            raise RuntimeError("pyccl: this communicator has only one node")
        return self.layout, self.transport

    def _stream(self) -> int:
        stream = torch._C._cuda_getCurrentRawStream(self._index)
        self._order.enter(stream)
        return stream

    def _ll(self, work: torch.Tensor, nbytes: int, op: ReduceOp, scale: float) -> None:
        layout, t = self._net()
        itemsize = work.element_size()
        vec = VEC_BYTES // itemsize if nbytes % VEC_BYTES == 0 else 1
        kernel = self._kernel(
            net.ll_kernel,
            self.nodes,
            t.qps_per_peer,
            self.world_size,
            work.dtype,
            vec,
            int(op),
            self._bounded,
        )
        stream = self._stream()
        ptr = work.data_ptr()
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.counter_ptr,
            t.err_ptr,
            t.region.ptr,
            ptr,
            ptr,
            t.me,
            nbytes,
            layout.ll_cap,
            layout.ll_send,
            layout.ll_recv,
            layout.ll_dense,
            scale,
            self._timeout_ns,
            stream,
        )

    def _exchange(
        self, phase: net.Phase, nbytes: int, stream: int, split: int = 0
    ) -> None:
        layout, t = self._net()
        kernel = self._exchange_kernel(phase)
        if phase == net.Phase.REDUCE_SCATTER:
            src, dst = layout.send, layout.rs
        else:
            src, dst = layout.ag_send, layout.ag
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.err_ptr,
            t.me,
            nbytes,
            split,
            layout.span,
            src,
            dst,
            self._timeout_ns,
            stream,
        )

    def _pipelined(
        self, work: torch.Tensor, nbytes: int, op: ReduceOp, scale: float
    ) -> None:
        layout, t = self._net()
        itemsize = work.element_size()
        unit = VEC_BYTES if nbytes % VEC_BYTES == 0 else itemsize
        kernel = self._kernel(
            net.all_reduce_kernel,
            self.nodes,
            t.qps_per_peer,
            self.world_size,
            work.dtype,
            unit // itemsize,
            int(op),
            self._lag,
            self._bounded,
        )
        wlen, split, sub = net.windows(nbytes, self.nodes, t.qps_per_peer, layout.piece)
        stream = self._stream()
        ptr = work.data_ptr()
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.err_ptr,
            t.region.ptr,
            ptr,
            ptr,
            t.me,
            nbytes,
            wlen,
            split,
            sub,
            layout.piece,
            layout.send,
            layout.rs,
            layout.ag_send,
            layout.ag,
            scale,
            self._timeout_ns,
            stream,
        )

    def _check_sizes(self, name: str, big: torch.Tensor, small: torch.Tensor) -> None:
        if big.dtype != small.dtype:
            raise TypeError(f"{name}: the tensors must have the same dtype")
        if big.numel() != self.world_size * small.numel():
            raise ValueError(
                f"{name}: the tensor sizes must have the ratio {self.world_size}, got "
                f"{big.numel()} and {small.numel()} elements"
            )

    def _check(self, name: str, *tensors: torch.Tensor) -> None:
        for t in tensors:
            if t.device != self.device:
                raise ValueError(
                    f"{name}: the tensor is on {t.device}, but the communicator "
                    f"uses {self.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name}: the tensor must be contiguous")


def connect(
    store: dist.Store,
    rank: int,
    world_size: int,
    device: torch.device | int,
    **kwargs: Any,
) -> MultiNodeCommunicator:
    return MultiNodeCommunicator(store, rank, world_size, device, **kwargs)
