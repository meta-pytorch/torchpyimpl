# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import socket
from dataclasses import dataclass
from typing import Any, NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager
    from datetime import timedelta

import torch
import torch.distributed as dist
from cuda.bindings import driver

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl import _ops
from torchpyimpl.distributed.comms.pyccl._communicator import (
    _device_index,
    _Transfer,
    check_own_part,
    check_part_lists,
    Communicator,
    DEFAULT_SCRATCH_BYTES,
    DEFAULT_TIMEOUT,
    overlaps,
    part_bytes,
    Share,
)
from torchpyimpl.distributed.comms.pyccl._family import Family, family_parts, Named
from torchpyimpl.distributed.comms.pyccl._groups import (
    check_color,
    check_shrink_share,
    shrink_tag,
    split_members,
    survivors,
)
from torchpyimpl.distributed.comms.pyccl._one_sided import (
    DEFAULT_RMA_QPS_PER_NIC,
    DEFAULT_SIGNALS,
    MAX_RMA_QPS_PER_NIC,
    OneSided,
    Window,
)
from torchpyimpl.distributed.comms.pyccl._ops import LEVEL_ONE_OPS, ReduceOp
from torchpyimpl.distributed.comms.pyccl._status import PycclError, Status
from torchpyimpl.distributed.comms.pyccl._streams import StreamOrder
from torchpyimpl.distributed.comms.pyccl.algorithms import net, net_p2p, net_pipeline
from torchpyimpl.distributed.comms.pyccl.algorithms._common import copy_unit, VEC_BYTES


DEFAULT_NET_CHUNK_BYTES: int = 4 << 20
DEFAULT_LL_BYTES: int = 256 << 10
DEFAULT_NET_LAG: int = 4
DEFAULT_P2P_CHUNK_BYTES: int = 4 << 20
DEFAULT_P2P_QPS_PER_NIC: int = 8
DEFAULT_LINK_QPS: int = 512
DEFAULT_LINK_BYTES: int = 512 << 20
LINK_CHUNK_UNIT: int = 64 << 10
BLOCK_BYTES: int = 32 << 20
LL_EXCHANGE_BYTES: int = 64 << 10
PART_BYTES: int = 32 << 20
MAX_PARTS: int = 4


class LinkPlan(NamedTuple):
    p2p_qps_per_nic: int
    p2p_chunk_bytes: int
    rma_qps_per_nic: int


def link_plan(
    peers: int,
    nics: int,
    *,
    link_qps: int,
    link_bytes: int,
    p2p_qps_per_nic: int | None = None,
    p2p_chunk_bytes: int | None = None,
    rma_qps_per_nic: int | None = None,
) -> LinkPlan:
    peers = max(1, peers)
    share = link_qps // (peers * max(1, nics))
    demand = 2 * DEFAULT_P2P_QPS_PER_NIC + DEFAULT_RMA_QPS_PER_NIC

    def scaled(default: int) -> int:
        return max(1, min(default, share * default // demand))

    chunk = link_bytes // (peers * 2 * net_p2p.SLOTS)
    chunk = max(LINK_CHUNK_UNIT, chunk // LINK_CHUNK_UNIT * LINK_CHUNK_UNIT)
    return LinkPlan(
        scaled(DEFAULT_P2P_QPS_PER_NIC) if p2p_qps_per_nic is None else p2p_qps_per_nic,
        min(DEFAULT_P2P_CHUNK_BYTES, chunk)
        if p2p_chunk_bytes is None
        else p2p_chunk_bytes,
        scaled(DEFAULT_RMA_QPS_PER_NIC) if rma_qps_per_nic is None else rma_qps_per_nic,
    )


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
    if len({len(g) for g in nodes}) != 1:
        if rank == 0:
            logger.warning(
                "pyccl %s: the nodes have different numbers of ranks %s. Each rank "
                "uses the network for all its transfers",
                prefix,
                [len(g) for g in nodes],
            )
        nodes = tuple((r,) for r in range(world_size))
    return Topology(rank, world_size, nodes)


_ROW_BITS: dict[int, torch.dtype] = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}


def _place_rows(dst: torch.Tensor, index: torch.Tensor, src: torch.Tensor) -> None:
    bits = _ROW_BITS[dst.element_size()]
    dst.view(bits).index_copy_(0, index, src.view(bits))


def _round_up(n: int, unit: int) -> int:
    return (n + unit - 1) // unit * unit


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _aligned(t: torch.Tensor, unit: int, *, copy: bool = True) -> torch.Tensor:
    if t.data_ptr() % unit == 0:
        return t
    staging = torch.empty_like(t)
    if copy:
        staging.copy_(t)
    return staging


logger: logging.Logger = logging.getLogger(__name__)


def _on(side: torch.cuda.Stream | None) -> AbstractContextManager[Any]:
    return contextlib.nullcontext() if side is None else torch.cuda.stream(side)


def _follow(event: Any, first: Any, then: Any) -> None:
    for result in (
        driver.cuEventRecord(event, first),
        driver.cuStreamWaitEvent(then, event, 0),
    ):
        if result[0] != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"pyccl: a stream join failed: {result[0]}")


class _Link(NamedTuple):
    transport: Any
    layout: net_p2p.LinkLayout
    rows: torch.Tensor
    ends: tuple[int, int]


class NetShare(NamedTuple):
    parent: MultiNodeCommunicator
    members: list[int]


class _NetFamily:
    def __init__(self, root: MultiNodeCommunicator, settings: dict[str, Any]) -> None:
        self.name = root.name
        self.store = root._store
        self.rank = root.rank
        self.world_size = root.world_size
        self.status = root._status
        self.peers = root.world_size - root.local_size
        self.settings = settings
        self.plan: LinkPlan | None = None
        self.links: dict[int, _Link] = {}
        self.rma: dict[int, Any] = {}
        self.transports: list[Any] = []
        self.engines: list[OneSided] = []
        self.members = Family()
        self.open = 0


def _share_problem(
    parent: MultiNodeCommunicator, members: list[int], topo: Topology
) -> str:
    if topo.local_size > 1 or len(topo.nodes) == 1:
        if parent.local is None:
            return (
                f"the parent has no NVLink communicator on the node of rank "
                f"{parent.rank}, but the child needs one"
            )
    if len(topo.nodes) > 1:
        rail = tuple(members[r] for r in topo.rail)
        if parent.transport is None or rail != parent.topology.rail:
            return (
                f"its rail in the child is {rail} (ranks of the parent), and its "
                f"rail in the parent is {parent.topology.rail}. A child can use "
                f"the network transport of the parent only with the same rail in "
                f"the same node order"
            )
    return ""


def _agree(store: dist.Store, prefix: str, rank: int, size: int, problem: str) -> None:
    store.set(f"{prefix}/{rank}", problem or "-")
    values = store.multi_get([f"{prefix}/{r}" for r in range(size)])
    for r, value in enumerate(values):
        text = value.decode()
        if text != "-":
            raise ValueError(
                f"pyccl: share=True cannot share the resources of the parent. "
                f"Rank {r} of the child found that {text}"
            )


def net_rounds(
    rank: int,
    world_size: int,
    sends: Sequence[tuple[torch.Tensor, int]],
    recvs: Sequence[tuple[torch.Tensor, int]],
    distance: Callable[[int, int], int],
    width: int,
) -> list[tuple[list[_Transfer], list[_Transfer]]]:
    rounds: dict[tuple[int, int], tuple[list[_Transfer], list[_Transfer]]] = {}
    for transfers, side in ((sends, 0), (recvs, 1)):
        count = [0] * world_size
        for tensor, peer in transfers:
            d = distance(rank, peer) if side == 0 else distance(peer, rank)
            rounds.setdefault((count[peer], d // width), ([], []))[side].append(
                _Transfer(tensor, peer)
            )
            count[peer] += 1
    return [rounds[key] for key in sorted(rounds)]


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
        p2p_chunk_bytes: int | None = None,
        p2p_qps_per_nic: int | None = None,
        part_bytes: int = PART_BYTES,
        timeout: timedelta = DEFAULT_TIMEOUT,
        signals: int = DEFAULT_SIGNALS,
        rma_qps_per_nic: int | None = None,
        link_qps: int = DEFAULT_LINK_QPS,
        link_bytes: int = DEFAULT_LINK_BYTES,
        share: NetShare | None = None,
    ) -> None:
        if part_bytes <= 0:
            raise ValueError(f"part_bytes must be positive, got {part_bytes}")
        if rma_qps_per_nic is not None and not (
            1 <= rma_qps_per_nic <= MAX_RMA_QPS_PER_NIC
        ):
            raise ValueError(
                f"rma_qps_per_nic must be in the range [1, {MAX_RMA_QPS_PER_NIC}], "
                f"got {rma_qps_per_nic}"
            )
        for setting, value in (
            ("p2p_qps_per_nic", p2p_qps_per_nic),
            ("p2p_chunk_bytes", p2p_chunk_bytes),
            ("link_qps", link_qps),
            ("link_bytes", link_bytes),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{setting} must be positive, got {value}")
        index = _device_index(device)
        node = node or os.environ.get("PYCCL_NODE") or socket.gethostname()
        self.name = name
        self._store = store
        self._settings: dict[str, Any] = {
            "node": node,
            "scratch_bytes": scratch_bytes,
            "net_chunk_bytes": net_chunk_bytes,
            "ll_bytes": ll_bytes,
            "net_lag": net_lag,
            "p2p_chunk_bytes": p2p_chunk_bytes,
            "p2p_qps_per_nic": p2p_qps_per_nic,
            "part_bytes": part_bytes,
            "timeout": timeout,
            "signals": signals,
            "rma_qps_per_nic": rma_qps_per_nic,
            "link_qps": link_qps,
            "link_bytes": link_bytes,
        }
        self.splits = 0
        self.shrinks = 0
        self._part_bytes = part_bytes
        self._signal_count = signals
        self._one_sided: OneSided | None = None
        self._closed = False
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", index)
        self._index = index
        self.topology = discover(store, f"{name}/topology", rank, world_size, node)
        topo = self.topology
        self.nodes = len(topo.nodes)
        self.local_size = topo.local_size
        self._timeout_ns = int(timeout.total_seconds() * 1e9)
        parent = None if share is None else share.parent
        if share is not None and parent is not None:
            _agree(
                store,
                f"{name}/share",
                rank,
                world_size,
                _share_problem(parent, share.members, topo),
            )
        self._shared = parent is not None
        self._status = Status(self.device) if parent is None else parent._status
        self._order = StreamOrder(index) if parent is None else parent._order
        self._roots = (
            list(range(world_size))
            if share is None or parent is None
            else [parent._roots[m] for m in share.members]
        )
        self._lag = net_lag
        self._bounded = self._timeout_ns > 0
        self._net_stream = torch.cuda.Stream(device=self.device)
        self._joins = (torch.cuda.Event(), torch.cuda.Event())
        for event in self._joins:
            event.record(torch.cuda.current_stream(self.device))
        self._fork, self._join = (driver.CUevent(e.cuda_event) for e in self._joins)
        self._side = driver.CUstream(self._net_stream.cuda_stream)
        self._loaded: dict[tuple[Any, ...], Callable[..., None]] = {}
        self.local: Communicator | None = None
        if self.local_size > 1 or self.nodes == 1:
            local_share = None
            if share is not None and parent is not None:
                mine = parent.topology.nodes[parent.topology.node]
                local_share = Share(
                    parent._local(),
                    [mine.index(share.members[r]) for r in topo.nodes[topo.node]],
                )
            self.local = Communicator(
                dist.PrefixStore(f"{name}/local{topo.node}", store),
                topo.local_rank,
                self.local_size,
                index,
                name=f"{name}.local{topo.node}",
                scratch_bytes=scratch_bytes,
                timeout=timeout,
                status=self._status,
                rank_names=topo.nodes[topo.node],
                share=local_share,
            )
            self.local.error_parts = self._error_parts
        self.transport: Any = None
        self.layout: net.Layout | None = None
        if self.nodes > 1 and parent is not None:
            self.layout = parent.layout
            self.transport = parent.transport
            self._region = self.transport.region.tensor
        elif self.nodes > 1:
            from torchpyimpl.distributed.comms.pyccl.net._transport import Transport

            self.layout = net.layout(self.nodes, net_chunk_bytes, ll_bytes, net_lag)
            self.transport = Transport(
                store,
                f"{name}/net/rail{topo.local_rank}",
                topo.node,
                self.nodes,
                index,
                self.layout.nbytes,
                status=self._status,
            )
            self.transport.peer_names = [
                topo.nodes[m][topo.local_rank] for m in range(self.nodes)
            ]
            self._region = self.transport.region.tensor
        if parent is None:
            self._family = _NetFamily(self, self._settings)
            if self.transport is not None:
                self._family.transports.append(self.transport)
        else:
            self._family = parent._family
        self._family.members.add(self)
        self._family.open += 1
        self._contiguous = all(
            ranks == tuple(range(m * self.local_size, (m + 1) * self.local_size))
            for m, ranks in enumerate(topo.nodes)
        )
        self._place = {
            r: (m, ranks.index(r)) for m, ranks in enumerate(topo.nodes) for r in ranks
        }
        order = [
            topo.nodes[m][l] for l in range(self.local_size) for m in range(self.nodes)
        ]
        self._order_index = torch.tensor(order, dtype=torch.int64, device=self.device)
        self._rail_position = torch.tensor(
            [order.index(r) for r in range(world_size)],
            dtype=torch.int64,
            device=self.device,
        )

    def __repr__(self) -> str:
        return (
            f"MultiNodeCommunicator(name={self.name!r}, rank={self.rank}, "
            f"world_size={self.world_size}, nodes={self.nodes}, "
            f"local_size={self.local_size}, device={self.device})"
        )

    def split(
        self, color: int | None, key: int = 0, *, share: bool = False
    ) -> MultiNodeCommunicator | None:
        if share and self.local is not None:
            self.local._check_share("split")
        child = self.splits
        self.splits += 1
        prefix = f"{self.name}/split{child}"
        negative = color is not None and color < 0
        members = split_members(
            self._store,
            prefix,
            self.rank,
            self.world_size,
            None if negative else color,
            key,
            share=share,
        )
        if share:
            self._share_mode()
        check_color(color)
        if color is None:
            return None
        return MultiNodeCommunicator(
            dist.PrefixStore(f"{prefix}/{color}", self._store),
            members.index(self.rank),
            len(members),
            self._index,
            name=f"{self.name}.split{child}.{color}",
            **self._settings,
            share=NetShare(self, members) if share else None,
        )

    def shrink(
        self, exclude: Sequence[int], *, abort: bool = False, share: bool = False
    ) -> MultiNodeCommunicator:
        ranks = survivors(self.world_size, self.rank, exclude)
        if share:
            check_shrink_share(abort, self._shared)
        if abort:
            self.abort()
        child = f"shrink{self.shrinks}.{shrink_tag(ranks)}"
        self.shrinks += 1
        comm = MultiNodeCommunicator(
            dist.PrefixStore(f"{self.name}/{child}", self._store),
            ranks.index(self.rank),
            len(ranks),
            self._index,
            name=f"{self.name}.{child}",
            **self._settings,
            share=NetShare(self, ranks) if share else None,
        )
        if abort:
            self.close()
        return comm

    def _share_mode(self) -> None:
        if self.local is not None:
            self.local._share_mode()
        self._shared = True

    def abort(self) -> None:
        self._status.abort()
        family = self._family
        try:
            family.store.set(f"{family.name}/closed/{family.rank}", "1")
        except Exception:
            logger.warning(
                "pyccl %s: rank %d could not tell the peers about the abort",
                self.name,
                self.rank,
                exc_info=True,
            )

    def error(self) -> PycclError | None:
        if not self._status.stopped:
            return None
        return self._status.error(
            self.name, self.rank, self._timeout_ns / 1e9, self._error_parts()
        )

    def _error_parts(self) -> list[Any]:
        family = self._family
        net: list[Any] = [link.transport for link in list(family.links.values())]
        net += [*family.rma.values(), *family.transports]
        if self._roots != list(range(self.world_size)):
            net = [Named(part, family.name) for part in net]
        return family_parts(self, [*self.own_parts(), *net], family.members.members())

    def own_parts(self) -> list[Any]:
        parts: list[Any] = []
        if self._one_sided is not None:
            parts.append(self._one_sided)
        if self.local is not None:
            parts.append(self.local)
        return parts

    def check(self) -> None:
        error = self.error()
        if error is not None:
            raise error

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        family = self._family
        if self._one_sided is not None:
            self._one_sided.shut()
        family.open -= 1
        if family.open == 0:
            self._close_family()

    def _close_family(self) -> None:
        family = self._family
        transports = [link.transport for link in family.links.values()]
        transports += family.transports
        rma = list(family.rma.values())
        if (transports or rma) and not self._status.stopped:
            flush = self._kernel(net.flush_kernel, self._bounded)
            with torch.cuda.device(self._index):
                stream = torch.cuda.current_stream().cuda_stream
                for t in [*transports, *rma]:
                    flush(
                        t.table_ptr,
                        t.state_ptr,
                        t.status_ptr,
                        t.rows,
                        self._timeout_ns,
                        stream,
                    )
                torch.cuda.synchronize()
        family.store.set(f"{family.name}/closed/{family.rank}", "1")
        if not self._status.stopped:
            family.store.wait(
                [f"{family.name}/closed/{r}" for r in range(family.world_size)]
            )
        torch.cuda.synchronize(self._index)
        for t in transports:
            t.close()
        for engine in family.engines:
            engine.close()
        for t in rma:
            t.close()
        family.links, family.rma, family.transports, family.engines = {}, {}, [], []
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
        _ops.check_output("reduce_scatter", input.dtype, output.dtype)
        self._check_sizes("reduce_scatter", input, output, same_dtype=False)
        _ops.check("reduce_scatter", op, input.dtype, factor)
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
        if self.rank == root:
            if output is None:
                raise ValueError("gather: the root needs an output tensor")
            self._check("gather", output, input)
            self._check_sizes("gather", output, input)
        else:
            self._check("gather", input)
            output = None
        if input.numel():
            with torch.cuda.device(self._index):
                self._lean_gather(output, input.view(-1), root)

    def scatter(
        self, output: torch.Tensor, input: torch.Tensor | None, root: int
    ) -> None:
        if self.nodes == 1:
            self._local().scatter(output, input, root)
            return
        self._check_root("scatter", root)
        if self.rank == root:
            if input is None:
                raise ValueError("scatter: the root needs an input tensor")
            self._check("scatter", output, input)
            self._check_sizes("scatter", input, output)
        else:
            self._check("scatter", output)
            input = None
        if output.numel():
            with torch.cuda.device(self._index):
                self._lean_scatter(output.view(-1), input, root)

    def all_to_all(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if self.nodes == 1:
            self._local().all_to_all(output, input)
            return
        self._check("all_to_all", output, input)
        if output.dtype != input.dtype or output.numel() != input.numel():
            raise ValueError(
                "all_to_all: the tensors must have the same dtype and size"
            )
        if input.numel() % self.world_size:
            raise ValueError(
                f"all_to_all: the number of elements ({input.numel()}) must be "
                f"a multiple of the world size ({self.world_size})"
            )
        ins = input.view(-1).chunk(self.world_size)
        outs = output.view(-1).chunk(self.world_size)
        peers = [p for p in range(self.world_size) if p != self.rank]
        self._p2p(
            [(ins[p], p) for p in peers],
            [(outs[p], p) for p in peers],
            lambda: outs[self.rank].copy_(ins[self.rank]),
            checked=True,
        )

    def all_to_allv(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_splits: Sequence[int],
        input_splits: Sequence[int],
    ) -> None:
        if self.nodes == 1:
            self._local().all_to_allv(output, input, output_splits, input_splits)
            return
        self._check("all_to_allv", output, input)
        if output.dtype != input.dtype:
            raise TypeError("all_to_allv: the tensors must have the same dtype")
        w, rank = self.world_size, self.rank
        part_bytes("all_to_allv", "output", output, output_splits, w)
        part_bytes("all_to_allv", "input", input, input_splits, w)
        check_own_part("all_to_allv", rank, input_splits[rank], output_splits[rank])
        if overlaps([output], [input]):
            raise ValueError("all_to_allv: the output must not overlap the input")
        outs = list(output.view(-1).split(list(output_splits)))
        ins = list(input.view(-1).split(list(input_splits)))
        self._all_to_allv(outs, ins)

    def all_to_allv_list(
        self, outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
    ) -> None:
        if self.nodes == 1:
            self._local().all_to_allv_list(outputs, inputs)
            return
        check_part_lists("all_to_allv_list", outputs, inputs, self.world_size)
        self._check("all_to_allv_list", *outputs, *inputs)
        rank = self.rank
        check_own_part(
            "all_to_allv_list", rank, inputs[rank].numel(), outputs[rank].numel()
        )
        if overlaps(outputs, inputs):
            raise ValueError(
                "all_to_allv_list: the outputs must not overlap the inputs"
            )
        self._all_to_allv([t.view(-1) for t in outputs], [t.view(-1) for t in inputs])

    def _all_to_allv(self, outs: list[torch.Tensor], ins: list[torch.Tensor]) -> None:
        rank = self.rank
        mine = self.topology.nodes[self.topology.node]

        def on_node() -> None:
            if self.local is not None:
                self.local.all_to_allv_list(
                    [outs[r] for r in mine], [ins[r] for r in mine]
                )
            elif outs[rank].numel():
                outs[rank].copy_(ins[rank])

        others = [p for p in range(self.world_size) if p not in mine]
        sends = [(ins[p], p) for p in others if ins[p].numel()]
        recvs = [(outs[p], p) for p in others if outs[p].numel()]
        with torch.cuda.device(self._index):
            if sends or recvs:
                self._remote_p2p(([], []), (sends, recvs), on_node)
            else:
                on_node()

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([(tensor, peer)], [])

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([], [(tensor, peer)])

    def recv_any(self, tensor: torch.Tensor) -> int:
        if self.nodes > 1:
            raise NotImplementedError(
                f"pyccl {self.name}: a receive from any source needs all ranks on "
                f"one node. This communicator has {self.nodes} nodes"
            )
        return self._local().recv_any(tensor)

    def batch_p2p(
        self,
        sends: Sequence[tuple[torch.Tensor, int]],
        recvs: Sequence[tuple[torch.Tensor, int]],
    ) -> None:
        if not sends and not recvs:
            return
        if self.nodes == 1:
            self._local().batch_p2p(sends, recvs)
            return
        self._p2p(sends, recvs, None)

    def _p2p(
        self,
        sends: Sequence[tuple[torch.Tensor, int]],
        recvs: Sequence[tuple[torch.Tensor, int]],
        own: Callable[[], Any] | None,
        *,
        checked: bool = False,
    ) -> None:
        self.check()
        for tensor, peer in () if checked else (*sends, *recvs):
            self._check("batch_p2p", tensor)
            if not 0 <= peer < self.world_size or peer == self.rank:
                raise ValueError(
                    f"batch_p2p: rank {peer} is not a valid peer of rank "
                    f"{self.rank} in a world of {self.world_size}"
                )
        mine = self.topology.nodes[self.topology.node]
        local = (
            [(t, mine.index(p)) for t, p in sends if p in mine],
            [(t, mine.index(p)) for t, p in recvs if p in mine],
        )
        remote = (
            [(t, p) for t, p in sends if p not in mine],
            [(t, p) for t, p in recvs if p not in mine],
        )
        with torch.cuda.device(self._index):
            if remote[0] or remote[1]:
                self._remote_p2p(local, remote, own)
                return
            if local[0] or local[1]:
                self._local().batch_p2p(*local)
            if own is not None:
                own()

    def _remote_p2p(
        self,
        local: tuple[list[tuple[torch.Tensor, int]], list[tuple[torch.Tensor, int]]],
        remote: tuple[list[tuple[torch.Tensor, int]], list[tuple[torch.Tensor, int]]],
        own: Callable[[], Any] | None,
    ) -> None:
        on_node = bool(local[0] or local[1])
        if not on_node and own is None:
            self._net_p2p(*remote)
            return
        main = driver.CUstream(torch._C._cuda_getCurrentRawStream(self._index))
        _follow(self._fork, main, self._side)
        try:
            self._net_p2p(*remote, side=self._net_stream)
            if on_node:
                self._local().batch_p2p(*local)
            if own is not None:
                own()
        finally:
            _follow(self._join, self._side, main)

    def barrier(self) -> None:
        self.check()
        if self.nodes == 1:
            self._local().barrier()
            return
        if self.local is not None:
            self.local.barrier()
        _, t = self._net()
        kernel = self._kernel(net.barrier_kernel, self._bounded)
        with torch.cuda.device(self._index):
            kernel(
                t.table_ptr,
                t.state_ptr,
                t.status_ptr,
                t.rows,
                self._timeout_ns,
                self._stream(),
            )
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
        flat = work.view(-1)
        level_one = LEVEL_ONE_OPS.get(op, op)
        parts = max(1, min(MAX_PARTS, _nbytes(flat) // self._part_bytes))
        per = -(-padded // parts // align) * align
        bounds = [(s, min(per, padded - s)) for s in range(0, padded, per)]
        if len(bounds) == 1:
            shard = torch.empty(
                padded // local_size, dtype=tensor.dtype, device=self.device
            )
            self.local.reduce_scatter(shard, flat, level_one)
            self._net_all_reduce(shard, op, scale)
            self.local.all_gather(flat, shard)
        else:
            self._overlapped_all_reduce(flat, bounds, op, scale, level_one)
        if work is not tensor:
            tensor.view(-1).copy_(work[: tensor.numel()])

    def _overlapped_all_reduce(
        self,
        flat: torch.Tensor,
        bounds: list[tuple[int, int]],
        op: ReduceOp,
        scale: float,
        level_one: ReduceOp,
    ) -> None:
        local = self._local()
        main = torch.cuda.current_stream(self._index)
        side = self._net_stream
        shards = [
            torch.empty(n // self.local_size, dtype=flat.dtype, device=self.device)
            for _, n in bounds
        ]
        reduced: list[torch.cuda.Event] = []

        def start(c: int) -> None:
            s, n = bounds[c]
            local.reduce_scatter(shards[c], flat[s : s + n], level_one)
            ready = torch.cuda.Event()
            ready.record(main)
            side.wait_event(ready)
            with torch.cuda.stream(side):
                self._net_all_reduce(shards[c], op, scale)
            done = torch.cuda.Event()
            done.record(side)
            reduced.append(done)

        try:
            start(0)
            for c, (s, n) in enumerate(bounds):
                if c + 1 < len(bounds):
                    start(c + 1)
                main.wait_event(reduced[c])
                local.all_gather(flat[s : s + n], shards[c])
        finally:
            main.wait_stream(side)

    def _parts(self, n: int, itemsize: int) -> list[tuple[int, int]]:
        parts = max(
            1, min(MAX_PARTS, self.world_size * n * itemsize // self._part_bytes)
        )
        align = max(1, VEC_BYTES // itemsize)
        per = -(-n // parts // align) * align
        return [(s, min(per, n - s)) for s in range(0, n, per)]

    def _overlap(
        self,
        count: int,
        main_step: Callable[[int], None],
        side_step: Callable[[int], None],
        *,
        side_first: bool,
    ) -> None:
        main = torch.cuda.current_stream(self._index)
        side = self._net_stream
        try:
            if side_first:
                side.wait_stream(main)
                done = []
                with torch.cuda.stream(side):
                    for c in range(count):
                        side_step(c)
                        event = torch.cuda.Event()
                        event.record(side)
                        done.append(event)
                for c in range(count):
                    main.wait_event(done[c])
                    main_step(c)
            else:
                for c in range(count):
                    main_step(c)
                    ready = torch.cuda.Event()
                    ready.record(main)
                    side.wait_event(ready)
                    with torch.cuda.stream(side):
                        side_step(c)
        finally:
            main.wait_stream(side)

    def _all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if self.local is None:
            self._net_all_gather(output.view(torch.uint8), input.view(torch.uint8))
            return
        n = input.numel()
        rail = torch.empty(self.nodes * n, dtype=input.dtype, device=self.device)
        self._net_all_gather(rail.view(torch.uint8), input.view(torch.uint8))
        if self._contiguous and _nbytes(output) >= BLOCK_BYTES:
            blocks = output.view(self.nodes, self.local_size * n)
            for m in range(self.nodes):
                self.local.all_gather(blocks[m], rail[m * n : (m + 1) * n])
            return
        gathered = torch.empty(
            self.local_size * self.nodes * n, dtype=input.dtype, device=self.device
        )
        self.local.all_gather(gathered, rail)
        _place_rows(
            output.view(self.world_size, n), self._order_index, gathered.view(-1, n)
        )

    def _lean_gather(
        self, output: torch.Tensor | None, input: torch.Tensor, root: int
    ) -> None:
        topo = self.topology
        root_node, root_local = self._place[root]
        n = input.numel()
        bounds = self._parts(n, input.element_size())
        if topo.node != root_node:
            peer = topo.nodes[root_node][topo.local_rank]
            for s, k in bounds:
                self.batch_p2p([(input[s : s + k], peer)], [])
            return
        peers = [(m, topo.nodes[m][topo.local_rank]) for m in range(self.nodes)]
        if self.local is None:
            if output is not None:
                rows = output.view(self.world_size, n)
                for s, k in bounds:
                    self.batch_p2p(
                        [],
                        [(rows[m, s : s + k], p) for m, p in peers if m != root_node],
                    )
                rows[root_node].copy_(input)
            return
        local = self.local
        parts = [
            torch.empty(self.nodes * k, dtype=input.dtype, device=self.device)
            for _, k in bounds
        ]

        def receive(c: int) -> None:
            k = bounds[c][1]
            self.batch_p2p(
                [],
                [
                    (parts[c][m * k : (m + 1) * k], p)
                    for m, p in peers
                    if m != root_node
                ],
            )

        def gather(c: int) -> None:
            s, k = bounds[c]
            parts[c][root_node * k : (root_node + 1) * k].copy_(input[s : s + k])
            gathered = None
            if output is not None:
                gathered = torch.empty(
                    self.world_size * k, dtype=input.dtype, device=self.device
                )
            local.gather(gathered, parts[c], root_local)
            if output is not None and gathered is not None:
                _place_rows(
                    output.view(self.world_size, n)[:, s : s + k],
                    self._order_index,
                    gathered.view(-1, k),
                )

        if len(bounds) == 1:
            receive(0)
            gather(0)
            return
        self._overlap(len(bounds), gather, receive, side_first=True)

    def _lean_scatter(
        self, output: torch.Tensor, input: torch.Tensor | None, root: int
    ) -> None:
        topo = self.topology
        root_node, root_local = self._place[root]
        n = output.numel()
        bounds = self._parts(n, output.element_size())
        if topo.node != root_node:
            peer = topo.nodes[root_node][topo.local_rank]
            for s, k in bounds:
                self.batch_p2p([], [(output[s : s + k], peer)])
            return
        peers = [(m, topo.nodes[m][topo.local_rank]) for m in range(self.nodes)]
        if self.local is None:
            if input is not None:
                rows = input.view(self.world_size, n)
                for s, k in bounds:
                    self.batch_p2p(
                        [(rows[m, s : s + k], p) for m, p in peers if m != root_node],
                        [],
                    )
                output.copy_(rows[root_node])
            return
        local = self.local
        parts = [
            torch.empty(self.nodes * k, dtype=output.dtype, device=self.device)
            for _, k in bounds
        ]

        def scatter(c: int) -> None:
            s, k = bounds[c]
            ordered = None
            if input is not None:
                ordered = torch.empty(
                    self.world_size * k, dtype=output.dtype, device=self.device
                )
                _place_rows(
                    ordered.view(self.world_size, k),
                    self._rail_position,
                    input.view(self.world_size, n)[:, s : s + k],
                )
            local.scatter(parts[c], ordered, root_local)
            output[s : s + k].copy_(parts[c][root_node * k : (root_node + 1) * k])

        def send(c: int) -> None:
            k = bounds[c][1]
            self.batch_p2p(
                [
                    (parts[c][m * k : (m + 1) * k], p)
                    for m, p in peers
                    if m != root_node
                ],
                [],
            )

        if len(bounds) == 1:
            scatter(0)
            send(0)
            return
        self._overlap(len(bounds), scatter, send, side_first=False)

    def _reduce_scatter(
        self, output: torch.Tensor, input: torch.Tensor, op: ReduceOp, scale: float
    ) -> None:
        if self.local is None:
            self._net_reduce_scatter(output, input, op, scale)
            return
        n = output.numel()
        level_one = LEVEL_ONE_OPS.get(op, op)
        rail = torch.empty(self.nodes * n, dtype=output.dtype, device=self.device)
        if self._contiguous and _nbytes(input) >= BLOCK_BYTES:
            blocks = input.view(self.nodes, self.local_size * n)
            for m in range(self.nodes):
                self.local.reduce_scatter(
                    rail[m * n : (m + 1) * n], blocks[m], level_one
                )
        else:
            ordered = self._rail_order(input, n)
            self.local.reduce_scatter(rail, ordered.view(-1), level_one)
        self._net_reduce_scatter(output, rail, op, scale)

    def _rail_order(self, flat: torch.Tensor, n: int) -> torch.Tensor:
        ordered = torch.empty_like(flat)
        _place_rows(
            ordered.view(self.world_size, n),
            self._rail_position,
            flat.view(self.world_size, n),
        )
        return ordered

    def _net_all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        shard = input.numel()
        if self._fits_ll(self.nodes * shard):
            me = self._net()[1].me
            src = torch.zeros(self.nodes * shard, dtype=torch.uint8, device=self.device)
            src[me * shard : (me + 1) * shard].copy_(input)
            out = _aligned(output, VEC_BYTES, copy=False)
            self._ll(src.view(torch.int32), src.numel(), ReduceOp.SUM, 1.0, out)
            if out is not output:
                output.copy_(out)
            return
        unit = copy_unit(shard)
        src = _aligned(input, unit)
        out = _aligned(output, unit, copy=False)
        self._gather(src, out, shard, shard, -1, unit)
        if out is not output:
            output.copy_(out)

    def _net_broadcast(self, tensor: torch.Tensor, root_node: int) -> None:
        raw = tensor.view(torch.uint8)
        nbytes = raw.numel()
        if self._fits_ll(nbytes):
            root = self._net()[1].me == root_node
            work = _aligned(raw, VEC_BYTES, copy=root)
            src = work if root else torch.zeros_like(work)
            self._ll(src.view(torch.int32), nbytes, ReduceOp.SUM, 1.0, work)
            if work is not raw:
                raw.copy_(work)
            return
        unit = copy_unit(nbytes)
        work = _aligned(raw, unit)
        self._gather(work, work, nbytes, 0, root_node, unit)
        if work is not raw:
            raw.copy_(work)

    def _gather(
        self,
        src: torch.Tensor,
        out: torch.Tensor,
        shard: int,
        out_stride: int,
        root: int,
        unit: int,
    ) -> None:
        layout, t = self._net()
        kernel = self._kernel(
            net_pipeline.all_gather_kernel,
            self.nodes,
            t.qps_per_peer,
            unit,
            self._lag,
            self._bounded,
        )
        _, split, sub = self._windows(shard)
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.status_ptr,
            t.region.ptr,
            src.data_ptr(),
            out.data_ptr(),
            t.me,
            root,
            shard,
            out_stride,
            split,
            sub,
            layout.piece,
            layout.send,
            layout.rs,
            self._timeout_ns,
            self._stream(),
        )

    def _net_reduce_scatter(
        self, output: torch.Tensor, input: torch.Tensor, op: ReduceOp, scale: float
    ) -> None:
        layout, t = self._net()
        itemsize = input.element_size()
        widen = output.element_size() // itemsize
        shard = output.numel() * itemsize
        if widen == 1 and self._fits_ll(self.nodes * shard):
            src = _aligned(input, VEC_BYTES)
            work = torch.empty_like(src)
            self._ll(src.view(-1), self.nodes * shard, op, scale, work)
            output.view(-1).copy_(work.view(self.nodes, -1)[t.me])
            return
        unit = VEC_BYTES if shard % VEC_BYTES == 0 else itemsize
        src = _aligned(input, unit)
        out = _aligned(output, unit * widen, copy=False)
        kernel = self._kernel(
            net_pipeline.reduce_scatter_kernel,
            self.nodes,
            t.qps_per_peer,
            self.world_size,
            input.dtype,
            unit // itemsize,
            int(op),
            output.dtype,
            self._lag,
            self._bounded,
        )
        _, split, sub = self._windows(shard)
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.status_ptr,
            t.region.ptr,
            src.data_ptr(),
            out.data_ptr(),
            t.me,
            shard,
            split,
            sub,
            layout.piece,
            layout.send,
            layout.rs,
            scale,
            self._timeout_ns,
            self._stream(),
        )
        if out is not output:
            output.copy_(out)

    def _fits_ll(self, nbytes: int) -> bool:
        layout, _ = self._net()
        return nbytes <= min(layout.ll_cap, LL_EXCHANGE_BYTES) and nbytes % 4 == 0

    def _windows(self, shard: int) -> tuple[int, int, int]:
        layout, t = self._net()
        return net.windows(self.nodes * shard, self.nodes, t.qps_per_peer, layout.piece)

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

    def _net_p2p(
        self,
        sends: list[tuple[torch.Tensor, int]],
        recvs: list[tuple[torch.Tensor, int]],
        side: torch.cuda.Stream | None = None,
    ) -> None:
        links = {
            peer: self._link(peer)
            for peer in sorted({p for _, p in sends} | {p for _, p in recvs})
        }
        layout = next(iter(links.values())).layout
        staging: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
        rounds = [
            (
                self._sides(round_sends, links, staging, side, receive=False),
                self._sides(round_recvs, links, staging, side, receive=True),
                round_sends,
                round_recvs,
            )
            for round_sends, round_recvs in net_rounds(
                self.rank,
                self.world_size,
                sends,
                recvs,
                self._distance,
                net_p2p.SIDES,
            )
        ]
        kernel = self._kernel(
            net_p2p.kernel, net_p2p.SLOTS, net_p2p.SIDES, self._bounded
        )
        stream = self._stream(side)
        for send_sides, recv_sides, round_sends, round_recvs in rounds:
            kernel(
                self._status.ptr,
                send_sides,
                recv_sides,
                len(round_sends),
                len(round_recvs),
                layout.lanes * (bool(round_sends) + bool(round_recvs)),
                layout.lanes,
                layout.lane_bytes,
                self._timeout_ns,
                stream,
            )
        for work, staged, receive in staging:
            if receive:
                with _on(side):
                    work.copy_(staged)

    def _sides(
        self,
        transfers: list[_Transfer],
        links: dict[int, _Link],
        staging: list[tuple[torch.Tensor, torch.Tensor, bool]],
        side: torch.cuda.Stream | None,
        *,
        receive: bool,
    ) -> tuple[tuple[int, int, int, int, int], ...]:
        sides = []
        for transfer in transfers:
            link = links[transfer.peer]
            work = transfer.tensor.view(-1)
            nbytes = _nbytes(work)
            unit = copy_unit(nbytes)
            staged = work
            if work.data_ptr() % unit:
                with _on(side):
                    staged = _aligned(work, unit, copy=not receive)
                staging.append((work, staged, receive))
            wlen, _ = link.layout.windows(nbytes)
            end = link.ends[int(receive)]
            sides.append((end, staged.data_ptr(), nbytes, wlen, unit))
        pad = [net_p2p.NO_SIDE] * (net_p2p.SIDES - len(sides))
        return (*sides, *pad)

    def _distance(self, src: int, dst: int) -> int:
        (a, i), (b, j) = self._place[src], self._place[dst]
        return (b - a) % self.nodes * self.local_size + (j - i) % self.local_size

    def _link(self, peer: int) -> _Link:
        family = self._family
        link = family.links.get(self._roots[peer])
        if link is not None:
            return link
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"pyccl: the first transfer between rank {self.rank} and rank {peer} "
                f"is in a CUDA graph capture. Do one transfer between these ranks "
                f"before the capture"
            )
        from torchpyimpl.distributed.comms.pyccl.net._nic import load_config
        from torchpyimpl.distributed.comms.pyccl.net._transport import Transport

        plan = self.link_plan()
        low, high = sorted((self._roots[self.rank], self._roots[peer]))
        side = int(self._roots[self.rank] == high)
        transport = Transport(
            family.store,
            f"{family.name}/p2p/{low}-{high}",
            side,
            2,
            self._index,
            net_p2p.region_bytes(plan.p2p_chunk_bytes),
            config=dataclasses.replace(
                load_config(), qps_per_nic=2 * plan.p2p_qps_per_nic
            ),
            status=self._status,
        )
        transport.peer_names = [low, high]
        lanes = transport.qps_per_peer // 2
        t = transport
        rows = torch.tensor(
            [
                [t.table_ptr, t.state_ptr, t.region.ptr, side * lanes],
                [t.table_ptr, t.state_ptr, t.region.ptr, (1 - side) * lanes],
            ],
            dtype=torch.int64,
            device=self.device,
        )
        torch.cuda.synchronize(self._index)
        base = rows.data_ptr()
        link = _Link(
            transport,
            net_p2p.link_layout(plan.p2p_chunk_bytes, lanes),
            rows,
            (base, base + 8 * net_p2p.LINK_WORDS),
        )
        family.links[self._roots[peer]] = link
        return link

    def link_plan(self) -> LinkPlan:
        family = self._family
        if family.plan is None:
            from torchpyimpl.distributed.comms.pyccl.net._nic import (
                list_nics,
                load_config,
                select_nics,
            )
            from torchpyimpl.distributed.comms.pyccl.net._transport import _ibverbs

            nics = select_nics(list_nics(_ibverbs()), self._index, load_config())
            s = family.settings
            family.plan = link_plan(
                family.peers,
                len(nics),
                link_qps=s["link_qps"],
                link_bytes=s["link_bytes"],
                p2p_qps_per_nic=s["p2p_qps_per_nic"],
                p2p_chunk_bytes=s["p2p_chunk_bytes"],
                rma_qps_per_nic=s["rma_qps_per_nic"],
            )
        return family.plan

    def register_window(self, tensor: torch.Tensor) -> Window:
        self.check()
        with torch.cuda.device(self._index):
            return self._engine().register(tensor)

    def window_empty(self, numel: int, dtype: torch.dtype = torch.float32) -> Window:
        with torch.cuda.device(self._index):
            tensor = symm_mem.empty(numel, dtype=dtype, device=self.device)
            tensor.zero_()
        return self.register_window(tensor)

    def deregister_window(self, window: Window) -> None:
        self._call(self._engine().deregister, window)

    def put_signal(
        self,
        src: torch.Tensor,
        peer: int,
        window: Window,
        offset: int = 0,
        signal: int = 0,
    ) -> None:
        self._call(self._engine().put_signal, src, peer, window, offset, signal)

    def signal(self, peer: int, signal: int = 0) -> None:
        self._call(self._engine().signal, peer, signal)

    def wait_signal(self, waits: Sequence[tuple[int, int, int]]) -> None:
        self._call(self._engine().wait_signal, list(waits))

    def _call(self, fn: Callable[..., None], *args: Any) -> None:
        self.check()
        with torch.cuda.device(self._index):
            fn(*args)

    def _engine(self) -> OneSided:
        if self._one_sided is None:
            topo = self.topology
            self._one_sided = OneSided(
                name=self.name,
                rank=self.rank,
                world_size=self.world_size,
                device=self._index,
                status=self._status,
                timeout_ns=self._timeout_ns,
                signals=self._signal_count,
                store=self._store,
                local_ranks=topo.nodes[topo.node],
                group=None if self.local is None else self.local._group,
                stream=self._stream,
                make_link=self._rma_link,
            )
            self._family.engines.append(self._one_sided)
        return self._one_sided

    def _rma_link(self, peer: int) -> Any:
        from torchpyimpl.distributed.comms.pyccl.net._memory import PAGE
        from torchpyimpl.distributed.comms.pyccl.net._nic import load_config
        from torchpyimpl.distributed.comms.pyccl.net._transport import Transport

        family = self._family
        root = self._roots[peer]
        transport = family.rma.get(root)
        if transport is not None:
            return transport
        low, high = sorted((self._roots[self.rank], root))
        transport = Transport(
            family.store,
            f"{family.name}/rma/{low}-{high}",
            int(self._roots[self.rank] == high),
            2,
            self._index,
            PAGE,
            config=dataclasses.replace(
                load_config(), qps_per_nic=self.link_plan().rma_qps_per_nic
            ),
            status=self._status,
            atomics=True,
        )
        transport.peer_names = [low, high]
        family.rma[root] = transport
        return transport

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

    def _stream(self, side: torch.cuda.Stream | None = None) -> int:
        if side is None:
            stream = torch._C._cuda_getCurrentRawStream(self._index)
        else:
            stream = side.cuda_stream
        self._order.enter(stream, side)
        return stream

    def _ll(
        self,
        work: torch.Tensor,
        nbytes: int,
        op: ReduceOp,
        scale: float,
        out: torch.Tensor | None = None,
    ) -> None:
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
        kernel(
            t.table_ptr,
            t.state_ptr,
            t.counter_ptr,
            t.status_ptr,
            t.region.ptr,
            work.data_ptr(),
            (work if out is None else out).data_ptr(),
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
            t.status_ptr,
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

    def _check_sizes(
        self,
        name: str,
        big: torch.Tensor,
        small: torch.Tensor,
        *,
        same_dtype: bool = True,
    ) -> None:
        if same_dtype and big.dtype != small.dtype:
            raise TypeError(f"{name}: the tensors must have the same dtype")
        if big.numel() != self.world_size * small.numel():
            raise ValueError(
                f"{name}: the tensor sizes must have the ratio {self.world_size}, got "
                f"{big.numel()} and {small.numel()} elements"
            )

    def _check(self, name: str, *tensors: torch.Tensor) -> None:
        self.check()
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
