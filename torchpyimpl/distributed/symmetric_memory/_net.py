# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import logging
import mmap
import os
import socket
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import torch
import torch.distributed as dist
from cuda.bindings import driver

from torchpyimpl.distributed.symmetric_memory import _rdzv, _symm_mem


if TYPE_CHECKING:
    from collections.abc import Callable

    from torch._C._distributed_c10d import Backend

    from torchpyimpl.distributed.symmetric_memory._symm_mem import SymmMemHandle


logger: logging.Logger = logging.getLogger(__name__)

PORT: int = 1
QUEUE_DEPTH: int = 256
WQE_BYTES: int = 64

(
    SQ,
    SQ_MASK,
    SQ_NUM,
    QPN,
    SQ_DBREC,
    DB,
    CQ,
    CQ_MASK,
    CQ_LOG,
    CQ_NUM,
    CQ_DBREC,
    RQ_DBREC,
    RCQ,
    RCQ_MASK,
    RCQ_LOG,
    RCQ_DBREC,
    REMOTE,
    RKEY,
    LOCAL,
    LKEY,
) = range(20)
FIELDS: int = 24
PI, SQ_DONE, CQ_PI, CQ_CI, RQ_PI, RCQ_CI = range(6)
STATE: int = 8


@dataclass(frozen=True)
class NetSpec:
    queues: int = 1
    traffic_class: int = 0
    gid_index: int | None = None
    devices: tuple[str, ...] = ()
    domain_size: int | None = None


@dataclass(frozen=True)
class Topology:
    rank: int
    world_size: int
    domain_size: int

    @property
    def num_domains(self) -> int:
        return self.world_size // self.domain_size

    @property
    def domain(self) -> int:
        return self.rank // self.domain_size

    @property
    def rail(self) -> int:
        return self.rank % self.domain_size

    def rail_peer(self, domain: int) -> int:
        return domain * self.domain_size + self.rail

    def peer_domains(self) -> list[int]:
        return [d for d in range(self.num_domains) if d != self.domain]


def topology(hosts: list[str], rank: int, domain_size: int | None) -> Topology:
    world_size = len(hosts)
    if domain_size is None:
        counts = {host: hosts.count(host) for host in dict.fromkeys(hosts)}
        if len(set(counts.values())) != 1:
            raise ValueError(
                f"connect: the hosts have different numbers of ranks: {counts}. "
                "Give each host the same number of ranks"
            )
        domain_size = counts[hosts[0]]
    if domain_size < 1 or world_size % domain_size:
        raise ValueError(
            f"connect: the domain size {domain_size} does not divide the group "
            f"size {world_size}"
        )
    for start in range(0, world_size, domain_size):
        if len(set(hosts[start : start + domain_size])) != 1:
            raise ValueError(
                f"connect: ranks {start} to {start + domain_size - 1} are not on one "
                "host. Give each host the same number of ranks, in consecutive order"
            )
    return Topology(rank, world_size, domain_size)


def _ibverbs() -> Any:
    try:
        _ibverbs = importlib.import_module("torch.distributed._ibverbs")
    except ImportError as e:
        raise RuntimeError(
            "connect: this PyTorch has no torch.distributed._ibverbs"
        ) from e
    if not _ibverbs.is_available():
        raise RuntimeError(f"connect: ibverbs: {_ibverbs.unavailable_reason()}")
    return _ibverbs


def register(pd: Any, ptr: int, nbytes: int, device: int) -> Any:
    base = ptr & ~(mmap.PAGESIZE - 1)
    end = -(-(ptr + nbytes) // mmap.PAGESIZE) * mmap.PAGESIZE
    torch.cuda.synchronize(device)
    err, fd = driver.cuMemGetHandleForAddressRange(
        base,
        end - base,
        driver.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
        0,
    )
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"connect: cuMemGetHandleForAddressRange failed: {err}")
    try:
        return pd.reg_dmabuf_mr(ptr - base, nbytes, ptr, int(fd))
    finally:
        os.close(int(fd))


def _device_of(handle: SymmMemHandle) -> int:
    rec, _ = _symm_mem.allocator_for(handle.data_ptr).find_covering(handle.data_ptr)
    if rec is None:
        raise ValueError("connect: the handle is not from a symmetric allocation")
    return rec.device


class _Nic:
    def __init__(self, ib: Any, name: str, spec: NetSpec) -> None:
        self.name = name
        self.ctx = ib.open_device(name)
        self.pd = self.ctx.alloc_pd()
        self.gid_index = (
            ib.default_gid_index(self.ctx, PORT)
            if spec.gid_index is None
            else spec.gid_index
        )

    def close(self) -> None:
        self.pd.close()
        self.ctx.close()


class PeerTable:
    def __init__(
        self, topo: Topology, device: int, queues: int, nics: list[_Nic], mrs: list[Any]
    ) -> None:
        self.topology = topo
        self.device = device
        self.queues_per_peer = queues * len(nics)
        self.num_nics = len(nics)
        self._nics = nics
        self._local = [(mr.iova, mr.lkey) for mr in mrs]
        self.rows = (topo.num_domains - 1) * self.queues_per_peer
        dev = torch.device("cuda", device)
        self.table = torch.zeros(
            max(1, self.rows), FIELDS, dtype=torch.int64, device=dev
        )
        self.state = torch.zeros(
            max(1, self.rows), STATE, dtype=torch.int64, device=dev
        )
        self.fields = torch.zeros(max(1, self.rows), FIELDS, dtype=torch.int64)
        self._close: list[Callable[[], None]] = []
        self.closed = False

    @property
    def ptr(self) -> int:
        return self.table.data_ptr()

    @property
    def state_ptr(self) -> int:
        return self.state.data_ptr()

    def nic_of(self, row: int) -> int:
        return (row % self.queues_per_peer) % self.num_nics

    def domain_of(self, row: int) -> int:
        return self.topology.peer_domains()[row // self.queues_per_peer]

    def peer_of(self, row: int) -> int:
        return self.topology.rail_peer(self.domain_of(row))

    def row(self, domain: int, queue: int) -> int:
        return self.topology.peer_domains().index(domain) * self.queues_per_peer + queue

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        torch.cuda.synchronize(self.device)
        first: BaseException | None = None
        while self._close:
            try:
                self._close.pop()()
            except BaseException as e:
                logger.exception("connect: a close step failed")
                first = first or e
        if first is not None:
            raise first


def _agree(backend: Backend, payload: dict[str, Any]) -> list[dict[str, Any]]:
    everyone = [dict(p) for p in _rdzv.all_gather_object(backend, payload)]  # type: ignore[arg-type]
    failed = [r for r, p in enumerate(everyone) if p.get("error")]
    if failed:
        r = failed[0]
        raise RuntimeError(
            f"connect: rank {r} could not set up the network: {everyone[r]['error']}"
        )
    return everyone


def _rdzv_backend(group: dist.ProcessGroup | Backend) -> Backend:
    if isinstance(group, dist.ProcessGroup):
        return _rdzv.default_rdzv_backend(group)
    return group


def connect(
    handle: SymmMemHandle,
    group: dist.ProcessGroup | Backend,
    net: NetSpec | None = None,
) -> PeerTable:
    spec = net or NetSpec()
    backend = _rdzv_backend(group)
    rank = backend.rank()
    device = _device_of(handle)
    table: PeerTable | None = None
    nics: list[_Nic] = []
    mrs: list[Any] = []
    ib: Any = None
    error = ""
    try:
        ib = _ibverbs()
        names = list(spec.devices) or ib.nearest_devices(device, PORT)
        if not names:
            raise RuntimeError("no RDMA device has an active port")
        for name in names:
            nics.append(_Nic(ib, name, spec))
            mrs.append(register(nics[-1].pd, handle.buffer_ptr, handle.size, device))
    except Exception as e:
        logger.exception("connect: the local setup failed")
        error = f"{type(e).__name__}: {e}"
    try:
        hosts = _agree(
            backend,
            {
                "host": socket.gethostname(),
                "nics": len(nics),
                "mrs": [(mr.iova, mr.rkey) for mr in mrs],
                "base": handle.buffer_ptr,
                "error": error,
            },
        )
        topo = topology([p["host"] for p in hosts], rank, spec.domain_size)
        counts = {p["nics"] for p in hosts}
        if len(counts) != 1:
            raise RuntimeError(
                f"connect: the ranks use different numbers of NICs: {sorted(counts)}"
            )
        table = PeerTable(topo, device, spec.queues, nics, mrs)
        table._close += [nic.close for nic in nics]
        table._close += [mr.close for mr in mrs]
        nics, mrs = [], []
        _connect_queues(table, backend, hosts, spec, ib)
    except BaseException:
        if table is not None:
            table.close()
        for obj in (*mrs, *nics):
            obj.close()
        raise
    return table


def _connect_queues(
    table: PeerTable,
    backend: Backend,
    hosts: list[dict[str, Any]],
    spec: NetSpec,
    ib: Any,
) -> None:
    mlx5 = importlib.import_module("torch.distributed._ibverbs.mlx5")

    topo = table.topology
    qps: list[Any] = []
    infos: dict[int, list[bytes]] = {}
    error = ""
    try:
        for row in range(table.rows):
            nic = table._nics[table.nic_of(row)]
            send_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            table._close.append(send_cq.close)
            recv_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            table._close.append(recv_cq.close)
            qp = nic.pd.create_qp(
                send_cq, recv_cq, max_send_wr=QUEUE_DEPTH, max_recv_wr=QUEUE_DEPTH
            )
            table._close.append(qp.close)
            qps.append(qp)
            info = qp.local_info(PORT, nic.gid_index)
            infos.setdefault(table.domain_of(row), []).append(info.to_bytes())
    except Exception as e:
        logger.exception("connect: the queue pairs could not be made")
        error = f"{type(e).__name__}: {e}"
    peers = _agree(backend, {"qp": infos, "error": error})
    try:
        for row, qp in enumerate(qps):
            nic = table._nics[table.nic_of(row)]
            remote = peers[table.peer_of(row)]["qp"][topo.domain]
            qp.to_init(PORT)
            qp.to_rtr(
                ib.QPInfo.from_bytes(remote[row % table.queues_per_peer]),
                nic.gid_index,
                traffic_class=spec.traffic_class,
            )
            qp.to_rts()
        gpu = mlx5.map_queues(qps, table.device) if qps else None
        if gpu is not None:
            table._close.append(gpu.close)
            _fill(table, gpu.queues, hosts)
        error = ""
    except Exception as e:
        logger.exception("connect: the queue pairs could not connect")
        error = f"{type(e).__name__}: {e}"
    _agree(backend, {"error": error})


def _fill(table: PeerTable, queues: list[Any], hosts: list[dict[str, Any]]) -> None:
    state = torch.zeros_like(table.state, device="cpu")
    for row, q in enumerate(queues):
        if (q.sq_stride, q.send_cq.cqe_size, q.recv_cq.cqe_size) != (WQE_BYTES,) * 3:
            raise RuntimeError(
                "connect: the kernels need 64-byte WQEs and CQEs, got "
                f"{q.sq_stride}, {q.send_cq.cqe_size} and {q.recv_cq.cqe_size}"
            )
        nic = table.nic_of(row)
        remote_iova, remote_rkey = hosts[table.peer_of(row)]["mrs"][nic]
        local_iova, local_lkey = table._local[nic]
        values = {
            SQ: q.sq_buf,
            SQ_MASK: q.sq_wqe_cnt - 1,
            SQ_NUM: q.sq_wqe_cnt,
            QPN: q.qpn,
            SQ_DBREC: q.sq_dbrec,
            DB: q.bf_reg,
            CQ: q.send_cq.buf,
            CQ_MASK: q.send_cq.cqe_cnt - 1,
            CQ_LOG: q.send_cq.cqe_cnt.bit_length() - 1,
            CQ_NUM: q.send_cq.cqe_cnt,
            CQ_DBREC: q.send_cq.dbrec,
            RQ_DBREC: q.rq_dbrec,
            RCQ: q.recv_cq.buf,
            RCQ_MASK: q.recv_cq.cqe_cnt - 1,
            RCQ_LOG: q.recv_cq.cqe_cnt.bit_length() - 1,
            RCQ_DBREC: q.recv_cq.dbrec,
            REMOTE: remote_iova,
            RKEY: remote_rkey,
            LOCAL: local_iova,
            LKEY: local_lkey,
        }
        for name, value in values.items():
            table.fields[row, name] = value
        state[row, RQ_PI] = q.rq_wqe_cnt
    table.table.copy_(table.fields)
    table.state.copy_(state)
    torch.cuda.synchronize(table.device)
