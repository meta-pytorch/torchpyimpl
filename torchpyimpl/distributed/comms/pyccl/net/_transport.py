# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import struct
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import torch.distributed as dist

import torch

from torchpyimpl.distributed.comms.pyccl._status import Finding, Record, Status
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.net import _fields as F
from torchpyimpl.distributed.comms.pyccl.net._memory import DeviceBuffer, register_range
from torchpyimpl.distributed.comms.pyccl.net._nic import (
    list_nics,
    load_config,
    NetConfig,
    PORT,
    roce_gid,
    select_nics,
)
from torchpyimpl.distributed.comms.pyccl.net._queues import map_queues


QUEUE_DEPTH: int = 256
MAX_QPS_PER_NIC: int = 8
MAX_ROWS: int = 32
RD_ATOMIC: int = 16
SYNDROMES: dict[int, str] = {
    0x01: "local length error",
    0x02: "local QP operation error",
    0x04: "local protection error",
    0x05: "work request flushed",
    0x10: "bad response",
    0x11: "local access error",
    0x12: "remote invalid request",
    0x13: "remote access error",
    0x14: "remote operation error",
    0x15: "transport retry count exceeded",
    0x16: "RNR retry count exceeded",
    0x22: "aborted",
}


def _ibverbs() -> Any:
    try:
        return importlib.import_module("ibverbs")
    except ImportError as e:
        raise RuntimeError(
            "pyccl net: install the ibverbs package (rdma4py) to use more than one node"
        ) from e


def _unhex(value: bytes) -> bytes:
    return bytes.fromhex(value.decode())


def qps_per_nic(nodes: int, nics: int, config: NetConfig) -> int:
    if config.qps_per_nic is not None:
        return config.qps_per_nic
    return max(1, min(MAX_QPS_PER_NIC, MAX_ROWS // max(1, (nodes - 1) * nics)))


class _Device:
    def __init__(self, ib: Any, name: str, config: NetConfig) -> None:
        self.name = name
        self.ctx = {d.name: d for d in ib.get_device_list()}[name].open()
        self.pd = self.ctx.alloc_pd()
        self.gid_index, self.gid = roce_gid(self.ctx, name, config)
        self.mtu = int(self.ctx.query_port(PORT).active_mtu)


class Transport:
    def __init__(
        self,
        store: dist.Store,
        prefix: str,
        me: int,
        nodes: int,
        device: int,
        region_bytes: int,
        *,
        config: NetConfig | None = None,
        status: Status | None = None,
        atomics: bool = False,
    ) -> None:
        if nodes < 2:
            raise ValueError(
                f"pyccl net: a transport needs 2 or more nodes, got {nodes}"
            )
        ib = _ibverbs()
        config = config or load_config()
        self._ib = ib
        self.me = me
        self.nodes = nodes
        self.device = device
        self.config = config
        self.status = status or Status(torch.device("cuda", device))
        self.status_ptr = self.status.ptr
        self.peer_names = list(range(nodes))
        self.access = int(
            ib.AccessFlags.LOCAL_WRITE
            | ib.AccessFlags.REMOTE_WRITE
            | ib.AccessFlags.REMOTE_READ
        )
        self.rd_atomic = 1
        if atomics:
            self.access |= int(ib.AccessFlags.REMOTE_ATOMIC)
            self.rd_atomic = RD_ATOMIC
        nics = select_nics(list_nics(ib), device, config)
        self.nics = [_Device(ib, n.name, config) for n in nics]
        self.qps_per_peer = qps_per_nic(nodes, len(nics), config) * len(nics)
        self.rows = (nodes - 1) * self.qps_per_peer
        self._cqs: list[Any] = []
        self._qps: list[Any] = []
        for row in range(self.rows):
            nic = self._nic(row)
            send_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            recv_cq = nic.ctx.create_cq(QUEUE_DEPTH)
            qp = nic.pd.create_qp(
                ib.QPInitAttr(
                    send_cq=send_cq,
                    recv_cq=recv_cq,
                    qp_type=ib.QPType.RC,
                    max_send_wr=QUEUE_DEPTH,
                    max_recv_wr=QUEUE_DEPTH,
                )
            )
            self._cqs += [send_cq, recv_cq]
            self._qps.append(qp)
        with torch.cuda.device(device):
            self.region = DeviceBuffer(region_bytes, device)
        self.mr_access = self.access | int(ib.AccessFlags.RELAXED_ORDERING)
        self._mrs = [self.region.register(nic.pd, self.mr_access) for nic in self.nics]
        self._exchange(store, prefix)
        rows, receives, self._maps, self._bells = map_queues(self._qps)
        self._finish(store, prefix, rows, receives)

    def _nic(self, row: int) -> _Device:
        return self.nics[self.nic_of(row)]

    def nic_of(self, row: int) -> int:
        return (row % self.qps_per_peer) % len(self.nics)

    def register(self, ptr: int, nbytes: int) -> list[Any]:
        return [
            register_range(nic.pd, ptr, nbytes, self.mr_access) for nic in self.nics
        ]

    def node_of(self, row: int) -> int:
        peer = row // self.qps_per_peer
        return peer if peer < self.me else peer + 1

    def _exchange(self, store: dist.Store, prefix: str) -> None:
        for i, mr in enumerate(self._mrs):
            store.set(
                f"{prefix}/region/{self.me}/{i}",
                struct.pack("!QI", self.region.ptr, mr.rkey).hex(),
            )
        for row, qp in enumerate(self._qps):
            nic = self._nic(row)
            info = self._ib.local_qp_info(
                qp, nic.ctx.query_port(PORT), nic.gid, port=PORT
            )
            k = row % self.qps_per_peer
            store.set(
                f"{prefix}/qp/{self.me}/{self.node_of(row)}/{k}", info.to_bytes().hex()
            )
        for row, qp in enumerate(self._qps):
            nic = self._nic(row)
            k = row % self.qps_per_peer
            remote = self._ib.QPInfo.from_bytes(
                _unhex(store.get(f"{prefix}/qp/{self.node_of(row)}/{self.me}/{k}"))
            )
            qp.to_init(PORT, self.access)
            qp.to_rtr(
                remote,
                sgid_index=nic.gid_index,
                mtu=min(nic.mtu, int(remote.mtu)),
                hop_limit=self.config.hop_limit,
                traffic_class=self.config.traffic_class,
                max_dest_rd_atomic=self.rd_atomic,
            )
            qp.to_rts(0, max_rd_atomic=self.rd_atomic)

    def _finish(
        self,
        store: dist.Store,
        prefix: str,
        rows: list[dict[int, int]],
        receives: list[int],
    ) -> None:
        nic_index = {id(n): i for i, n in enumerate(self.nics)}
        table = torch.zeros(self.rows, F.FIELDS, dtype=torch.int64)
        state = torch.zeros(self.rows, F.STATE, dtype=torch.int64)
        for row, fields in enumerate(rows):
            i = nic_index[id(self._nic(row))]
            remote, rkey = struct.unpack(
                "!QI", _unhex(store.get(f"{prefix}/region/{self.node_of(row)}/{i}"))
            )
            fields.update(
                {
                    F.REMOTE: remote,
                    F.RKEY: rkey,
                    F.LOCAL: self.region.ptr,
                    F.LKEY: self._mrs[i].lkey,
                }
            )
            for name, value in fields.items():
                table[row, name] = value
            state[row, F.RQ_PI] = receives[row]
        dev = torch.device("cuda", self.device)
        self._rows_cpu = table
        self.table = table.to(dev)
        self.state = state.to(dev)
        self.counter = torch.zeros(8, dtype=torch.int64, device=dev)
        torch.cuda.synchronize(self.device)
        self.table_ptr = int(self.table.data_ptr())
        self.state_ptr = int(self.state.data_ptr())
        self.counter_ptr = int(self.counter.data_ptr())
        store.set(f"{prefix}/ready/{self.me}", "1")
        store.wait([f"{prefix}/ready/{n}" for n in range(self.nodes)])

    def describe(self, record: Record, timeout: str) -> Finding | None:
        if record.code == S.LL_TIMEOUT:
            if not 0 <= record.where - self.region.ptr < self.region.nbytes:
                return None
            peer = self.peer_names[record.a]
            return Finding(
                f"waited {timeout} for small-message data from rank {peer} "
                f"over the network",
                peer,
            )
        if record.code not in (S.CQ_TIMEOUT, S.CQE_ERROR):
            return None
        for row in range(self.rows):
            fields = self._rows_cpu[row]
            if record.where == int(fields[F.CQ]):
                queue = "send"
            elif record.where == int(fields[F.RCQ]):
                queue = "receive"
            else:
                continue
            peer = self.peer_names[self.node_of(row)]
            where = f"network {queue} queue row {row}"
            if record.code == S.CQE_ERROR:
                syndrome = (record.b >> 56) & 0xFF
                vendor = (record.b >> 48) & 0xFF
                name = SYNDROMES.get(syndrome, "unknown error")
                return Finding(
                    f"the {where} to rank {peer} reported {name} (opcode "
                    f"{record.a}, syndrome 0x{syndrome:02x}, vendor syndrome "
                    f"0x{vendor:02x})",
                    peer,
                )
            if queue == "send":
                text = f"waited {timeout} for the network to complete a send to rank {peer}"
            else:
                text = f"waited {timeout} for network data from rank {peer}"
            return Finding(f"{text} ({where}). Rank {peer} did not respond", peer)
        return None

    def close(self) -> None:
        torch.cuda.synchronize(self.device)
        self._maps.close()
        self._bells.close()
        for obj in (*self._qps, *self._cqs, *self._mrs):
            obj.close()
        for nic in self.nics:
            nic.pd.close()
            nic.ctx.close()
        self.region.close()
        self._qps, self._cqs, self._mrs = [], [], []
