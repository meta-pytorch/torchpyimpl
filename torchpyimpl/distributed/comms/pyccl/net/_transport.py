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

from torchpyimpl.distributed.comms.pyccl.net import _fields as F
from torchpyimpl.distributed.comms.pyccl.net._memory import DeviceBuffer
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
        self.access = int(
            ib.AccessFlags.LOCAL_WRITE
            | ib.AccessFlags.REMOTE_WRITE
            | ib.AccessFlags.REMOTE_READ
        )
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
        mr_access = self.access | int(ib.AccessFlags.RELAXED_ORDERING)
        self._mrs = [self.region.register(nic.pd, mr_access) for nic in self.nics]
        self._exchange(store, prefix)
        rows, receives, self._maps, self._bells = map_queues(self._qps)
        self._finish(store, prefix, rows, receives)

    def _nic(self, row: int) -> _Device:
        return self.nics[(row % self.qps_per_peer) % len(self.nics)]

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
            )
            qp.to_rts(0)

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
        self.table = table.to(dev)
        self.state = state.to(dev)
        self.counter = torch.zeros(8, dtype=torch.int64, device=dev)
        self.err = torch.zeros(F.ERR_WORDS, dtype=torch.int64, pin_memory=True)
        torch.cuda.synchronize(self.device)
        self.table_ptr = int(self.table.data_ptr())
        self.state_ptr = int(self.state.data_ptr())
        self.counter_ptr = int(self.counter.data_ptr())
        self.err_ptr = int(self.err.data_ptr())
        store.set(f"{prefix}/ready/{self.me}", "1")
        store.wait([f"{prefix}/ready/{n}" for n in range(self.nodes)])

    def error(self) -> dict[str, int] | None:
        words = self.err.tolist()
        if not words[F.ERR_CODE]:
            return None
        return {
            "code": words[F.ERR_CODE],
            "row": words[F.ERR_ROW],
            "node": self.node_of(words[F.ERR_ROW]),
            "a": words[F.ERR_A],
            "b": words[F.ERR_B],
        }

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
