# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
import socket
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from cuda.bindings import driver

from torchpyimpl.distributed.backends.pyccl._buffers import (
    _release_rendezvous,
    create_workspace,
)
from torchpyimpl.distributed.backends.pyccl.kernels._ops import VEC_BYTES
from torchpyimpl.distributed.backends.pyccl.kernels.ht import reduce_scatter
from torchpyimpl.distributed.backends.pyccl.kernels.ll import (
    ll_all_gather,
    ll_reduce_scatter,
    ll_slot_bytes,
)
from torchpyimpl.distributed.backends.pyccl.kernels.net import (
    COUNTERS,
    Layout,
    LOOKAHEAD,
    NetStep,
    queue_count,
)
from torchpyimpl.distributed.backends.pyccl.kernels.staged import staged_all_gather
from torchpyimpl.distributed.symmetric_memory import _mempool, _rdzv, _symm_mem
from torchpyimpl.distributed.symmetric_memory._api import rendezvous
from torchpyimpl.distributed.symmetric_memory._net import connect, topology
from torchpyimpl.distributed.symmetric_memory._symm_mem import CleanupStatus


if TYPE_CHECKING:
    from datetime import timedelta

    from torchpyimpl.distributed.backends.pyccl._buffers import Workspace
    from torchpyimpl.distributed.backends.pyccl.kernels._reduce import Reduction
    from torchpyimpl.distributed.symmetric_memory._net import (
        NetSpec,
        PeerTable,
        Topology,
    )
    from torchpyimpl.distributed.symmetric_memory._symm_mem import SymmMemHandle


logger: logging.Logger = logging.getLogger(__name__)

SHARD_BYTES = 2 << 20
UNICAST_DOMAIN = 2


def find_topology(cpu: dist.ProcessGroupGloo, rank: int, net: NetSpec) -> Topology:
    hosts = [str(h) for h in _rdzv.all_gather_object(cpu, socket.gethostname())]
    return topology(hosts, rank, net.domain_size)


def _node_bytes(size: int, workspace_bytes: int) -> int:
    if size != UNICAST_DOMAIN:
        return workspace_bytes
    # An LL slot has nbytes // (2 * size) bytes, and it must hold a full part.
    return max(workspace_bytes, 2 * size * size * SHARD_BYTES)


def _copy(dst: int, src: int, nbytes: int, stream: int) -> None:
    (err,) = driver.cuMemcpyDtoDAsync(dst, src, nbytes, stream)
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"pyccl: cuMemcpyDtoDAsync failed: {err}")


class Hybrid:
    def __init__(
        self,
        store: dist.Store,
        topo: Topology,
        device: torch.device,
        cpu: dist.ProcessGroupGloo,
        workspace_bytes: int,
        net: NetSpec,
        timeout: timedelta,
    ) -> None:
        self.topology = topo
        self.device = device
        self.workspace: Workspace | None = None
        self.table: PeerTable | None = None
        self._handle: SymmMemHandle | None = None
        self._buf: torch.Tensor | None = None
        self.error = torch.zeros(4, dtype=torch.int64, pin_memory=True)
        self._abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        error = ""
        try:
            node = dist.ProcessGroupGloo(
                dist.PrefixStore(f"pyccl/node/{topo.domain}", store),
                topo.rail,
                topo.domain_size,
                timeout,
            )
            if topo.domain_size > 1:
                self.workspace = create_workspace(
                    node, device, _node_bytes(topo.domain_size, workspace_bytes)
                )
            allocator = _symm_mem.get_allocator("CUDA")
            pool = _mempool.get_mem_pool(device, allocator)
            self.layout = Layout(SHARD_BYTES, topo.num_domains)
            with torch.cuda.use_mem_pool(pool, device=device):
                self._buf = torch.empty(
                    self.layout.nbytes, dtype=torch.uint8, device=device
                )
            self._handle = rendezvous(self._buf, rdzv_backend=node)
            self.counters = torch.zeros(COUNTERS, dtype=torch.int64, device=device)
            self._side = torch.cuda.Stream(device=device)
        except Exception as e:
            logger.exception("pyccl: the node setup failed")
            error = f"{type(e).__name__}: {e}"
        errors = [str(x) for x in _rdzv.all_gather_object(cpu, error)]
        failed = [r for r, x in enumerate(errors) if x]
        if failed:
            self.close()
            raise RuntimeError(
                f"pyccl: rank {failed[0]} could not set up its node: "
                f"{errors[failed[0]]}"
            )
        try:
            if self._handle is None:
                raise RuntimeError("pyccl: the network buffer has no rendezvous")
            self.table = connect(self._handle, cpu, net)
        except BaseException:
            self.close()
            raise
        self.step = NetStep(
            self.table.ptr,
            self.table.state_ptr,
            self.counters.data_ptr(),
            self._handle.buffer_ptr,
            self.layout,
            topo.domain,
            self.table.queues_per_peer,
            self.abort_flag.data_ptr(),
            self.error.data_ptr(),
            device.index,
        )

    @property
    def abort_flag(self) -> torch.Tensor:
        ws = self.workspace
        return ws.abort_flag if ws is not None else self._abort_flag

    def abort(self) -> None:
        self.abort_flag.fill_(1)

    def chunks(self) -> int:
        size = self.topology.domain_size
        if size != UNICAST_DOMAIN:
            return size * SHARD_BYTES
        # NCCL reduces with unicast kernels on 2 GPUs. The LL kernel is
        # unicast and adds in rank order, so each part must fit an LL slot.
        unit = size * VEC_BYTES
        return min(size * SHARD_BYTES, self.node_ll_bytes() // unit * unit)

    def node_ll_bytes(self) -> int:
        ws = self.workspace
        return 0 if ws is None else ll_slot_bytes(ws, self.topology.domain_size)

    def all_reduce(
        self, ptr: int, nbytes: int, red: Reduction, stream: int, timeout_ns: int
    ) -> None:
        topo, ws, handle = self.topology, self.workspace, self._handle
        if self.table is None or handle is None:
            raise dist.DistBackendError("pyccl: the network part is closed")
        main = torch.cuda.current_stream(self.device)
        side = self._side
        base = handle.buffer_ptr
        staging, result = base + self.layout.staging, base + self.layout.result
        node = {
            "rank": topo.rail,
            "world_size": topo.domain_size,
            "device": self.device.index,
            "stream": stream,
            "timeout_ns": timeout_ns,
        }
        slot = self.node_ll_bytes()
        step = self.chunks()
        offsets = list(range(0, nbytes, step))
        shards = [min(step, nbytes - off) // topo.domain_size for off in offsets]
        count = queue_count(shards[0], self.step.queues)

        def scatter(i: int) -> torch.cuda.Event:
            src, shard = ptr + offsets[i], shards[i]
            if ws is None:
                _copy(staging, src, shard, stream)
            elif shard * topo.domain_size <= slot:
                ll_reduce_scatter(src, staging, shard, red, ws, **node)
            else:
                reduce_scatter(src, 0, staging, shard, red, ws, **node)
            self.step.stage(shard, stream)
            staged = torch.cuda.Event()
            staged.record(main)
            return staged

        def gather(i: int, received: torch.cuda.Event) -> None:
            dst, shard = ptr + offsets[i], shards[i]
            main.wait_event(received)
            self.step.reduce(shard, red.kind, stream)
            if ws is None:
                _copy(dst, result, shard, stream)
            elif shard <= slot:
                ll_all_gather(result, dst, shard, ws, **node)
            else:
                staged_all_gather(result, dst, shard, ws, **node)

        def receive(i: int, keep: int) -> torch.cuda.Event:
            self.step.wait(count, keep, side.cuda_stream, timeout_ns)
            received = torch.cuda.Event()
            received.record(side)
            return received

        parts = len(offsets)
        side.wait_stream(main)
        for i in range(parts):
            side.wait_event(scatter(i))
            self.step.post(shards[i], count, side.cuda_stream, timeout_ns)
            if i >= LOOKAHEAD:
                gather(i - LOOKAHEAD, receive(i - LOOKAHEAD, LOOKAHEAD))
        for i in range(max(0, parts - LOOKAHEAD), parts):
            gather(i, receive(i, parts - 1 - i))
        main.wait_stream(side)

    def close(self) -> None:
        table, self.table = self.table, None
        if table is not None:
            table.close()
        handle, self._handle = self._handle, None
        if handle is not None:
            status = _release_rendezvous(handle)
            if status is not CleanupStatus.CLEANED:
                logger.warning("pyccl: the network buffer keeps its peer state")
        self._buf = None
        ws, self.workspace = self.workspace, None
        if ws is not None:
            ws.close()
