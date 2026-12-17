# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from torchpyimpl.distributed.symmetric_memory import _mempool, _symm_mem
from torchpyimpl.distributed.symmetric_memory._api import rendezvous
from torchpyimpl.distributed.symmetric_memory._symm_mem import CleanupStatus
from torchpyimpl.distributed.symmetric_memory.backends._cuda_ipc import (
    cu_device_supports_multicast,
)


if TYPE_CHECKING:
    import torch.distributed as dist


logger: logging.Logger = logging.getLogger(__name__)

MAX_BLOCKS = 32
BARRIER_ROWS = MAX_BLOCKS
PAD_ROWS = BARRIER_ROWS + MAX_BLOCKS
CHANNELS = 16
SLOTS = 2
SLOT_BYTES = 128 << 10
_ALIGN = 4096


def _release_rendezvous(handle: _symm_mem.SymmMemHandle) -> CleanupStatus:
    allocator = _symm_mem.allocator_for(handle.data_ptr)
    return allocator.release_peers(handle.data_ptr, handle.comm_ptr)


class Workspace:
    def __init__(self, group_size: int, device: torch.device, nbytes: int) -> None:
        rows = PAD_ROWS + 2 * CHANNELS
        pad_bytes = -(-rows * group_size * 4 // _ALIGN) * _ALIGN
        p2p_bytes = group_size * CHANNELS * SLOTS * SLOT_BYTES
        allocator = _symm_mem.get_allocator("CUDA")
        with torch.cuda.use_mem_pool(
            _mempool.get_mem_pool(device, allocator), device=device
        ):
            self._tensor = torch.empty(
                pad_bytes + 2 * nbytes + p2p_bytes, dtype=torch.uint8, device=device
            )
        with torch.cuda.device(device):
            self._tensor[:pad_bytes].zero_()
            self.counters = torch.zeros(
                3 * MAX_BLOCKS, dtype=torch.int32, device=device
            )
            self.p2p_counters = torch.zeros(
                2 * CHANNELS * group_size, dtype=torch.int32, device=device
            )
            self.peers = torch.zeros(group_size, dtype=torch.int64, device=device)
            torch.cuda.current_stream().synchronize()
        self.abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.nbytes = nbytes
        self.pad = self._tensor.data_ptr()
        self.data = self.pad + pad_bytes
        self.ll = self.data + nbytes
        self.p2p_offset = pad_bytes + 2 * nbytes
        self.multicast = False
        self.mc_pad = self.mc_data = self.mc_ll = 0
        self._pad_bytes = pad_bytes
        self._cpu: dist.ProcessGroupGloo | None = None

    def rendezvous(self, cpu: dist.ProcessGroupGloo) -> None:
        self._handle = rendezvous(self._tensor, rdzv_backend=cpu)
        self._cpu = cpu
        mc = self._handle.multicast_ptr
        self.multicast = mc != 0
        self.mc_pad = mc
        self.mc_data = mc + self._pad_bytes if mc else 0
        self.mc_ll = self.mc_data + self.nbytes if mc else 0
        bases = [ptr + self._handle.offset for ptr in self._handle.buffer_ptrs]
        self.peers.copy_(torch.tensor(bases, dtype=torch.int64))

    def peer_data(self, rank: int) -> int:
        handle = self._handle
        return handle.buffer_ptrs[rank] + handle.offset + self._pad_bytes

    def abort(self) -> None:
        self.abort_flag.fill_(1)

    def close(self) -> None:
        cpu, self._cpu = self._cpu, None
        if cpu is None:
            return
        status = _release_rendezvous(self._handle)
        if status is not CleanupStatus.CLEANED:
            logger.warning(
                "pyccl: the workspace keeps its peer state (%s)", status.name
            )


NO_MULTICAST = (
    "pyccl: the GPUs of this group share no multicast memory (NVLink SHARP). "
    "Use the pynccl or nccl backend on these GPUs."
)


def _agree(
    cpu: dist.ProcessGroupGloo, supported: bool, ok: bool
) -> list[tuple[bool, bool]]:
    mine = torch.tensor([supported, ok], dtype=torch.int32)
    out = [torch.empty_like(mine) for _ in range(cpu.size())]
    # pyrefly: ignore [missing-attribute]
    cpu.allgather([out], [mine]).wait()
    return [(bool(t[0]), bool(t[1])) for t in out]


def create_workspace(
    cpu: dist.ProcessGroupGloo, device: torch.device, nbytes: int
) -> Workspace:
    ws: Workspace | None = None
    error: Exception | None = None
    supported = False
    try:
        supported = cu_device_supports_multicast(device.index)
        if supported:
            ws = Workspace(cpu.size(), device, nbytes)
    except Exception as e:
        error = e
    agreed = _agree(cpu, supported, error is None)
    if error is not None:
        raise error
    if not all(ok for _, ok in agreed):
        raise RuntimeError(
            "pyccl: a peer rank could not allocate its workspace; see the error "
            "of that rank"
        )
    if ws is None or not all(s for s, _ in agreed):
        raise RuntimeError(NO_MULTICAST)
    ws.rendezvous(cpu)
    if not ws.multicast:
        ws.close()
        raise RuntimeError(NO_MULTICAST)
    return ws
