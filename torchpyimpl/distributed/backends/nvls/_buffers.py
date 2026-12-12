# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from typing import cast

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.nvls._options import PROVIDERS
from torchpyimpl.distributed.symmetric_memory import _mempool, _symm_mem
from torchpyimpl.distributed.symmetric_memory.backends._cuda_ipc import (
    cu_device_supports_multicast,
)


MAX_BLOCKS = 32
BARRIER_ROWS = MAX_BLOCKS
PAD_ROWS = BARRIER_ROWS + MAX_BLOCKS
_ALIGN = 4096


class Workspace:
    def __init__(
        self, group_size: int, device: torch.device, nbytes: int, provider: str
    ) -> None:
        pad_bytes = -(-PAD_ROWS * group_size * 4 // _ALIGN) * _ALIGN
        allocator = _symm_mem.get_allocator(PROVIDERS[provider])
        with torch.cuda.use_mem_pool(
            _mempool.get_mem_pool(device, allocator), device=device
        ):
            self._tensor = torch.empty(
                pad_bytes + 2 * nbytes, dtype=torch.uint8, device=device
            )
        with torch.cuda.device(device):
            self._tensor[:pad_bytes].zero_()
            self.counters = torch.zeros(
                3 * MAX_BLOCKS, dtype=torch.int32, device=device
            )
            torch.cuda.current_stream().synchronize()
        self.abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.nbytes = nbytes
        self.pad = self._tensor.data_ptr()
        self.data = self.pad + pad_bytes
        self.ll = self.data + nbytes
        self.multicast = False
        self.mc_pad = self.mc_data = self.mc_ll = 0
        self._pad_bytes = pad_bytes

    def rendezvous(self, group: dist.ProcessGroup) -> None:
        self._handle = symm_mem.rendezvous(self._tensor, group)
        mc = self._handle.multicast_ptr
        self.multicast = mc != 0
        self.mc_pad = mc
        self.mc_data = mc + self._pad_bytes if mc else 0
        self.mc_ll = self.mc_data + self.nbytes if mc else 0

    def peer_data(self, rank: int) -> int:
        handle = self._handle
        return handle.buffer_ptrs[rank] + handle.offset + self._pad_bytes

    def abort(self) -> None:
        self.abort_flag.fill_(1)


def create_workspace(
    group: dist.ProcessGroup, device: torch.device, nbytes: int, provider: str
) -> Workspace | None:
    ws: Workspace | None = None
    error: Exception | None = None
    supported = cu_device_supports_multicast(device.index)
    if supported:
        try:
            ws = Workspace(group.size(), device, nbytes, provider)
        except Exception as e:
            error = e
    votes: list[object] = [None] * group.size()
    dist.all_gather_object(votes, (supported, error is None), group=group)
    agreed = cast("list[tuple[bool, bool]]", votes)
    if error is not None:
        raise error
    if not all(ok for _, ok in agreed):
        raise RuntimeError(
            "nvls: a peer rank could not allocate its workspace; see the error "
            "of that rank"
        )
    if ws is None or not all(s for s, _ in agreed):
        return None
    ws.rendezvous(group)
    return ws if ws.multicast else None
