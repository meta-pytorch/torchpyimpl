# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl.algorithms import one_shot
from torchpyimpl.distributed.comms.pyccl.device.sync import flag_slots
from torchpyimpl.distributed.symmetric_memory._stream_order import group_stream_guard


DEFAULT_SCRATCH_BYTES: int = 16 << 20
DEFAULT_TIMEOUT: timedelta = timedelta(minutes=10)
_ALIGN: int = 128


def _round_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


class Communicator:
    def __init__(
        self,
        store: dist.Store,
        rank: int,
        world_size: int,
        device: torch.device | int,
        *,
        name: str = "pyccl",
        scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
        timeout: timedelta = DEFAULT_TIMEOUT,
    ) -> None:
        if scratch_bytes <= 0 or scratch_bytes % one_shot.VEC_BYTES:
            raise ValueError(
                f"Communicator: scratch_bytes must be a positive multiple of "
                f"{one_shot.VEC_BYTES}, got {scratch_bytes}"
            )
        index = device if isinstance(device, int) else device.index
        if index is None:
            raise ValueError(f"Communicator: device needs an index, got {device}")
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", index)
        self.timeout_ms = int(timeout.total_seconds() * 1000)
        self._scratch_bytes = scratch_bytes
        self._debug_delay = one_shot.NO_DELAY
        self._group = symm_mem.StoreGroup(
            store, rank, world_size, name, self.timeout_ms
        )

        flag_bytes = _round_up(
            4 * flag_slots(world_size, one_shot.PHASES, one_shot.MAX_BLOCKS), _ALIGN
        )
        with torch.cuda.device(self.device):
            self._buffer = symm_mem.empty(
                flag_bytes + scratch_bytes, dtype=torch.uint8, device=self.device
            )
            self._buffer[:flag_bytes].zero_()
            torch.cuda.synchronize()
            self._handle = symm_mem.rendezvous(self._buffer, self._group)
            bases = [p + self._handle.offset for p in self._handle.buffer_ptrs]
            if any(b % _ALIGN for b in bases):
                raise RuntimeError(f"Communicator: unaligned heap bases {bases}")
            self._flag_table = torch.tensor(
                bases, dtype=torch.int64, device=self.device
            )
            self._scratch_table = torch.tensor(
                [b + flag_bytes for b in bases], dtype=torch.int64, device=self.device
            )
            torch.cuda.synchronize()
            for dtype in one_shot.CUTE_DTYPES:
                one_shot.precompile(world_size, dtype, index, self.timeout_ms > 0)
        self._group.barrier()

    def __repr__(self) -> str:
        return (
            f"Communicator(name={self._group.name!r}, rank={self.rank}, "
            f"world_size={self.world_size}, device={self.device})"
        )

    def all_reduce(self, tensor: torch.Tensor) -> None:
        self._check(tensor)
        n = tensor.numel()
        if n == 0:
            return
        flat = tensor.view(-1)
        vec = one_shot.VEC_BYTES // tensor.element_size()
        aligned = tensor.data_ptr() % one_shot.VEC_BYTES == 0
        chunk = self._scratch_bytes // tensor.element_size() // vec * vec
        with torch.cuda.device(self.device), group_stream_guard(self._handle):
            for start in range(0, n, chunk):
                part = flat[start : start + chunk]
                bulk = part.numel() // vec * vec if aligned else 0
                if bulk:
                    self._one_shot(part[:bulk], vec)
                if bulk < part.numel():
                    self._one_shot(part[bulk:], 1)

    def _one_shot(self, part: torch.Tensor, vec: int) -> None:
        one_shot.one_shot_all_reduce(
            part,
            part,
            self._scratch_table,
            self._flag_table,
            self.rank,
            self.world_size,
            vec,
            self.timeout_ms,
            self._debug_delay,
        )

    def _check(self, tensor: torch.Tensor) -> None:
        if tensor.device != self.device:
            raise ValueError(
                f"all_reduce: the tensor is on {tensor.device}, but the "
                f"communicator uses {self.device}"
            )
        if tensor.dtype not in one_shot.CUTE_DTYPES:
            raise TypeError(
                f"all_reduce: dtype {tensor.dtype} is not supported; use one of "
                f"{sorted(str(d) for d in one_shot.CUTE_DTYPES)}"
            )
        if not tensor.is_contiguous():
            raise ValueError("all_reduce: the tensor must be contiguous")
