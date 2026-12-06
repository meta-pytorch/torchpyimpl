# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta
from typing import NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl._streams import StreamOrder
from torchpyimpl.distributed.comms.pyccl.algorithms import one_shot, two_shot
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    CUTE_DTYPES,
    NO_DELAY,
    VEC_BYTES,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import flag_slots


DEFAULT_SCRATCH_BYTES: int = 32 << 20
DEFAULT_TIMEOUT: timedelta = timedelta(minutes=10)
ONE_SHOT_MAX_BYTES: int = 256 << 10
ALGORITHMS: tuple[str, ...] = ("one_shot", "two_shot")
_ALIGN: int = 128


def _round_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


class _Kernels(NamedTuple):
    one_shot: Callable[..., None]
    one_shot_scalar: Callable[..., None]
    two_shot: Callable[..., None]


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
        if scratch_bytes < 2 * world_size * VEC_BYTES or scratch_bytes % VEC_BYTES:
            raise ValueError(
                f"Communicator: scratch_bytes must be a multiple of {VEC_BYTES} "
                f"and at least {2 * world_size * VEC_BYTES}, got {scratch_bytes}"
            )
        index = device if isinstance(device, int) else device.index
        if index is None:
            raise ValueError(f"Communicator: device needs an index, got {device}")
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", index)
        self.timeout_ms = int(timeout.total_seconds() * 1000)
        self._index = index
        self._timeout_ns = self.timeout_ms * 1_000_000
        self._bounded = self.timeout_ms > 0
        self._scratch_bytes = scratch_bytes
        self._debug_delay = NO_DELAY
        self._algorithm: str | None = None
        self._order = StreamOrder(index)
        self._group = symm_mem.StoreGroup(
            store, rank, world_size, name, self.timeout_ms
        )

        flag_bytes = _round_up(4 * flag_slots(world_size), _ALIGN)
        with torch.cuda.device(index):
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
            self._flag_ptr = int(self._flag_table.data_ptr())
            self._scratch_ptr = int(self._scratch_table.data_ptr())
            self._kernels = {d: self._kernel_set(d, NO_DELAY[0]) for d in CUTE_DTYPES}
        self._group.barrier()

    def __repr__(self) -> str:
        return (
            f"Communicator(name={self._group.name!r}, rank={self.rank}, "
            f"world_size={self.world_size}, device={self.device})"
        )

    def all_reduce(self, tensor: torch.Tensor) -> None:
        kernels = self._kernels.get(tensor.dtype)
        if (
            kernels is None
            or tensor.device != self.device
            or not tensor.is_contiguous()
        ):
            raise self._invalid(tensor)
        n = tensor.numel()
        if n == 0:
            return
        if self._debug_delay is not NO_DELAY:
            kernels = self._kernel_set(tensor.dtype, self._debug_delay[0])
        if torch.cuda.current_device() == self._index:
            self._all_reduce(tensor, n, kernels)
        else:
            with torch.cuda.device(self._index):
                self._all_reduce(tensor, n, kernels)

    def _all_reduce(self, tensor: torch.Tensor, n: int, kernels: _Kernels) -> None:
        stream = torch._C._cuda_getCurrentRawStream(self._index)
        self._order.enter(stream)
        ptr = tensor.data_ptr()
        itemsize = tensor.element_size()
        vec = VEC_BYTES // itemsize
        n_vec = n // vec if ptr % VEC_BYTES == 0 else 0
        if n_vec:
            if self._select(n_vec * VEC_BYTES) == "one_shot":
                self._one_shot(kernels.one_shot, ptr, n_vec, VEC_BYTES, stream)
            else:
                self._two_shot(kernels.two_shot, ptr, n_vec, stream)
        tail = n - n_vec * vec
        if tail:
            tail_ptr = ptr + n_vec * VEC_BYTES
            self._one_shot(kernels.one_shot_scalar, tail_ptr, tail, itemsize, stream)

    def _select(self, nbytes: int) -> str:
        if self._algorithm is not None:
            return self._algorithm
        return "one_shot" if nbytes <= ONE_SHOT_MAX_BYTES else "two_shot"

    def _one_shot(
        self,
        kernel: Callable[..., None],
        ptr: int,
        count: int,
        unit: int,
        stream: int,
    ) -> None:
        chunk = self._scratch_bytes // unit
        for start in range(0, count, chunk):
            n = min(chunk, count - start)
            p = ptr + start * unit
            kernel(
                p,
                p,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                n,
                self._timeout_ns,
                self._debug_delay[1],
                one_shot.blocks(n),
                stream,
            )

    def _two_shot(
        self, kernel: Callable[..., None], ptr: int, n_vec: int, stream: int
    ) -> None:
        w = self.world_size
        chunk = self._scratch_bytes // VEC_BYTES // (2 * w) * w
        for start in range(0, n_vec, chunk):
            n = min(chunk, n_vec - start)
            p = ptr + start * VEC_BYTES
            kernel(
                p,
                p,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                n,
                two_shot.segment(n, w),
                self._timeout_ns,
                self._debug_delay[1],
                two_shot.blocks(n, w),
                stream,
            )

    def _kernel_set(self, dtype: torch.dtype, delay_phase: int) -> _Kernels:
        vec = VEC_BYTES // dtype.itemsize
        args = (self.world_size, dtype)
        tail = (self._bounded, delay_phase, self._index)
        return _Kernels(
            one_shot=one_shot.kernel(*args, vec, *tail),
            one_shot_scalar=one_shot.kernel(*args, 1, *tail),
            two_shot=two_shot.kernel(*args, vec, *tail),
        )

    def _invalid(self, tensor: torch.Tensor) -> Exception:
        if tensor.device != self.device:
            return ValueError(
                f"all_reduce: the tensor is on {tensor.device}, but the "
                f"communicator uses {self.device}"
            )
        if tensor.dtype not in CUTE_DTYPES:
            return TypeError(
                f"all_reduce: dtype {tensor.dtype} is not supported; use one of "
                f"{sorted(str(d) for d in CUTE_DTYPES)}"
            )
        return ValueError("all_reduce: the tensor must be contiguous")
