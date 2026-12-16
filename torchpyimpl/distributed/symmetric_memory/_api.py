# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import GroupName

from torchpyimpl.distributed.symmetric_memory import (
    _mempool,
    _multimem,
    _signal,
    _symm_mem,
)
from torchpyimpl.distributed.symmetric_memory._comm import get_group_info
from torchpyimpl.distributed.symmetric_memory._rdzv import rdzv_backend_key
from torchpyimpl.distributed.symmetric_memory._stream_order import group_stream_guard
from torchpyimpl.distributed.symmetric_memory._symm_mem import (
    barrier_state_offset,
    signal_pad_bytes,
    signal_pad_slots,
)


if TYPE_CHECKING:
    from torch._C._distributed_c10d import Backend


logger: logging.Logger = logging.getLogger(__name__)


def set_backend(name: str) -> None:
    _symm_mem.set_active_backend(name)


def set_signal_pad_size(size: int) -> None:
    _symm_mem.set_signal_pad_size(size)


def get_signal_pad_size() -> int:
    return _symm_mem.get_signal_pad_size()


def empty(
    *size: int,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    if len(size) == 1 and isinstance(size[0], (list, tuple)):
        size = tuple(size[0])

    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        raise ValueError(f"empty: symmetric memory needs a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())

    pool = _mempool.get_mem_pool(device)
    with torch.cuda.use_mem_pool(pool, device=device):
        t = torch.empty(*size, dtype=dtype, device=device)

    logger.debug(
        "empty: allocated %s %s from symm MemPool at 0x%x",
        tuple(t.shape),
        dtype,
        int(t.data_ptr()),
    )
    return t


def rendezvous(
    tensor: torch.Tensor,
    group: dist.ProcessGroup | str | None = None,
    rdzv_backend: Backend | None = None,
) -> _symm_mem.SymmMemHandle:
    ptr = int(tensor.data_ptr())
    allocator = _symm_mem.allocator_for(ptr)
    if rdzv_backend is not None and allocator.requires_nccl_comm:
        raise ValueError(
            "rendezvous: an allocation of the NCCL backend registers its window "
            "on the communicator of the group and takes no rdzv_backend"
        )
    if group is None:
        if rdzv_backend is None:
            raise ValueError("rendezvous needs a group, an rdzv_backend or both")
        return allocator.rendezvous(
            ptr,
            rdzv_backend_key(rdzv_backend),
            rdzv_backend.rank(),
            rdzv_backend.size(),
            tensor.device,
            rdzv_backend=rdzv_backend,
        )
    if isinstance(group, str):
        group = dist.distributed_c10d._resolve_process_group(GroupName(group))
    info = get_group_info(
        group, tensor.device, require_comm=allocator.requires_nccl_comm
    )
    if rdzv_backend is not None and (rdzv_backend.rank(), rdzv_backend.size()) != (
        info.rank,
        info.world_size,
    ):
        raise ValueError(
            f"rendezvous: rdzv_backend is rank {rdzv_backend.rank()} of "
            f"{rdzv_backend.size()}, but the group is rank {info.rank} of "
            f"{info.world_size}"
        )
    return allocator.rendezvous(
        ptr,
        info.comm_ptr,
        info.rank,
        info.world_size,
        tensor.device,
        group=group,
        timeout_ms=info.timeout_ms,
        rdzv_backend=rdzv_backend,
    )


def find_rendezvous(
    tensor: torch.Tensor, group: dist.ProcessGroup
) -> _symm_mem.SymmMemHandle | None:
    ptr = int(tensor.data_ptr())
    allocator, rec, _ = _symm_mem.find_owner(ptr)
    if rec is None:
        return None
    info = get_group_info(
        group, tensor.device, require_comm=allocator.requires_nccl_comm
    )
    peers = rec.per_comm.get(info.comm_ptr)
    if peers is None or not allocator.peers_alive(peers):
        return None
    return allocator.rendezvous(
        ptr,
        info.comm_ptr,
        info.rank,
        info.world_size,
        tensor.device,
        group=group,
        timeout_ms=info.timeout_ms,
    )


def _resolve_timeout(handle: _symm_mem.SymmMemHandle, timeout_ms: int | None) -> int:
    if timeout_ms is not None:
        if timeout_ms < 0:
            raise ValueError(f"timeout_ms must be >= 0 or None, got {timeout_ms}")
        return timeout_ms
    if handle.group_ref is None or handle.group_ref() is None:
        return 0
    return handle.group_timeout_ms


def free_pool(
    device: torch.device, group: dist.ProcessGroup | None = None
) -> _mempool.FreePoolStatus:
    return _mempool.free_pool(device, group)


def _check_peer(handle: _symm_mem.SymmMemHandle, peer_rank: int, what: str) -> None:
    if not 0 <= peer_rank < handle.world_size:
        raise ValueError(
            f"{what}: peer rank {peer_rank} out of range for world_size "
            f"{handle.world_size}"
        )
    if _symm_mem.get_cached_handle(handle.data_ptr, handle.comm_ptr) is not handle:
        raise RuntimeError(
            f"{what}: the handle is not valid; its allocation or peer mappings "
            "were freed. Call rendezvous again."
        )
    if handle.signal_pad_ptrs[peer_rank] == 0:
        raise RuntimeError(
            f"{what}: peer rank {peer_rank} is not in the NVLink (LSA) domain "
            "of this rank, so this rank has no pointer to its memory."
        )


def _allocation_bytes(handle: _symm_mem.SymmMemHandle) -> int:
    return handle.offset + handle.size


def _handle_device(handle: _symm_mem.SymmMemHandle) -> torch.device:
    return handle.signal_pad_ptrs_tensor.device


def get_buffer(
    handle: _symm_mem.SymmMemHandle,
    peer_rank: int,
    sizes: tuple[int, ...],
    dtype: torch.dtype,
    storage_offset: int = 0,
) -> torch.Tensor:
    _check_peer(handle, peer_rank, "get_buffer")
    return _peer_tensor(
        handle.buffer_ptrs[peer_rank],
        sizes,
        dtype,
        storage_offset * dtype.itemsize,
        _allocation_bytes(handle),
        _handle_device(handle),
        "get_buffer",
    )


def get_remote_tensor(
    handle: _symm_mem.SymmMemHandle,
    peer_rank: int,
    sizes: tuple[int, ...],
    dtype: torch.dtype,
) -> torch.Tensor:
    _check_peer(handle, peer_rank, "get_remote_tensor")
    return _peer_tensor(
        handle.buffer_ptrs[peer_rank],
        sizes,
        dtype,
        handle.offset,
        _allocation_bytes(handle),
        _handle_device(handle),
        "get_remote_tensor",
    )


def get_signal_pad(
    handle: _symm_mem.SymmMemHandle,
    peer_rank: int,
    sizes: tuple[int, ...] | list[int] = (),
    dtype: torch.dtype | None = None,
    storage_offset: int = 0,
) -> torch.Tensor:
    _check_peer(handle, peer_rank, "get_signal_pad")
    pad_size = signal_pad_bytes()
    if dtype is None:
        dtype = torch.uint32
    if not sizes:
        sizes = (pad_size // dtype.itemsize,)
    return _peer_tensor(
        handle.signal_pad_ptrs[peer_rank],
        sizes,
        dtype,
        storage_offset * dtype.itemsize,
        pad_size,
        _handle_device(handle),
        "get_signal_pad",
    )


def has_multicast_support(handle: _symm_mem.SymmMemHandle) -> bool:
    return handle.multicast_ptr != 0


def _check_signal_args(
    handle: _symm_mem.SymmMemHandle, peer_rank: int, channel: int, what: str
) -> None:
    if channel < 0:
        raise ValueError(f"{what}: channel must be non-negative, got {channel}")
    slots = signal_pad_slots()
    needed = (channel + 1) * handle.world_size
    if needed > slots:
        raise ValueError(
            f"{what}: channel {channel} needs {needed} uint32 signal-pad slots "
            f"for world_size {handle.world_size}, but the pad holds {slots} "
            f"({signal_pad_bytes()} bytes). Raise it with set_signal_pad_size() "
            "before the first allocation."
        )
    _check_peer(handle, peer_rank, what)


def barrier(
    handle: _symm_mem.SymmMemHandle, channel: int = 0, timeout_ms: int | None = None
) -> None:
    if handle.world_size <= 1:
        return
    _check_signal_args(handle, handle.rank, channel, "barrier")
    if 0 in handle.signal_pad_ptrs:
        raise RuntimeError(
            "barrier: the group has ranks outside the NVLink (LSA) domain of "
            "this rank. A barrier needs a pointer to the memory of each rank."
        )
    timeout = _resolve_timeout(handle, timeout_ms)
    with torch.cuda.device(_handle_device(handle)), group_stream_guard(handle):
        if handle.multicast_signal_pad_ptr:
            state = barrier_state_offset()
            _multimem.barrier(
                handle.multicast_signal_pad_ptr + state,
                handle.signal_pad_ptr + state,
                handle.world_size,
                channel,
                timeout,
            )
            return
        _signal.barrier(
            handle.signal_pad_ptrs_tensor,
            handle.rank,
            handle.world_size,
            channel,
            timeout,
        )


def put_signal(
    handle: _symm_mem.SymmMemHandle,
    dst_rank: int,
    channel: int = 0,
    timeout_ms: int | None = None,
) -> None:
    _check_signal_args(handle, dst_rank, channel, "put_signal")
    with torch.cuda.device(_handle_device(handle)), group_stream_guard(handle):
        _signal.put_signal(
            handle.signal_pad_ptrs_tensor,
            handle.rank,
            dst_rank,
            handle.world_size,
            channel,
            _resolve_timeout(handle, timeout_ms),
        )


def wait_signal(
    handle: _symm_mem.SymmMemHandle,
    src_rank: int,
    channel: int = 0,
    timeout_ms: int | None = None,
) -> None:
    _check_signal_args(handle, src_rank, channel, "wait_signal")
    with torch.cuda.device(_handle_device(handle)), group_stream_guard(handle):
        _signal.wait_signal(
            handle.signal_pad_ptrs_tensor,
            handle.rank,
            src_rank,
            handle.world_size,
            channel,
            _resolve_timeout(handle, timeout_ms),
        )


def _peer_tensor(
    base_ptr: int,
    sizes: tuple[int, ...] | list[int],
    dtype: torch.dtype,
    offset_bytes: int,
    region_size: int,
    device: torch.device,
    what: str,
) -> torch.Tensor:
    numel = 1
    for s in sizes:
        numel *= s
    tensor_bytes = numel * dtype.itemsize
    req_size = offset_bytes + tensor_bytes
    if offset_bytes < 0 or req_size > region_size:
        raise ValueError(
            f"{what}: requested bytes [{offset_bytes}, {req_size}) are outside "
            f"the allocated {region_size} bytes"
        )
    storage = torch._C._construct_storage_from_data_pointer(
        base_ptr + offset_bytes, device, tensor_bytes
    )
    out = torch.empty(0, dtype=dtype, device=device)
    stride = torch._prims_common.make_contiguous_strides_for(sizes)
    out.set_(storage, 0, sizes, stride)
    return out
