# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.backends.pyccl._buffers import (
    BARRIER_ROWS,
    MAX_BLOCKS,
    Workspace,
)
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    add_v4,
    DTYPES,
    GMEM,
    ld_v4,
    mc_st_release,
    mc_st_v4,
    pack_v4,
    st_v4,
    unpack_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import (
    deadline_after,
    wait_row,
)


if TYPE_CHECKING:
    import torch


_THREADS = 512


@cute.kernel
def _ll_kernel(
    inp: Int64,
    out: Int64,
    bufs: Int64,
    mc_bufs: Int64,
    slot_bytes: Int64,
    pad: Int64,
    mc_pad: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    out_stride: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
    gather: cutlass.Constexpr[bool],
) -> None:
    """LL all-reduce or all-gather: one flag round, with two buffers.

    Algorithm:
        1. Thread 0 increments the LL epoch of the block. The parity of the
           epoch selects one of the two LL buffers. Thread 0 also writes the
           epoch to the slots of blocks ``b + grid``, ``b + 2 * grid``, ...,
           so that a later launch with more blocks starts from the same
           epoch.
        2. Each thread copies its vectors of ``inp`` to slot ``rank`` of the
           selected buffer on every rank, with multicast stores.
        3. Thread 0 writes the epoch to the flag row of the block on every
           rank (release) and waits for the flags of all peers (wait_row).
        4. Each thread reads its vectors from the slots of all ranks in the
           local buffer. For an all-reduce (``gather`` false), it adds them
           in float32 in rank order and stores the sum to ``out``. All ranks
           add in the same order, so all ranks get the same result. For an
           all-gather (``gather`` true), it copies the vector from the slot
           of rank ``r`` to the same offset in ``out + r * out_stride``.
        The kernel has no second barrier. The next op uses the other buffer,
        and a rank can start the op after the next only when all peers have
        ended this op. After an abort, the kernel does not do step 4. The
        kernel writes to the peers before it reads the abort flag.

    Tiling:
        The data is ``n_vec`` vectors of 16 bytes. The grid has up to
        MAX_BLOCKS blocks of 512 threads. Block ``b`` owns the vectors
        ``[b * per_block, (b + 1) * per_block)`` and uses flag row
        ``BARRIER_ROWS + b``. Each thread takes every 512th vector of its
        block.

    Args:
        inp, out: addresses of the input and the output, 16-byte aligned.
        bufs, mc_bufs: local and multicast addresses of the LL region: two
            buffers of ``world_size`` slots.
        slot_bytes: bytes of one slot.
        pad, mc_pad: local and multicast addresses of the pad.
        counters: device address of the counters. The status words start at
            MAX_BLOCKS, and the LL epochs start at 2 * MAX_BLOCKS.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        n_vec: number of 16-byte vectors of each rank.
        per_block: number of vectors of each block.
        timeout_ns: time in ns after which the kernel traps, or 0.
        out_stride: bytes between the parts of the ranks in ``out``, for an
            all-gather. 0 for an all-reduce.
        world_size: number of ranks in the group.
        kind: data type: 0 float32, 1 bfloat16, 2 float16.
        gather: true for an all-gather, false for an all-reduce.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        Small messages, up to one slot (ll_slot_bytes) for each rank. Each op
        has only one flag round, so this kernel has the lowest latency.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    status = cute.make_ptr(Int32, counters, GMEM) + (Int32(MAX_BLOCKS) + bidx)
    if tidx == 0:
        blocks, _, _ = cute.arch.grid_dim()
        epochs = cute.make_ptr(Int32, counters, GMEM) + Int32(2 * MAX_BLOCKS)
        epoch = cute.arch.load((epochs + bidx).llvm_ptr, Int32) + Int32(1)
        j = bidx
        while j < Int32(MAX_BLOCKS):
            cute.arch.store((epochs + j).llvm_ptr, epoch)
            j = j + blocks
        cute.arch.store(status.llvm_ptr, epoch)
    cute.arch.sync_threads()
    epoch = cute.arch.load(status.llvm_ptr, Int32)
    buf = Int64(epoch & Int32(1)) * Int64(world_size) * slot_bytes
    start = bidx * per_block
    end = start + per_block
    if end > n_vec:
        end = n_vec
    mine = mc_bufs + buf + Int64(rank) * slot_bytes
    i = start + tidx
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        mc_st_v4(mine + offset, ld_v4(inp + offset))
        i = i + Int32(_THREADS)
    cute.arch.sync_threads()
    row = Int64((Int32(BARRIER_ROWS) + bidx) * world_size)
    if tidx == 0:
        mc_st_release(mc_pad + (row + Int64(rank)) * Int64(4), epoch)
        aborted = wait_row(
            pad + row * Int64(4), epoch, abort_flag, deadline, world_size
        )
        cute.arch.store(status.llvm_ptr, aborted)
    cute.arch.sync_threads()
    if cute.arch.load(status.llvm_ptr, Int32) == Int32(0):
        i = start + tidx
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            slot = bufs + buf + offset
            if cutlass.const_expr(gather):
                for peer in cutlass.range_constexpr(world_size):
                    peer_out = out + Int64(peer) * out_stride + offset
                    st_v4(peer_out, ld_v4(slot + Int64(peer) * slot_bytes))
            else:
                acc = unpack_v4(ld_v4(slot), kind)
                for peer in cutlass.range_constexpr(1, world_size):
                    peer_slot = slot + Int64(peer) * slot_bytes
                    acc = add_v4(acc, ld_v4(peer_slot), kind)
                st_v4(out + offset, pack_v4(acc, kind))
            i = i + Int32(_THREADS)


@cute.jit
def _launch_ll(
    inp: Int64,
    out: Int64,
    bufs: Int64,
    mc_bufs: Int64,
    slot_bytes: Int64,
    pad: Int64,
    mc_pad: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    out_stride: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
    gather: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _ll_kernel(
        inp, out, bufs, mc_bufs, slot_bytes, pad, mc_pad, counters, abort_flag,
        rank, n_vec, per_block, timeout_ns, out_stride, world_size, kind, gather,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _ll(world_size: int, kind: int, gather: bool, device: int) -> Launcher:
    types = (Int64,) * 9 + (Int32, Int32, Int32, Int64, Int64, Int32)
    return Launcher(_launch_ll, types, world_size, kind, gather)


def _launch(
    launch: Launcher,
    inp: int,
    out: int,
    nbytes: int,
    out_stride: int,
    ws: Workspace,
    rank: int,
    world_size: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Compute the tiling, then launch one LL kernel on ``nbytes`` of each rank."""
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    launch(
        stream, inp, out, ws.ll, ws.mc_ll, ll_slot_bytes(ws, world_size),
        ws.pad, ws.mc_pad, ws.counters.data_ptr(), ws.abort_flag.data_ptr(), rank,
        n_vec, per_block, timeout_ns, out_stride, blocks,
    )  # fmt: skip


def ll_slot_bytes(ws: Workspace, world_size: int) -> int:
    """Return the bytes of one LL slot: half the LL region for each rank."""
    return ws.nbytes // (2 * world_size) // VEC_BYTES * VEC_BYTES


def ll_all_reduce(
    inp: int,
    out: int,
    nbytes: int,
    dtype: torch.dtype,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the LL kernel for an all-reduce of ``nbytes`` at ``inp``.

    ``nbytes`` must be a multiple of 16 and at most ll_slot_bytes. All ranks of
    the group must call it with the same ``nbytes``.
    """
    launch = _ll(world_size, DTYPES[dtype], False, device)
    _launch(launch, inp, out, nbytes, 0, ws, rank, world_size, stream, timeout_ns)


def ll_all_gather(
    inp: int,
    out: int,
    nbytes: int,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the LL kernel for an all-gather of ``nbytes`` from each rank.

    ``out`` gets the part of rank ``r`` at ``out + r * nbytes``. ``nbytes`` must
    be a multiple of 16 and at most ll_slot_bytes.
    """
    launch = _ll(world_size, 0, True, device)
    _launch(launch, inp, out, nbytes, nbytes, ws, rank, world_size, stream, timeout_ns)
