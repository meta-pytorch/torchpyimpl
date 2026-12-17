# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm

from torchpyimpl.distributed.backends.pyccl._buffers import MAX_BLOCKS
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import mc_st_release


_GMEM = cutlass.AddressSpace.gmem


@cute.jit
def block_barrier(
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
) -> Int32:
    """Synchronize one block with the same block on each other rank.

    All threads of the block call this function. Thread 0 does the work:

    1. It increments the epoch counter of the block in ``counters``.
    2. It writes the epoch to slot ``rank`` of the row of the block, in the
       pad of every rank, with one multicast store (release).
    3. It waits with wait_row until each slot of the row in its own pad has
       the epoch.

    Block ``b`` waits only for block ``b`` of the peers. Thus each launch must
    use the same grid on every rank. The barrier signals the peers before it
    reads the abort flag.

    Args:
        counters: device address of the per-block epoch counters. The
            per-block status words follow them, at offset MAX_BLOCKS.
        mc_pad: multicast address of the pad of the group.
        pad: address of the pad of this rank: rows of ``world_size`` 32-bit
            flags, one row for each block.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        deadline: global timer value in ns after which the kernel traps, or
            0 for no deadline.
        world_size: number of ranks in the group.

    Returns:
        1 if the abort flag was set during the wait, else 0. All threads of
        the block get the same value.
    """
    cute.arch.sync_threads()
    tidx, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    status = cute.make_ptr(Int32, counters, _GMEM) + (Int32(MAX_BLOCKS) + block)
    if tidx == 0:
        counter = cute.make_ptr(Int32, counters, _GMEM) + block
        epoch = cute.arch.load(counter.llvm_ptr, Int32) + Int32(1)
        cute.arch.store(counter.llvm_ptr, epoch)
        row = block * Int32(world_size)
        mc_st_release(mc_pad + Int64(row + rank) * Int64(4), epoch)
        row_addr = pad + Int64(row) * Int64(4)
        aborted = wait_row(row_addr, epoch, abort_flag, deadline, world_size)
        cute.arch.store(status.llvm_ptr, aborted)
    cute.arch.sync_threads()
    return cute.arch.load(status.llvm_ptr, Int32)


@cute.jit
def wait_row(
    row: Int64,
    epoch: Int32,
    abort_flag: Int64,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
) -> Int32:
    """Wait until each of the ``world_size`` flags at ``row`` reaches ``epoch``.

    One thread calls this function. It reads the flags of the peers one after
    another with acquire loads at system scope. A flag counts as reached when
    ``flag - epoch >= 0``, so the epochs can wrap around. Every 256 polls the
    thread reads the abort flag, because a read of host memory is slow. After
    ``deadline`` (if not 0) the thread traps.

    Returns:
        1 if the abort flag was set during the wait, else 0.
    """
    flag = cute.make_ptr(Int32, abort_flag, _GMEM)
    aborted = Int32(0)
    for peer in cutlass.range_constexpr(world_size):
        slot = cute.make_ptr(Int32, row, _GMEM) + Int32(peer)
        seen = cute.arch.load(slot.llvm_ptr, Int32, sem="acquire", scope="sys")
        spins = Int32(0)
        while (seen - epoch < Int32(0)) & (aborted == Int32(0)):
            spins = spins + Int32(1)
            if spins & Int32(255) == Int32(0):
                aborted = cute.arch.load(
                    flag.llvm_ptr, Int32, sem="relaxed", scope="sys"
                )
                if deadline > Int64(0) and cute.arch.globaltimer() > deadline:
                    llvm.intr_trap()
            seen = cute.arch.load(slot.llvm_ptr, Int32, sem="acquire", scope="sys")
    return aborted


@cute.jit
def deadline_after(timeout_ns: Int64) -> Int64:
    """Return the global timer value ``timeout_ns`` from now, or 0 if 0."""
    deadline = Int64(0)
    if timeout_ns > Int64(0):
        deadline = cute.arch.globaltimer() + timeout_ns
    return deadline


@cute.kernel
def _barrier_kernel(
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
) -> None:
    """Barrier of all ranks of the group: one block of 32 threads.

    The kernel runs block_barrier one time. The arguments are those of
    block_barrier, with ``timeout_ns`` in place of the deadline.
    """
    deadline = deadline_after(timeout_ns)
    block_barrier(counters, mc_pad, pad, abort_flag, rank, deadline, world_size)


@cute.jit
def _launch_barrier(
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _barrier_kernel(
        counters, mc_pad, pad, abort_flag, rank, timeout_ns, world_size
    ).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


@functools.cache
def _barrier(world_size: int, device: int) -> Launcher:
    types = (Int64, Int64, Int64, Int64, Int32, Int64)
    return Launcher(_launch_barrier, types, world_size)


def barrier(
    counters: int,
    mc_pad: int,
    pad: int,
    abort_flag: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the barrier kernel on ``stream``. All ranks of the group must call it.

    The kernel uses the counters and the pad of the workspace of the group. It
    needs a group whose GPUs are in one NVLink domain with multicast (NVLS).
    """
    _barrier(world_size, device)(
        stream, counters, mc_pad, pad, abort_flag, rank, timeout_ns
    )
