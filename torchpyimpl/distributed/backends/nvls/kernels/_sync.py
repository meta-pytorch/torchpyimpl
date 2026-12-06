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

from torchpyimpl.distributed.backends.nvls._buffers import MAX_BLOCKS
from torchpyimpl.distributed.backends.nvls.kernels._launch import Launcher


_GMEM = cute.AddressSpace.gmem

_MC_ST_RELEASE = "multimem.st.release.sys.global.f32 [$0], $1;"


@cute.jit
def mc_st_release(addr: Int64, value: Int32) -> None:
    ptr = cute.make_ptr(Int32, addr, _GMEM)
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value(), value.ir_value()],
        _MC_ST_RELEASE,
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
    )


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
    _barrier(world_size, device)(
        stream, counters, mc_pad, pad, abort_flag, rank, timeout_ns
    )
