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

from torchpyimpl.distributed.backends.nvls._buffers import (
    BARRIER_ROWS,
    MAX_BLOCKS,
    Workspace,
)
from torchpyimpl.distributed.backends.nvls.kernels._launch import Launcher
from torchpyimpl.distributed.backends.nvls.kernels._ptx import (
    add_v4,
    DTYPES,
    GMEM,
    ld_v4,
    mc_st_v4,
    pack_v4,
    st_v4,
    unpack_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.nvls.kernels._sync import (
    deadline_after,
    mc_st_release,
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
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    launch(
        stream, inp, out, ws.ll, ws.mc_ll, ll_slot_bytes(ws, world_size),
        ws.pad, ws.mc_pad, ws.counters.data_ptr(), ws.abort_flag.data_ptr(), rank,
        n_vec, per_block, timeout_ns, out_stride, blocks,
    )  # fmt: skip


def ll_slot_bytes(ws: Workspace, world_size: int) -> int:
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
    launch = _ll(world_size, 0, True, device)
    _launch(launch, inp, out, nbytes, nbytes, ws, rank, world_size, stream, timeout_ns)
