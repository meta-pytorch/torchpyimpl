# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64, Vector
from cutlass.cutlass_dsl import T
from cutlass.utils.distributed import (
    multimem_ld_reduce_4xf32,
    multimem_ld_reduce_8xbf16,
    multimem_ld_reduce_8xf16,
)

from torchpyimpl.distributed.backends.pyccl._buffers import MAX_BLOCKS, Workspace
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._sync import (
    block_barrier,
    deadline_after,
)


_GMEM = cutlass.AddressSpace.gmem
_THREADS = 512
VEC_BYTES = 16

DTYPES: dict[torch.dtype, int] = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


@cute.jit
def _ld_v4(addr: Int64) -> tuple[Int32, Int32, Int32, Int32]:
    """Load 16 bytes from ``addr`` as four 32-bit words."""
    ptr = cute.make_ptr(Int32, addr, _GMEM)
    a, b, c, d = cute.arch.load(ptr, T.vector(4, element_type=T.i32())).to_elements()
    return a, b, c, d


@cute.jit
def _st_v4(addr: Int64, a: Int32, b: Int32, c: Int32, d: Int32) -> None:
    """Store four 32-bit words to ``addr`` as one 16-byte store."""
    ptr = cute.make_ptr(Int32, addr, _GMEM)
    cute.arch.store(ptr, Vector.from_elements((a, b, c, d), Int32))


@cute.jit
def _ld_reduce_v4(
    addr: Int64, kind: cutlass.Constexpr[int]
) -> tuple[Int32, Int32, Int32, Int32]:
    """Load the sum over all ranks of 16 bytes at the multicast ``addr``.

    One multimem.ld_reduce reads the 16 bytes at the same offset on every rank
    and adds them in the NVLink switch. ``kind`` selects the data type: 0
    float32 (4 values), 1 bfloat16 or 2 float16 (8 values).
    """
    ptr = cute.make_ptr(Int32, addr, _GMEM)
    if cutlass.const_expr(kind == 0):
        a, b, c, d = multimem_ld_reduce_4xf32(ptr)
    elif cutlass.const_expr(kind == 1):
        a, b, c, d = multimem_ld_reduce_8xbf16(ptr)
    else:
        a, b, c, d = multimem_ld_reduce_8xf16(ptr)
    return Int32(a), Int32(b), Int32(c), Int32(d)


@cute.kernel
def _one_shot_kernel(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
) -> None:
    """One-shot all-reduce: each rank reduces the whole tensor.

    Algorithm:
        1. Each block copies its part of ``inp`` to the staging buffer of
           this rank (``data``).
        2. block_barrier: the staging buffers of all ranks have the data.
        3. For each 16-byte vector of the part, one multimem.ld_reduce on
           ``mc_data`` reads the sum over all ranks. The thread stores it to
           ``out``.
        4. block_barrier: no rank writes its staging buffer again before all
           peers read it.
        After an abort, the kernel does not do steps 3 and 4.

    Tiling:
        The data is ``n_vec`` vectors of 16 bytes. The grid has up to
        MAX_BLOCKS blocks of 512 threads. Block ``b`` owns the vectors
        ``[b * per_block, (b + 1) * per_block)``. Each thread takes every
        512th vector of that range. All ranks use the same grid, because
        block_barrier pairs block ``b`` of each rank.

    Args:
        inp, out: addresses of the input and the output, 16-byte aligned.
            They can be the same address.
        data, mc_data: local and multicast addresses of the staging buffer.
        counters, mc_pad, pad, abort_flag, rank: see block_barrier.
        n_vec: number of 16-byte vectors.
        per_block: number of vectors of each block.
        timeout_ns: time in ns after which the kernel traps, or 0.
        world_size: number of ranks in the group.
        kind: data type: 0 float32, 1 bfloat16, 2 float16.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        Small tensors that fit the staging buffer. Each GPU reads the data
        of all ranks, so the time increases quickly with the size.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    start = bidx * per_block
    end = start + per_block
    if end > n_vec:
        end = n_vec
    i = start + tidx
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        a, b, c, d = _ld_v4(inp + offset)
        _st_v4(data + offset, a, b, c, d)
        i = i + Int32(_THREADS)
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        i = start + tidx
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            a, b, c, d = _ld_reduce_v4(mc_data + offset, kind)
            _st_v4(out + offset, a, b, c, d)
            i = i + Int32(_THREADS)
        block_barrier(counters, mc_pad, pad, abort_flag, rank, deadline, world_size)


@cute.jit
def _launch_one_shot(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _one_shot_kernel(
        inp, out, data, mc_data, counters, mc_pad, pad, abort_flag, rank, n_vec,
        per_block, timeout_ns, world_size, kind,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _one_shot(world_size: int, kind: int, device: int) -> Launcher:
    types = (Int64,) * 8 + (Int32, Int32, Int32, Int64, Int32)
    return Launcher(_launch_one_shot, types, world_size, kind)


def one_shot_all_reduce(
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
    """Launch the one-shot kernel on ``stream`` for ``nbytes`` at ``inp``.

    ``nbytes`` must be a multiple of 16 and fit the staging buffer of ``ws``.
    All ranks of the group must call it with the same ``nbytes``.
    """
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    _one_shot(world_size, DTYPES[dtype], device)(
        stream, inp, out, ws.data, ws.mc_data, ws.counters.data_ptr(), ws.mc_pad,
        ws.pad, ws.abort_flag.data_ptr(), rank, n_vec, per_block, timeout_ns, blocks,
    )  # fmt: skip
