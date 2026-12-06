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
from cutlass.utils.distributed import (
    multimem_ld_reduce_4xf32,
    multimem_ld_reduce_8xbf16,
    multimem_ld_reduce_8xf16,
)

from torchpyimpl.distributed.backends.nvls._buffers import MAX_BLOCKS, Workspace
from torchpyimpl.distributed.backends.nvls.kernels._launch import Launcher
from torchpyimpl.distributed.backends.nvls.kernels._ptx import (
    DTYPES,
    ld_v4,
    st_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.nvls.kernels._sync import (
    block_barrier,
    deadline_after,
)


if TYPE_CHECKING:
    import torch


_GMEM = cute.AddressSpace.gmem
_THREADS = 512


@cute.jit
def _ld_reduce_v4(
    addr: Int64, kind: cutlass.Constexpr[int]
) -> tuple[Int32, Int32, Int32, Int32]:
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
        st_v4(data + offset, ld_v4(inp + offset))
        i = i + Int32(_THREADS)
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        i = start + tidx
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            st_v4(out + offset, list(_ld_reduce_v4(mc_data + offset, kind)))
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
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    _one_shot(world_size, DTYPES[dtype], device)(
        stream, inp, out, ws.data, ws.mc_data, ws.counters.data_ptr(), ws.mc_pad,
        ws.pad, ws.abort_flag.data_ptr(), rank, n_vec, per_block, timeout_ns, blocks,
    )  # fmt: skip
