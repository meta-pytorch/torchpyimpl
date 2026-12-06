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

from torchpyimpl.distributed.backends.nvls._buffers import MAX_BLOCKS, Workspace
from torchpyimpl.distributed.backends.nvls.kernels._launch import Launcher
from torchpyimpl.distributed.backends.nvls.kernels._ptx import (
    DTYPES,
    ld_v4,
    mc_ld_reduce_v4,
    mc_st_v4,
    st_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.nvls.kernels._sync import (
    block_barrier,
    deadline_after,
)


if TYPE_CHECKING:
    import torch


_THREADS = 512


@cute.jit
def _copy(dst: Int64, src: Int64, start: Int32, end: Int32) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    i = start + tidx
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        st_v4(dst + offset, ld_v4(src + offset))
        i = i + Int32(_THREADS)


@cute.jit
def _part(
    s: Int32, per_rank: Int32, per_block: Int32, n_vec: Int32
) -> tuple[Int32, Int32]:
    bidx, _, _ = cute.arch.block_idx()
    start = s * per_rank + bidx * per_block
    end = start + per_block
    if end > (s + Int32(1)) * per_rank:
        end = (s + Int32(1)) * per_rank
    if end > n_vec:
        end = n_vec
    return start, end


@cute.kernel
def _two_shot_kernel(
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
    per_rank: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
) -> None:
    deadline = deadline_after(timeout_ns)
    for s in cutlass.range_constexpr(world_size):
        start, end = _part(Int32(s), per_rank, per_block, n_vec)
        _copy(data, inp, start, end)
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        start, end = _part(rank, per_rank, per_block, n_vec)
        i = start + cute.arch.thread_idx()[0]
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            mc_st_v4(mc_data + offset, mc_ld_reduce_v4(mc_data + offset, kind))
            i = i + Int32(_THREADS)
        aborted = block_barrier(
            counters, mc_pad, pad, abort_flag, rank, deadline, world_size
        )
        if aborted == Int32(0):
            for s in cutlass.range_constexpr(world_size):
                start, end = _part(Int32(s), per_rank, per_block, n_vec)
                _copy(out, data, start, end)


@cute.jit
def _launch_two_shot(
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
    per_rank: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _two_shot_kernel(
        inp, out, data, mc_data, counters, mc_pad, pad, abort_flag, rank, n_vec,
        per_rank, per_block, timeout_ns, world_size, kind,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _two_shot(world_size: int, kind: int, device: int) -> Launcher:
    types = (Int64,) * 8 + (Int32, Int32, Int32, Int32, Int64, Int32)
    return Launcher(_launch_two_shot, types, world_size, kind)


def two_shot_all_reduce(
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
    launch = _two_shot(world_size, DTYPES[dtype], device)
    chunk = ws.nbytes // VEC_BYTES * VEC_BYTES
    for offset in range(0, nbytes, chunk):
        n_vec = min(chunk, nbytes - offset) // VEC_BYTES
        per_rank = -(-n_vec // world_size)
        blocks = min(MAX_BLOCKS, -(-per_rank // _THREADS))
        per_block = -(-per_rank // blocks)
        launch(
            stream, inp + offset, out + offset, ws.data, ws.mc_data,
            ws.counters.data_ptr(), ws.mc_pad, ws.pad, ws.abort_flag.data_ptr(),
            rank, n_vec, per_rank, per_block, timeout_ns, blocks,
        )  # fmt: skip
