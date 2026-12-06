# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from functools import cache
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver
from cutlass import Float32, Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_barrier,
    GMEM,
    peer_base,
    spin_ns,
)


THREADS: int = 512
MAX_BLOCKS: int = 32
PHASES: int = 2
VEC_BYTES: int = 16
NO_DELAY: tuple[int, int] = (-1, 0)

CUTE_DTYPES: dict[torch.dtype, type[cutlass.Numeric]] = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}


@cute.jit
def _vec(
    base: Int64, index: Any, dtype: cutlass.Constexpr, vec: cutlass.Constexpr[int]
) -> cute.Tensor:
    nbytes = vec * dtype.width // 8
    ptr = cute.make_ptr(dtype, base + Int64(index) * nbytes, GMEM, assumed_align=nbytes)
    return cute.make_tensor(ptr, cute.make_layout(vec))


@cute.kernel
def _pyccl_one_shot_all_reduce_kernel(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    delay_phase: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    bdim, _, _ = cute.arch.block_dim()
    gdim, _, _ = cute.arch.grid_dim()
    deadline = cute.arch.globaltimer() + timeout_ns
    start = bidx * bdim + tidx
    stride = gdim * bdim
    peers = [peer_base(scratch_table, r) for r in range(world_size)]
    mine = peer_base(scratch_table, rank)

    if cutlass.const_expr(delay_phase == 0):
        spin_ns(delay_ns)
    for v in cutlass.range(start, n_vec, stride):
        _vec(mine, v, dtype, vec).store(_vec(src, v, dtype, vec).load())

    block_barrier(flag_table, rank, 0, deadline, world_size, MAX_BLOCKS, bounded)

    if cutlass.const_expr(delay_phase == 1):
        spin_ns(delay_ns)
    for v in cutlass.range(start, n_vec, stride):
        acc = _vec(peers[0], v, dtype, vec).load().to(Float32)
        for r in cutlass.range_constexpr(1, world_size):
            acc = acc + _vec(peers[r], v, dtype, vec).load().to(Float32)
        _vec(dst, v, dtype, vec).store(acc.to(dtype))

    block_barrier(flag_table, rank, 1, deadline, world_size, MAX_BLOCKS, bounded)


@cute.jit
def _launch(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    timeout_ns: Int64,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    delay_phase: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_one_shot_all_reduce_kernel(
        src,
        dst,
        scratch_table,
        flag_table,
        rank,
        n_vec,
        timeout_ns,
        delay_ns,
        world_size,
        dtype,
        vec,
        bounded,
        delay_phase,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def _stream() -> cuda_driver.CUstream:
    return cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)


def precompile(
    world_size: int, dtype: torch.dtype, device: int, bounded: bool = True
) -> None:
    for vec in (1, VEC_BYTES // dtype.itemsize):
        _compiled(world_size, dtype, vec, bounded, NO_DELAY[0], device)


@cache
def _compiled(
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    bounded: bool,
    delay_phase: int,
    device: int,
) -> Callable[..., None]:
    return compile_and_load(
        _launch,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int32(0),
        Int32(0),
        Int64(0),
        Int64(0),
        Int32(0),
        world_size,
        CUTE_DTYPES[dtype],
        vec,
        bounded,
        delay_phase,
        _stream(),
    )


def one_shot_all_reduce(
    src: torch.Tensor,
    dst: torch.Tensor,
    scratch_table: torch.Tensor,
    flag_table: torch.Tensor,
    rank: int,
    world_size: int,
    vec: int,
    timeout_ms: int,
    delay: tuple[int, int] = NO_DELAY,
) -> None:
    n_vec = src.numel() // vec
    blocks = max(1, min(MAX_BLOCKS, -(-n_vec // THREADS)))
    delay_phase, delay_ns = delay
    fn = _compiled(
        world_size, src.dtype, vec, timeout_ms > 0, delay_phase, src.device.index
    )
    fn(
        Int64(src.data_ptr()),
        Int64(dst.data_ptr()),
        Int64(scratch_table.data_ptr()),
        Int64(flag_table.data_ptr()),
        Int32(rank),
        Int32(n_vec),
        Int64(timeout_ms * 1_000_000),
        Int64(delay_ns),
        Int32(blocks),
        _stream(),
    )
