# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver
from cutlass import Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    compile_stream,
    COPY_UNITS,
    debug_delay,
    launch_blocks,
    raw_stream,
    THREADS,
    VEC_BYTES,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import block_barrier, enter


STAGED: int = 0
PULLED: int = 1
OWN: int = 2


@cute.kernel
def _pyccl_stage_kernel(
    src: Int64,
    dst: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    pieces: Int32,
    src_stride: Int32,
    dst_stride: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    phase: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gdim, _, _ = cute.arch.grid_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        enter(flag_table, world_size)
        start = bidx * bdim + tidx
        stride = gdim * bdim
        for p in cutlass.range(pieces):
            for i in cutlass.range(start, n_vec, stride):
                vec_tensor(dst, p * dst_stride + i, dtype, vec).store(
                    vec_tensor(src, p * src_stride + i, dtype, vec).load()
                )
        debug_delay(phase, delay_phase, delay_ns, debug)
        if cutlass.const_expr(phase != OWN):
            block_barrier(flag_table, rank, phase, deadline, world_size, bounded)


@cute.jit
def _launch(
    src: Int64,
    dst: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    pieces: Int32,
    src_stride: Int32,
    dst_stride: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    phase: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_stage_kernel(
        src,
        dst,
        flag_table,
        rank,
        n_vec,
        pieces,
        src_stride,
        dst_stride,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        dtype,
        vec,
        phase,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def blocks(nbytes: int) -> int:
    n_vec = -(-nbytes // VEC_BYTES)
    return launch_blocks(n_vec, n_vec)


def copy(dst: int, src: int, nbytes: int, stream: int) -> None:
    (err,) = cuda_driver.cuMemcpyDtoDAsync(
        dst, src, nbytes, cuda_driver.CUstream(stream)
    )
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"pyccl: cuMemcpyDtoDAsync failed: {err}")


@cache
def kernel(
    world_size: int,
    unit: int,
    phase: int,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    dtype, vec = COPY_UNITS[unit]
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                Int64(0),
                Int32(0),
                world_size,
                dtype,
                vec,
                phase,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, WARMUP, 0, 0, 0, 0, 0, 0, 1, raw_stream()),
        )
