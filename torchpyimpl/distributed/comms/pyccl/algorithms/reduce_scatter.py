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
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Float64, Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    acc_type,
    compile_stream,
    CUTE_DTYPES,
    debug_delay,
    finish,
    raw_stream,
    reduce_vectors,
    THREADS,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_barrier,
    FLAG_BLOCKS,
    peer_base,
)


SMALL_LAUNCH_BLOCKS: int = 128
LARGE_LAUNCH_VECTORS: int = (64 << 20) // 16


@cute.kernel
def _pyccl_reduce_scatter_kernel(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    src_stride: Int32,
    slot: Int32,
    scale: Float64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gdim, _, _ = cute.arch.grid_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        start = bidx * bdim + tidx
        stride = gdim * bdim
        peers = [peer_base(scratch_table, r) for r in range(world_size)]
        mine = peer_base(scratch_table, rank)
        acc_t = acc_type(dtype)

        debug_delay(0, delay_phase, delay_ns, debug)
        for q in cutlass.range_constexpr(world_size):
            if (root < Int32(0)) | (root == Int32(q)):
                for i in cutlass.range(start, n_vec, stride):
                    vec_tensor(peers[q], rank * slot + i, dtype, vec).store(
                        vec_tensor(src, q * src_stride + i, dtype, vec).load()
                    )

        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)

        debug_delay(1, delay_phase, delay_ns, debug)
        if (root < Int32(0)) | (root == rank):
            for i in cutlass.range(start, n_vec, stride):
                acc = reduce_vectors(
                    [
                        vec_tensor(mine, r * slot + i, dtype, vec)
                        for r in range(world_size)
                    ],
                    acc_t,
                    op,
                )
                out = finish(acc, scale, acc_t, out_dtype, op, world_size)
                vec_tensor(dst, i, out_dtype, vec).store(out)

        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)


@cute.jit
def _launch(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    src_stride: Int32,
    slot: Int32,
    scale: Float64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_reduce_scatter_kernel(
        src,
        dst,
        scratch_table,
        flag_table,
        rank,
        root,
        n_vec,
        src_stride,
        slot,
        scale,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        dtype,
        vec,
        op,
        out_dtype,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def blocks(n_vec: int, sources: int = 1) -> int:
    large = n_vec * sources >= LARGE_LAUNCH_VECTORS
    cap = FLAG_BLOCKS if large else SMALL_LAUNCH_BLOCKS
    return max(1, min(cap, -(-n_vec // THREADS)))


@cache
def kernel(
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
    out_dtype: torch.dtype,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                Int64(0),
                Int64(0),
                Int64(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Float64(0),
                Int64(0),
                Int32(0),
                Int64(0),
                Int32(0),
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                CUTE_DTYPES[out_dtype],
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, -1, WARMUP, 0, 0, 1.0, 0, 0, 0, 1, raw_stream()),
        )
