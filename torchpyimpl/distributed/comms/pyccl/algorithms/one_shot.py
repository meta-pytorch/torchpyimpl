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
from cutlass import Float32, Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    compile_stream,
    CUTE_DTYPES,
    raw_stream,
    THREADS,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_barrier,
    peer_base,
    spin_ns,
)


MAX_BLOCKS: int = 32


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

        if cutlass.const_expr(delay_phase == 0):
            spin_ns(delay_ns)
        for v in cutlass.range(start, n_vec, stride):
            vec_tensor(mine, v, dtype, vec).store(vec_tensor(src, v, dtype, vec).load())

        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)

        if cutlass.const_expr(delay_phase == 1):
            spin_ns(delay_ns)
        for v in cutlass.range(start, n_vec, stride):
            acc = vec_tensor(peers[0], v, dtype, vec).load().to(Float32)
            for r in cutlass.range_constexpr(1, world_size):
                acc = acc + vec_tensor(peers[r], v, dtype, vec).load().to(Float32)
            vec_tensor(dst, v, dtype, vec).store(acc.to(dtype))

        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)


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


def blocks(n_vec: int) -> int:
    return max(1, min(MAX_BLOCKS, -(-n_vec // THREADS)))


@cache
def kernel(
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    bounded: bool,
    delay_phase: int,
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
                Int64(0),
                Int64(0),
                Int32(0),
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                bounded,
                delay_phase,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, WARMUP, 0, 0, 1, raw_stream()),
        )
