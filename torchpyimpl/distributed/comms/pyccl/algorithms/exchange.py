# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import enum
from functools import cache
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    compile_stream,
    COPY_UNITS,
    debug_delay,
    LARGE_LAUNCH_VECTORS,
    launch_blocks,
    raw_stream,
    THREADS,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_barrier,
    enter,
    leave_if,
    notify_peer,
    peer_base,
    wait_peer,
)


class Pattern(enum.IntEnum):
    ALL_GATHER = 0
    ALL_TO_ALL = 1
    BROADCAST = 2
    GATHER = 3
    SCATTER = 4


_FROM_ROOT = (Pattern.BROADCAST, Pattern.SCATTER)
_TO_ALL = (Pattern.ALL_GATHER, Pattern.BROADCAST)
_PIECES = (Pattern.ALL_TO_ALL, Pattern.SCATTER)
LARGE_STEPS: int = 2
RESIDENT_BLOCKS: int = 4


@cute.jit
def _sends(rank: Int32, root: Int32, pattern: cutlass.Constexpr[int]) -> Any:
    if cutlass.const_expr(pattern in _FROM_ROOT):
        return rank == root
    return True


@cute.jit
def _receives(rank: Int32, root: Int32, pattern: cutlass.Constexpr[int]) -> Any:
    if cutlass.const_expr(pattern == Pattern.GATHER):
        return rank == root
    return True


@cute.jit
def _from(p: Any, root: Int32, pattern: cutlass.Constexpr[int]) -> Any:
    if cutlass.const_expr(pattern in _FROM_ROOT):
        return root == Int32(p)
    return True


@cute.jit
def _link(src: Any, dst: Any, root: Int32, pattern: cutlass.Constexpr[int]) -> Any:
    if cutlass.const_expr(pattern in _FROM_ROOT):
        return Int32(src) == root
    if cutlass.const_expr(pattern == Pattern.GATHER):
        return Int32(dst) == root
    return True


@cute.kernel
def _pyccl_exchange_kernel(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    src_stride: Int32,
    dst_stride: Int32,
    slot: Int32,
    step: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    pattern: cutlass.Constexpr[int],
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
        peers = [peer_base(scratch_table, r) for r in range(world_size)]
        mine = peer_base(scratch_table, rank)

        nbytes = vec * dtype.width // 8
        own_src = src + Int64(rank * src_stride) * Int64(nbytes)
        own_dst = dst + Int64(rank * dst_stride) * Int64(nbytes)
        copy_own = own_src != own_dst
        target = peer_base(scratch_table, root) + Int64(rank * slot) * Int64(nbytes)
        if root == rank:
            target = own_dst

        for lo in cutlass.range(0, n_vec, step):
            hi = lo + step
            if hi > n_vec:
                hi = n_vec
            first = lo + start
            debug_delay(0, delay_phase, delay_ns, debug)
            if cutlass.const_expr(pattern == Pattern.GATHER):
                if root != rank or copy_own:
                    for i in cutlass.range(first, hi, stride):
                        vec_tensor(target, i, dtype, vec).store(
                            vec_tensor(src, i, dtype, vec).load()
                        )
            elif cutlass.const_expr(pattern in _TO_ALL):
                if _sends(rank, root, pattern):
                    for i in cutlass.range(first, hi, stride):
                        for q in cutlass.range_constexpr(world_size):
                            if Int32(q) != rank:
                                vec_tensor(peers[q], rank * slot + i, dtype, vec).store(
                                    vec_tensor(src, i, dtype, vec).load()
                                )
                            if Int32(q) == rank and copy_own:
                                vec_tensor(own_dst, i, dtype, vec).store(
                                    vec_tensor(src, i, dtype, vec).load()
                                )
            elif _sends(rank, root, pattern):
                for q in cutlass.range_constexpr(world_size):
                    if Int32(q) != rank:
                        for i in cutlass.range(first, hi, stride):
                            vec_tensor(peers[q], rank * slot + i, dtype, vec).store(
                                vec_tensor(src, q * src_stride + i, dtype, vec).load()
                            )

            cute.arch.sync_threads()
            if tidx < world_size and tidx != rank:
                if _link(rank, tidx, root, pattern):
                    notify_peer(flag_table, tidx, 0, rank, world_size)

            if cutlass.const_expr(pattern in _PIECES):
                if _sends(rank, root, pattern):
                    if copy_own:
                        for i in cutlass.range(first, hi, stride):
                            vec_tensor(own_dst, i, dtype, vec).store(
                                vec_tensor(own_src, i, dtype, vec).load()
                            )

            stop = Int32(0)
            if tidx < world_size and tidx != rank:
                if _link(tidx, rank, root, pattern):
                    stop = wait_peer(
                        flag_table, rank, 0, tidx, deadline, world_size, bounded
                    )
            leave_if(stop)

            debug_delay(1, delay_phase, delay_ns, debug)
            if _receives(rank, root, pattern):
                for p in cutlass.range_constexpr(world_size):
                    if _from(p, root, pattern):
                        if Int32(p) != rank:
                            for i in cutlass.range(first, hi, stride):
                                vec_tensor(dst, p * dst_stride + i, dtype, vec).store(
                                    vec_tensor(mine, p * slot + i, dtype, vec).load()
                                )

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
    dst_stride: Int32,
    slot: Int32,
    step: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    pattern: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    resident = 0
    if cutlass.const_expr(pattern == Pattern.ALL_GATHER):
        resident = RESIDENT_BLOCKS
    _pyccl_exchange_kernel(
        src,
        dst,
        scratch_table,
        flag_table,
        rank,
        root,
        n_vec,
        src_stride,
        dst_stride,
        slot,
        step,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        dtype,
        vec,
        pattern,
        bounded,
        debug,
    ).launch(
        grid=[blocks, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=resident,
    )


def steps(pattern: int, n_vec: int, sources: int) -> int:
    if pattern == Pattern.ALL_GATHER or n_vec * sources < LARGE_LAUNCH_VECTORS:
        return 1
    return LARGE_STEPS


def step(n_vec: int, blocks: int, steps: int) -> int:
    stride = blocks * THREADS
    rounds = max(1, -(-n_vec // stride))
    return -(-rounds // max(1, min(steps, rounds))) * stride


def blocks(n_vec: int, sources: int = 1, cap: int | None = None) -> int:
    if cap is not None:
        return max(1, min(cap, -(-n_vec // THREADS)))
    return launch_blocks(n_vec, n_vec * sources)


@cache
def kernel(
    world_size: int,
    unit: int,
    pattern: int,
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
                Int64(0),
                Int32(0),
                Int32(0),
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
                pattern,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, WARMUP, 0, 0, 0, 1, 0, 0, 0, 1, raw_stream()),
        )
