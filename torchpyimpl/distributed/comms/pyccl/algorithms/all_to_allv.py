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
from cutlass import Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    compile_stream,
    COPY_UNITS,
    debug_delay,
    raw_stream,
    SMALL_LAUNCH_BLOCKS,
    THREADS,
    VEC_BYTES,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_notify,
    block_wait,
    enter,
    P2P_DONE,
    P2P_READY,
    peer_base,
)


MAX_PAIR_BLOCKS: int = SMALL_LAUNCH_BLOCKS
UNROLL: int = 8


@cute.jit
def _copy_as(
    dst: Int64,
    src: Int64,
    nbytes: Int32,
    first: Int32,
    stride: Int32,
    unit: cutlass.Constexpr[int],
) -> None:
    dtype, vec = COPY_UNITS[unit]
    per = VEC_BYTES // unit
    full = nbytes // Int32(VEC_BYTES)
    if cutlass.const_expr(per == 1):
        last = full - Int32(1)
        for i in cutlass.range(first, full, stride * UNROLL):
            values = []
            for u in cutlass.range_constexpr(UNROLL):
                j = cutlass.min(i + u * stride, last)
                values.append(vec_tensor(src, j, dtype, vec).load())
            for u in cutlass.range_constexpr(UNROLL):
                if i + u * stride < full:
                    vec_tensor(dst, i + u * stride, dtype, vec).store(values[u])
    else:
        lines = (nbytes + Int32(VEC_BYTES - 1)) // Int32(VEC_BYTES)
        for i in cutlass.range(first, lines, stride):
            if i < full:
                values = []
                for e in cutlass.range_constexpr(per):
                    values.append(vec_tensor(src, i * per + e, dtype, vec).load())
                for e in cutlass.range_constexpr(per):
                    vec_tensor(dst, i * per + e, dtype, vec).store(values[e])
            else:
                for e in cutlass.range_constexpr(per):
                    k = i * per + e
                    if k * unit < nbytes:
                        vec_tensor(dst, k, dtype, vec).store(
                            vec_tensor(src, k, dtype, vec).load()
                        )


@cute.jit
def _copy(dst: Int64, src: Int64, nbytes: Int32, first: Int32, stride: Int32) -> None:
    low = (dst | src | Int64(nbytes)) & Int64(VEC_BYTES - 1)
    if low == Int64(0):
        _copy_as(dst, src, nbytes, first, stride, 16)
    elif low & Int64(7) == Int64(0):
        _copy_as(dst, src, nbytes, first, stride, 8)
    elif low & Int64(3) == Int64(0):
        _copy_as(dst, src, nbytes, first, stride, 4)
    elif low & Int64(1) == Int64(0):
        _copy_as(dst, src, nbytes, first, stride, 2)
    else:
        _copy_as(dst, src, nbytes, first, stride, 1)


@cute.jit
def _table(
    values: tuple, dtype: cutlass.Constexpr, world_size: cutlass.Constexpr[int]
) -> cute.Tensor:
    table = cute.make_rmem_tensor(cute.make_layout(world_size), dtype)
    for q in cutlass.range_constexpr(world_size):
        table[q] = values[q]
    return table


@cute.kernel
def _pyccl_all_to_allv_kernel(
    send_ptr: tuple,
    send_bytes: tuple,
    send_blocks: tuple,
    recv_ptr: tuple,
    recv_bytes: tuple,
    recv_blocks: tuple,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    slot: Int32,
    own_first: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if rank >= Int32(0):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        enter(flag_table, world_size)
        sp = _table(send_ptr, Int64, world_size)
        sn = _table(send_bytes, Int32, world_size)
        sb = _table(send_blocks, Int32, world_size)
        rp = _table(recv_ptr, Int64, world_size)
        rn = _table(recv_bytes, Int32, world_size)
        rb = _table(recv_blocks, Int32, world_size)
        here = Int64(rank) * Int64(slot)

        if bidx >= own_first:
            first = (bidx - own_first) * THREADS + tidx
            _copy(rp[rank], sp[rank], sn[rank], first, sb[rank] * THREADS)
        else:
            first = bidx * THREADS + tidx
            debug_delay(0, delay_phase, delay_ns, debug)
            for d in cutlass.range(1, world_size):
                q = (rank + d) % Int32(world_size)
                if bidx < sb[q]:
                    target = peer_base(scratch_table, q) + here
                    _copy(target, sp[q], sn[q], first, sb[q] * THREADS)
                    block_notify(
                        flag_table, q, P2P_READY, rank, deadline, world_size, bounded
                    )

            mine = peer_base(scratch_table, rank)
            for d in cutlass.range(1, world_size):
                p = (rank + Int32(world_size) - d) % Int32(world_size)
                if bidx < rb[p]:
                    block_wait(
                        flag_table, rank, P2P_READY, p, deadline, world_size, bounded
                    )
                    source = mine + Int64(p) * Int64(slot)
                    debug_delay(1, delay_phase, delay_ns, debug)
                    _copy(rp[p], source, rn[p], first, rb[p] * THREADS)
                    block_notify(
                        flag_table, p, P2P_DONE, rank, deadline, world_size, bounded
                    )

            debug_delay(2, delay_phase, delay_ns, debug)
            for d in cutlass.range(1, world_size):
                q = (rank + d) % Int32(world_size)
                if bidx < sb[q]:
                    block_wait(
                        flag_table, rank, P2P_DONE, q, deadline, world_size, bounded
                    )


@cute.jit
def _launch(
    send_ptr: tuple,
    send_bytes: tuple,
    send_blocks: tuple,
    recv_ptr: tuple,
    recv_bytes: tuple,
    recv_blocks: tuple,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    slot: Int32,
    own_first: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_all_to_allv_kernel(
        send_ptr,
        send_bytes,
        send_blocks,
        recv_ptr,
        recv_bytes,
        recv_blocks,
        scratch_table,
        flag_table,
        rank,
        slot,
        own_first,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def blocks(nbytes: int) -> int:
    return min(MAX_PAIR_BLOCKS, -(-nbytes // (VEC_BYTES * THREADS)))


@cache
def kernel(
    world_size: int, bounded: bool, debug: bool, device: int
) -> Callable[..., None]:
    wide = tuple(Int64(0) for _ in range(world_size))
    narrow = tuple(Int32(0) for _ in range(world_size))
    zeros = (0,) * world_size
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                wide,
                narrow,
                narrow,
                wide,
                narrow,
                narrow,
                Int64(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                Int64(0),
                Int32(0),
                world_size,
                bounded,
                debug,
                compile_stream(),
            ),
            (*[zeros] * 6, 0, 0, WARMUP, 0, 0, 0, 0, 0, 1, raw_stream()),
        )
