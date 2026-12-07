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
    THREADS,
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


MAX_BLOCKS: int = 128
NO_PEER: int = -1


@cute.kernel
def _pyccl_p2p_kernel(
    send_src: Int64,
    send_peer: Int32,
    send_n: Int32,
    send_blocks: Int32,
    recv_dst: Int64,
    recv_peer: Int32,
    recv_n: Int32,
    recv_blocks: Int32,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    send_slot: Int32,
    recv_slot: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    send_dtype: cutlass.Constexpr,
    send_vec: cutlass.Constexpr[int],
    recv_dtype: cutlass.Constexpr,
    recv_vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if send_n >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        enter(flag_table, world_size)
        sends = (send_peer >= Int32(0)) & (bidx < send_blocks)
        receives = (recv_peer >= Int32(0)) & (bidx < recv_blocks)

        debug_delay(0, delay_phase, delay_ns, debug)
        if sends:
            target = peer_base(scratch_table, send_peer)
            for i in cutlass.range(
                bidx * THREADS + tidx, send_n, send_blocks * THREADS
            ):
                vec_tensor(target, rank * send_slot + i, send_dtype, send_vec).store(
                    vec_tensor(send_src, i, send_dtype, send_vec).load()
                )
            block_notify(
                flag_table, send_peer, P2P_READY, rank, deadline, world_size, bounded
            )

        debug_delay(1, delay_phase, delay_ns, debug)
        if receives:
            block_wait(
                flag_table, rank, P2P_READY, recv_peer, deadline, world_size, bounded
            )
            mine = peer_base(scratch_table, rank)
            for i in cutlass.range(
                bidx * THREADS + tidx, recv_n, recv_blocks * THREADS
            ):
                vec_tensor(recv_dst, i, recv_dtype, recv_vec).store(
                    vec_tensor(
                        mine, recv_peer * recv_slot + i, recv_dtype, recv_vec
                    ).load()
                )
            block_notify(
                flag_table, recv_peer, P2P_DONE, rank, deadline, world_size, bounded
            )

        if sends:
            block_wait(
                flag_table, rank, P2P_DONE, send_peer, deadline, world_size, bounded
            )


@cute.jit
def _launch(
    send_src: Int64,
    send_peer: Int32,
    send_n: Int32,
    send_blocks: Int32,
    recv_dst: Int64,
    recv_peer: Int32,
    recv_n: Int32,
    recv_blocks: Int32,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    send_slot: Int32,
    recv_slot: Int32,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    send_dtype: cutlass.Constexpr,
    send_vec: cutlass.Constexpr[int],
    recv_dtype: cutlass.Constexpr,
    recv_vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_p2p_kernel(
        send_src,
        send_peer,
        send_n,
        send_blocks,
        recv_dst,
        recv_peer,
        recv_n,
        recv_blocks,
        scratch_table,
        flag_table,
        rank,
        send_slot,
        recv_slot,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        send_dtype,
        send_vec,
        recv_dtype,
        recv_vec,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def blocks(n_vec: int) -> int:
    return max(1, min(MAX_BLOCKS, -(-n_vec // THREADS)))


@cache
def kernel(
    world_size: int,
    send_unit: int,
    recv_unit: int,
    bounded: bool,
    debug: bool,
    device: int,
) -> Callable[..., None]:
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
                Int64(0),
                Int32(0),
                Int32(0),
                Int32(0),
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
                *COPY_UNITS[send_unit],
                *COPY_UNITS[recv_unit],
                bounded,
                debug,
                compile_stream(),
            ),
            (0, NO_PEER, WARMUP, 0, 0, NO_PEER, 0, 0, *[0] * 8, 1, raw_stream()),
        )
