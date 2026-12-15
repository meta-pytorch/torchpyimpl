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
    debug_delay,
    raw_stream,
    THREADS,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    enter,
    ENTRY,
    flag_addr,
    peer_base,
    signal,
    wait,
)


MAX_RANKS: int = 128
ALL: tuple[int, int] = (-1, -1)


def mask(peers: set[int] | range) -> tuple[int, int]:
    bits = sum(1 << p for p in peers)
    lo = bits & ((1 << 64) - 1)
    hi = bits >> 64
    return lo - (1 << 64) if lo >> 63 else lo, hi - (1 << 64) if hi >> 63 else hi


@cute.jit
def _bit(lo: Int64, hi: Int64, i: Int32) -> Int64:
    word = lo
    shift = Int64(i)
    if i >= Int32(64):
        word = hi
        shift = Int64(i) - Int64(64)
    return (word >> shift) & Int64(1)


@cute.kernel
def _pyccl_entry_kernel(
    flag_table: Int64,
    rank: Int32,
    notify_lo: Int64,
    notify_hi: Int64,
    wait_lo: Int64,
    wait_hi: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if timeout_ns >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        enter(flag_table, world_size)
        debug_delay(ENTRY, delay_phase, delay_ns, debug)
        cute.arch.sync_threads()
        if tidx < world_size and tidx != rank:
            cute.arch.fence_acq_rel_sys()
            stop = Int32(0)
            if _bit(notify_lo, notify_hi, tidx) != Int64(0):
                stop = signal(
                    flag_addr(peer_base(flag_table, tidx), ENTRY, 0, rank, world_size),
                    deadline,
                    flag_table,
                    world_size,
                    bounded,
                )
            if stop == Int32(0):
                if _bit(wait_lo, wait_hi, tidx) != Int64(0):
                    wait(
                        flag_addr(
                            peer_base(flag_table, rank), ENTRY, 0, tidx, world_size
                        ),
                        deadline,
                        flag_table,
                        world_size,
                        bounded,
                    )


@cute.jit
def _launch(
    flag_table: Int64,
    rank: Int32,
    notify_lo: Int64,
    notify_hi: Int64,
    wait_lo: Int64,
    wait_hi: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_entry_kernel(
        flag_table,
        rank,
        notify_lo,
        notify_hi,
        wait_lo,
        wait_hi,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        bounded,
        debug,
    ).launch(grid=[1, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cache
def kernel(
    world_size: int, bounded: bool, debug: bool, device: int
) -> Callable[..., None]:
    with torch.cuda.device(device):
        i64 = Int64(0)
        return compile_and_load(
            _launch,
            (
                i64,
                Int32(0),
                i64,
                i64,
                i64,
                i64,
                i64,
                Int32(0),
                i64,
                world_size,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, WARMUP, 0, 0, raw_stream()),
        )
