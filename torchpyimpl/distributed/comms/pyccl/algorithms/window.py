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
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    args_addr,
    block_barrier,
    enter,
    GMEM,
    peer_base,
    WINDOW_DONE,
    WINDOW_READY,
)


READY: int = WINDOW_READY
DONE: int = WINDOW_DONE
TAG_SHIFT: int = 40


def tag(index: int, offset: int) -> int:
    if offset >= 1 << TAG_SHIFT or index >= 1 << (62 - TAG_SHIFT):
        raise ValueError(f"window {index} offset {offset} does not fit in a tag")
    return (index << TAG_SHIFT) | offset


@cute.jit
def send_tag(
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    world_size: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < world_size and tidx != rank:
        cute.arch.store(
            cute.make_ptr(
                Int64,
                args_addr(peer_base(flag_table, tidx), rank, world_size),
                GMEM,
            ).llvm_ptr,
            tag,
            sem="relaxed",
            scope="sys",
        )


@cute.jit
def check_tag(
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    world_size: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bad = Int32(0)
    if tidx < world_size and tidx != rank:
        seen = cute.arch.load(
            cute.make_ptr(
                Int64,
                args_addr(peer_base(flag_table, rank), tidx, world_size),
                GMEM,
            ).llvm_ptr,
            Int64,
            sem="relaxed",
            scope="sys",
        )
        if seen != tag:
            S.fail(
                peer_base(flag_table, world_size),
                S.WINDOW_MISMATCH,
                Int64(tidx),
                seen,
                tag,
            )
            bad = Int32(1)
    if S.block_any(bad) != Int32(0):
        S.exit_block()


@cute.kernel
def _pyccl_window_kernel(
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    phase: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if timeout_ns >= 0:
        deadline = cute.arch.globaltimer() + timeout_ns
        enter(flag_table, world_size)
        if cutlass.const_expr(phase == READY):
            send_tag(flag_table, rank, tag, world_size)
        debug_delay(phase, delay_phase, delay_ns, debug)
        block_barrier(flag_table, rank, phase, deadline, world_size, bounded)
        if cutlass.const_expr(phase == READY):
            check_tag(flag_table, rank, tag, world_size)


@cute.jit
def _launch(
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    phase: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_window_kernel(
        flag_table,
        rank,
        tag,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        phase,
        bounded,
        debug,
    ).launch(grid=[1, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cache
def kernel(
    world_size: int,
    phase: int,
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
                Int64(0),
                Int64(0),
                Int32(0),
                Int64(0),
                world_size,
                phase,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, WARMUP, 0, 0, raw_stream()),
        )
