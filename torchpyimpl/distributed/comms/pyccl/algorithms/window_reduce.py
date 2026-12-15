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
    SMALL_LAUNCH_BLOCKS,
    THREADS,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.window import (
    check_tag,
    DONE,
    READY,
    send_tag,
)
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    block_barrier,
    enter,
    peer_base,
)


PULL: int = 6
LOADS: int = 16


@cute.kernel
def _pyccl_window_reduce_kernel(
    table: Int64,
    src: Int64,
    dst: Int64,
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    head: Int32,
    n_vec: Int32,
    tail: Int32,
    scale: Float64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    to_all: cutlass.Constexpr[bool],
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
        send_tag(flag_table, rank, tag, world_size)
        debug_delay(READY, delay_phase, delay_ns, debug)
        block_barrier(flag_table, rank, READY, deadline, world_size, bounded)
        check_tag(flag_table, rank, tag, world_size)

        debug_delay(PULL, delay_phase, delay_ns, debug)
        acc_t = acc_type(dtype)
        bases = [peer_base(table, r) + src for r in range(world_size)]
        lead = Int64(head) * Int64(dtype.width // 8)
        body = [b + lead for b in bases]
        targets = [dst]
        if cutlass.const_expr(to_all):
            targets = bases
        out_lead = Int64(head) * Int64(out_dtype.width // 8)
        body_targets = [t + out_lead for t in targets]
        unroll = max(1, LOADS // world_size)
        start = bidx * bdim + tidx
        stride = gdim * bdim
        step = stride * Int32(unroll)
        full = n_vec // step * step
        for i in cutlass.range(start, full, step):
            accs = [
                reduce_vectors(
                    [vec_tensor(b, i + Int32(u) * stride, dtype, vec) for b in body],
                    acc_t,
                    op,
                )
                for u in range(unroll)
            ]
            for u in cutlass.range_constexpr(unroll):
                out = finish(accs[u], scale, acc_t, out_dtype, op, world_size)
                for t in body_targets:
                    vec_tensor(t, i + Int32(u) * stride, out_dtype, vec).store(out)
        for i in cutlass.range(full + start, n_vec, stride):
            acc = reduce_vectors(
                [vec_tensor(b, i, dtype, vec) for b in body], acc_t, op
            )
            out = finish(acc, scale, acc_t, out_dtype, op, world_size)
            for t in body_targets:
                vec_tensor(t, i, out_dtype, vec).store(out)
        if bidx == 0 and tidx < head + tail:
            e = Int64(tidx)
            if tidx >= head:
                e = Int64(tidx) + Int64(n_vec) * Int64(vec)
            acc = reduce_vectors([vec_tensor(b, e, dtype, 1) for b in bases], acc_t, op)
            out = finish(acc, scale, acc_t, out_dtype, op, world_size)
            for t in targets:
                vec_tensor(t, e, out_dtype, 1).store(out)

        debug_delay(DONE, delay_phase, delay_ns, debug)
        block_barrier(flag_table, rank, DONE, deadline, world_size, bounded)


@cute.jit
def _launch(
    table: Int64,
    src: Int64,
    dst: Int64,
    flag_table: Int64,
    rank: Int32,
    tag: Int64,
    head: Int32,
    n_vec: Int32,
    tail: Int32,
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
    to_all: cutlass.Constexpr[bool],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_window_reduce_kernel(
        table,
        src,
        dst,
        flag_table,
        rank,
        tag,
        head,
        n_vec,
        tail,
        scale,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        dtype,
        vec,
        op,
        out_dtype,
        to_all,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def blocks(vectors: int, cap: int | None = None) -> int:
    return max(1, min(cap or SMALL_LAUNCH_BLOCKS, -(-vectors // THREADS)))


@cache
def kernel(
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
    out_dtype: torch.dtype,
    to_all: bool,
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
                Int64(0),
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
                to_all,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, WARMUP, 0, 1.0, 0, 0, 0, 1, raw_stream()),
        )
