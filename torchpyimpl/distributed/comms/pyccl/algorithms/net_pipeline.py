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
    COPY_UNITS,
    CUTE_DTYPES,
    finish,
    raw_stream,
    reduce_vectors,
    THREADS,
    vec_tensor,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.net import (
    _clamp,
    _copy_units,
    _peer_node,
    _post,
    _receive,
    BLOCKS_PER_SM,
    SKIP,
    slots,
    UNROLL,
)


@cute.jit
def _receive_all(
    table: Int64,
    state: Int64,
    status: Int64,
    k: Int64,
    deadline: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        for q in cutlass.range_constexpr(nodes - 1):
            _receive(table, state, Int64(q * per_peer) + k, deadline, status, bounded)
    cute.arch.sync_threads()


@cute.jit
def _credit_all(
    table: Int64,
    state: Int64,
    status: Int64,
    k: Int64,
    deadline: Int64,
    keep: cutlass.Constexpr[int],
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        for q in cutlass.range_constexpr(nodes - 1):
            _post(
                table,
                state,
                Int64(q * per_peer) + k,
                Int64(0),
                Int64(0),
                Int64(0),
                True,
                keep,
                deadline,
                status,
                bounded,
            )


@cute.kernel
def _pyccl_net_reduce_scatter_kernel(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    shard: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if shard >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        count = slots(lag)
        keep = 2 * count
        widen = out_dtype.width // dtype.width
        k = Int64(bidx)
        off = k * sub
        line = Int64(nodes) * slot
        acc_t = acc_type(dtype)
        windows = (shard + split - Int64(1)) // split
        for it in cutlass.range(Int32(windows) + Int32(2 * lag)):
            i = Int64(it)
            if i < windows:
                p = i % Int64(count)
                length = _clamp(_clamp(shard - i * split, split) - off, sub)
                for q in cutlass.range_constexpr(nodes - 1):
                    n = _peer_node(q, me)
                    _copy_units(
                        region + send_off + p * line + n * slot + off,
                        src + n * shard + i * split + off,
                        length,
                        dtype,
                        vec,
                    )
                cute.arch.sync_threads()
                if tidx == 0:
                    for q in cutlass.range_constexpr(nodes - 1):
                        n = _peer_node(q, me)
                        _post(
                            table,
                            state,
                            Int64(q * per_peer) + k,
                            rs_off + p * line + Int64(me) * slot + off,
                            send_off + p * line + n * slot + off,
                            length,
                            True,
                            keep,
                            deadline,
                            status,
                            bounded,
                        )
            j = i - Int64(lag)
            if j >= Int64(0):
                if j < windows:
                    p = j % Int64(count)
                    length = _clamp(_clamp(shard - j * split, split) - off, sub)
                    _receive_all(
                        table, state, status, k, deadline, nodes, per_peer, bounded
                    )
                    bases = []
                    for n in cutlass.range_constexpr(nodes):
                        b = region + rs_off + p * line + Int64(n) * slot + off
                        if Int32(n) == me:
                            b = src + Int64(me) * shard + j * split + off
                        bases.append(b)
                    dst = out + (j * split + off) * Int64(widen)
                    units = Int32(length // Int64(vec * dtype.width // 8))
                    step = bdim * Int32(UNROLL)
                    full = units // step * step
                    for u in cutlass.range(tidx, full, step):
                        accs = [
                            reduce_vectors(
                                [
                                    vec_tensor(b, u + Int32(r) * bdim, dtype, vec)
                                    for b in bases
                                ],
                                acc_t,
                                op,
                            )
                            for r in range(UNROLL)
                        ]
                        for r in cutlass.range_constexpr(UNROLL):
                            vec_tensor(dst, u + Int32(r) * bdim, out_dtype, vec).store(
                                finish(accs[r], scale, acc_t, out_dtype, op, world_size)
                            )
                    for u in cutlass.range(full + tidx, units, bdim):
                        acc = reduce_vectors(
                            [vec_tensor(b, u, dtype, vec) for b in bases], acc_t, op
                        )
                        res = finish(acc, scale, acc_t, out_dtype, op, world_size)
                        vec_tensor(dst, u, out_dtype, vec).store(res)
                    cute.arch.sync_threads()
                    _credit_all(
                        table,
                        state,
                        status,
                        k,
                        deadline,
                        keep,
                        nodes,
                        per_peer,
                        bounded,
                    )
            g = i - Int64(2 * lag)
            if g >= Int64(0):
                if g < windows:
                    _receive_all(
                        table, state, status, k, deadline, nodes, per_peer, bounded
                    )


@cute.kernel
def _pyccl_net_all_gather_kernel(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    root: Int32,
    shard: Int64,
    out_stride: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if shard >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        count = slots(lag)
        keep = 2 * count
        k = Int64(bidx)
        off = k * sub
        line = Int64(nodes) * slot
        windows = (shard + split - Int64(1)) // split
        mine = Int64(me) * slot + off
        for it in cutlass.range(Int32(windows) + Int32(2 * lag)):
            i = Int64(it)
            if i < windows:
                p = i % Int64(count)
                length = _clamp(_clamp(shard - i * split, split) - off, sub)
                if (root >= Int32(0)) & (root != me):
                    length = Int64(0)
                part = src + i * split + off
                _copy_units(
                    region + send_off + p * line + mine, part, length, dtype, vec
                )
                if root < Int32(0):
                    _copy_units(
                        out + Int64(me) * out_stride + i * split + off,
                        part,
                        length,
                        dtype,
                        vec,
                    )
                cute.arch.sync_threads()
                if tidx == 0:
                    for q in cutlass.range_constexpr(nodes - 1):
                        _post(
                            table,
                            state,
                            Int64(q * per_peer) + k,
                            rs_off + p * line + mine,
                            send_off + p * line + mine,
                            length,
                            True,
                            keep,
                            deadline,
                            status,
                            bounded,
                        )
            j = i - Int64(lag)
            if j >= Int64(0):
                if j < windows:
                    p = j % Int64(count)
                    length = _clamp(_clamp(shard - j * split, split) - off, sub)
                    _receive_all(
                        table, state, status, k, deadline, nodes, per_peer, bounded
                    )
                    for q in cutlass.range_constexpr(nodes - 1):
                        n = _peer_node(q, me)
                        if (root < Int32(0)) | (Int64(root) == n):
                            _copy_units(
                                out + n * out_stride + j * split + off,
                                region + rs_off + p * line + n * slot + off,
                                length,
                                dtype,
                                vec,
                            )
                    cute.arch.sync_threads()
                    _credit_all(
                        table,
                        state,
                        status,
                        k,
                        deadline,
                        keep,
                        nodes,
                        per_peer,
                        bounded,
                    )
            g = i - Int64(2 * lag)
            if g >= Int64(0):
                if g < windows:
                    _receive_all(
                        table, state, status, k, deadline, nodes, per_peer, bounded
                    )


@cute.jit
def _launch_reduce_scatter(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    shard: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_reduce_scatter_kernel(
        table,
        state,
        status,
        region,
        src,
        out,
        me,
        shard,
        split,
        sub,
        slot,
        send_off,
        rs_off,
        scale,
        timeout_ns,
        nodes,
        per_peer,
        world_size,
        dtype,
        vec,
        op,
        out_dtype,
        lag,
        bounded,
    ).launch(
        grid=[per_peer, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cute.jit
def _launch_all_gather(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    root: Int32,
    shard: Int64,
    out_stride: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_all_gather_kernel(
        table,
        state,
        status,
        region,
        src,
        out,
        me,
        root,
        shard,
        out_stride,
        split,
        sub,
        slot,
        send_off,
        rs_off,
        timeout_ns,
        nodes,
        per_peer,
        dtype,
        vec,
        lag,
        bounded,
    ).launch(
        grid=[per_peer, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cache
def reduce_scatter_kernel(
    nodes: int,
    per_peer: int,
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
    out_dtype: torch.dtype,
    lag: int,
    bounded: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_reduce_scatter,
            (
                *(i64,) * 6,
                i32,
                *(i64,) * 6,
                Float64(0),
                i64,
                nodes,
                per_peer,
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                CUTE_DTYPES[out_dtype],
                lag,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, SKIP, 1, 1, 1, 0, 0, 1.0, 0, raw_stream()),
        )


@cache
def all_gather_kernel(
    nodes: int, per_peer: int, unit: int, lag: int, bounded: bool, device: int
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_all_gather,
            (
                *(i64,) * 6,
                i32,
                i32,
                *(i64,) * 8,
                nodes,
                per_peer,
                *COPY_UNITS[unit],
                lag,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, -1, SKIP, 0, 1, 1, 1, 0, 0, 0, raw_stream()),
        )
