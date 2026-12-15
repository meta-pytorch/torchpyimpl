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
    raw_stream,
    THREADS,
    vec_tensor,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.net import _clamp, _drain
from torchpyimpl.distributed.comms.pyccl.device import mlx5 as M, status as S
from torchpyimpl.distributed.comms.pyccl.device.sync import GMEM, spin_ns
from torchpyimpl.distributed.comms.pyccl.net import _fields as F


MAX_BLOCKS: int = 128
WAITS: int = 8
WAIT_THREADS: int = 32
NET_THREADS: int = 32
STRIPE_BYTES: int = 64
INDEX_BITS: int = 24
LANE_BITS: int = 8
COUNT_SHIFT: int = 32
TABLE_COLUMNS: int = 4
REMOTE, RKEY, LKEY, LOCAL = range(TABLE_COLUMNS)
SKIP: int = -1


@cute.jit
def _word(addr: Int64) -> cute.Pointer:
    return cute.make_ptr(Int64, addr, GMEM)


@cute.jit
def _leave_if(stop: Int32) -> None:
    if S.block_any(stop) != Int32(0):
        S.exit_block()


@cute.jit
def _enter(control: Int64) -> None:
    _leave_if(Int32(S.dead(control) != Int64(0)))


@cute.jit
def _release(counter: Int64, control: Int64) -> None:
    if S.dead(control) == Int64(0):
        cute.arch.atomic_add(
            ptr=_word(counter).llvm_ptr, val=Int64(1), sem="release", scope="sys"
        )


@cute.jit
def _last_block_releases(
    counter: Int64, done: Int64, control: Int64, blocks: Int32
) -> None:
    cute.arch.fence_acq_rel_sys()
    seen = cute.arch.atomic_add(
        ptr=_word(done).llvm_ptr, val=Int64(1), sem="relaxed", scope="gpu"
    )
    if seen == Int64(blocks - Int32(1)):
        cute.arch.fence_acq_rel_sys()
        cute.arch.store(_word(done).llvm_ptr, Int64(0), sem="relaxed", scope="gpu")
        _release(counter, control)


@cute.kernel
def _put_kernel(
    src: Int64,
    dst: Int64,
    n: Int32,
    counter: Int64,
    done: Int64,
    control: Int64,
    delay_ns: Int64,
    blocks: Int32,
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
) -> None:
    if n >= Int32(0):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        _enter(control)
        if delay_ns > Int64(0):
            spin_ns(delay_ns)
        for i in cutlass.range(bidx * THREADS + tidx, n, blocks * THREADS):
            vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())
        cute.arch.sync_threads()
        if tidx == 0:
            _last_block_releases(counter, done, control, blocks)


@cute.jit
def _launch_put(
    src: Int64,
    dst: Int64,
    n: Int32,
    counter: Int64,
    done: Int64,
    control: Int64,
    delay_ns: Int64,
    blocks: Int32,
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _put_kernel(
        src, dst, n, counter, done, control, delay_ns, blocks, dtype, vec
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _wait_one(
    counters: Int64,
    expected: Int64,
    control: Int64,
    deadline: Int64,
    lanes_stride: Int64,
    desc: Int64,
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    index = desc & Int64((1 << INDEX_BITS) - 1)
    lanes = (desc >> Int64(INDEX_BITS)) & Int64((1 << LANE_BITS) - 1)
    count = desc >> Int64(COUNT_SHIFT)
    slot = _word(expected + index * Int64(8))
    want = cute.arch.load(slot.llvm_ptr, Int64) + count
    cute.arch.store(slot.llvm_ptr, want)
    stop = Int32(0)
    for q in cutlass.range(Int32(lanes)):
        addr = counters + (index * lanes_stride + Int64(q)) * Int64(8)
        seen = cute.arch.load(_word(addr).llvm_ptr, Int64, sem="acquire", scope="sys")
        spins = Int32(0)
        while stop == Int32(0) and seen < want:
            spins = spins + Int32(1)
            if spins % Int32(S.CHECK_EVERY) == Int32(0):
                if S.check_flag(control, deadline, addr, bounded):
                    stop = Int32(1)
            seen = cute.arch.load(
                _word(addr).llvm_ptr, Int64, sem="acquire", scope="sys"
            )
    return stop


@cute.kernel
def _wait_kernel(
    counters: Int64,
    expected: Int64,
    control: Int64,
    timeout_ns: Int64,
    lanes_stride: Int64,
    d0: Int64,
    d1: Int64,
    d2: Int64,
    d3: Int64,
    d4: Int64,
    d5: Int64,
    d6: Int64,
    d7: Int64,
    count: Int32,
    bounded: cutlass.Constexpr[bool],
) -> None:
    if count >= Int32(0):
        tidx, _, _ = cute.arch.thread_idx()
        _enter(control)
        deadline = cute.arch.globaltimer() + timeout_ns
        descs = [d0, d1, d2, d3, d4, d5, d6, d7]
        stop = Int32(0)
        for j in cutlass.range_constexpr(WAITS):
            if tidx == Int32(j) and Int32(j) < count:
                stop = _wait_one(
                    counters,
                    expected,
                    control,
                    deadline,
                    lanes_stride,
                    descs[j],
                    bounded,
                )
        cute.arch.fence_acq_rel_sys()
        _leave_if(stop)


@cute.jit
def _launch_wait(
    counters: Int64,
    expected: Int64,
    control: Int64,
    timeout_ns: Int64,
    lanes_stride: Int64,
    d0: Int64,
    d1: Int64,
    d2: Int64,
    d3: Int64,
    d4: Int64,
    d5: Int64,
    d6: Int64,
    d7: Int64,
    count: Int32,
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _wait_kernel(
        counters,
        expected,
        control,
        timeout_ns,
        lanes_stride,
        d0,
        d1,
        d2,
        d3,
        d4,
        d5,
        d6,
        d7,
        count,
        bounded,
    ).launch(grid=[1, 1, 1], block=[WAIT_THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _cell(table: Int64, lane: Int64, column: cutlass.Constexpr[int]) -> Int64:
    return M.load_i64(table, lane * Int64(TABLE_COLUMNS) + Int64(column))


@cute.jit
def _net_lane(
    table: Int64,
    state: Int64,
    control: Int64,
    src: Int64,
    src_table: Int64,
    dst_table: Int64,
    dst_off: Int64,
    sig_table: Int64,
    sig_off: Int64,
    nbytes: Int64,
    lanes: Int64,
    row: Int64,
    deadline: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    per = (nbytes + lanes - Int64(1)) // lanes
    stripe = (
        (per + Int64(STRIPE_BYTES - 1)) // Int64(STRIPE_BYTES) * Int64(STRIPE_BYTES)
    )
    start = row * stripe
    length = _clamp(nbytes - start, stripe)
    chunks = (length + Int64(M.MAX_WQE_BYTES - 1)) // Int64(M.MAX_WQE_BYTES)
    live = _drain(table, state, row, chunks + Int64(1), 0, deadline, control, bounded)
    dead = S.dead(control)
    if live != Int64(0) and dead == Int64(0):
        s = row * Int64(F.STATE)
        sq = M.field(table, row, F.SQ)
        sq_mask = M.field(table, row, F.SQ_MASK)
        qpn = M.field(table, row, F.QPN)
        remote = _cell(dst_table, row, REMOTE) + dst_off + start
        rkey = _cell(dst_table, row, RKEY)
        local = src + start
        lkey = _cell(src_table, row, LKEY)
        pi = M.load_i64(state, s + F.PI)
        for c in cutlass.range(chunks):
            off = Int64(c) * Int64(M.MAX_WQE_BYTES)
            M.post_write(
                sq,
                sq_mask,
                pi,
                qpn,
                M.OP_RDMA_WRITE,
                Int64(0),
                remote + off,
                rkey,
                local + off,
                lkey,
                _clamp(length - off, Int64(M.MAX_WQE_BYTES)),
            )
            pi = pi + Int64(1)
        M.post_fetch_add(
            sq,
            sq_mask,
            pi,
            qpn,
            Int64(M.CQ_UPDATE),
            _cell(sig_table, row, REMOTE) + sig_off + row * Int64(8),
            _cell(sig_table, row, RKEY),
            M.field(table, row, F.LOCAL) + row * Int64(M.ATOMIC_BYTES),
            M.field(table, row, F.LKEY),
            Int64(1),
        )
        pi = pi + Int64(1)
        M.ring(M.field(table, row, F.SQ_DBREC), M.field(table, row, F.DB), qpn, pi)
        M.store_i64(state, s + F.PI, pi)
        M.store_i64(state, s + F.CQ_PI, M.load_i64(state, s + F.CQ_PI) + Int64(1))
        _drain(table, state, row, Int64(0), 0, deadline, control, bounded)


@cute.kernel
def _net_put_kernel(
    table: Int64,
    state: Int64,
    control: Int64,
    src: Int64,
    src_table: Int64,
    dst_table: Int64,
    dst_off: Int64,
    sig_table: Int64,
    sig_off: Int64,
    nbytes: Int64,
    timeout_ns: Int64,
    delay_ns: Int64,
    lanes: Int32,
    delay_lane: Int32,
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if nbytes >= Int64(0) and tidx == 0:
        if bidx == delay_lane:
            spin_ns(delay_ns)
        deadline = cute.arch.globaltimer() + timeout_ns
        _net_lane(
            table,
            state,
            control,
            src,
            src_table,
            dst_table,
            dst_off,
            sig_table,
            sig_off,
            nbytes,
            Int64(lanes),
            Int64(bidx),
            deadline,
            bounded,
        )


@cute.jit
def _launch_net_put(
    table: Int64,
    state: Int64,
    control: Int64,
    src: Int64,
    src_table: Int64,
    dst_table: Int64,
    dst_off: Int64,
    sig_table: Int64,
    sig_off: Int64,
    nbytes: Int64,
    timeout_ns: Int64,
    delay_ns: Int64,
    lanes: Int32,
    delay_lane: Int32,
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _net_put_kernel(
        table,
        state,
        control,
        src,
        src_table,
        dst_table,
        dst_off,
        sig_table,
        sig_off,
        nbytes,
        timeout_ns,
        delay_ns,
        lanes,
        delay_lane,
        bounded,
    ).launch(grid=[lanes, 1, 1], block=[NET_THREADS, 1, 1], smem=0, stream=stream)


def put_blocks(n: int) -> int:
    return max(1, min(MAX_BLOCKS, -(-n // THREADS)))


def describe(index: int, lanes: int, count: int) -> int:
    return index | (lanes << INDEX_BITS) | (count << COUNT_SHIFT)


@cache
def put_kernel(unit: int, device: int) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_put,
            (
                i64,
                i64,
                i32,
                i64,
                i64,
                i64,
                i64,
                i32,
                *COPY_UNITS[unit],
                compile_stream(),
            ),
            (0, 0, SKIP, 0, 0, 0, 0, 1, raw_stream()),
        )


@cache
def wait_kernel(bounded: bool, device: int) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_wait,
            (*[i64] * 13, i32, bounded, compile_stream()),
            (*[0] * 13, SKIP, raw_stream()),
        )


@cache
def net_put_kernel(bounded: bool, device: int) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_net_put,
            (*[i64] * 12, i32, i32, bounded, compile_stream()),
            (*[0] * 9, SKIP, 0, 0, 1, -1, raw_stream()),
        )
