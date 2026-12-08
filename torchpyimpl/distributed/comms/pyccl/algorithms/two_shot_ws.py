# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from functools import cache
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Float64, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    acc_type,
    combine,
    compile_stream,
    convert,
    CUTE_DTYPES,
    finish,
    raw_stream,
    vec_tensor,
    WARMUP,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.two_shot import segment
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    enter,
    flag_addr,
    GMEM,
    peer_base,
    spin_ns,
    WS_PUSHED,
    WS_REDUCED,
)


MAX_BLOCKS: int = 148
PUSH_WARPS: int = 8
REDUCE_WARPS: int = 15
COPY_WARPS: int = 8
THREADS: int = 32 * (PUSH_WARPS + REDUCE_WARPS + COPY_WARPS + 1)
COPY_UNROLL: int = 4
REDUCE_UNROLL: int = 2
CHUNK: int = 4096
MIN_CHUNK: int = 1024
CHUNK_ALIGN: int = 32
CHUNKS_PER_BLOCK: int = 2
PUSHED, REDUCED = 0, 4
PUSH_BARRIER, REDUCE_BARRIER, COPY_BARRIER = 1, 2, 3


@dsl_user_op
def _group_any(
    pred: Any,
    barrier: cutlass.Constexpr[int],
    threads: cutlass.Constexpr[int],
    *,
    loc: Any = None,
    ip: Any = None,
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q; setp.ne.u32 q, $1, 0; "
            f"bar.red.or.pred p, {barrier}, {threads}, q; "
            "selp.u32 $0, 1, 0, p; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _smem_add_release(
    addr: Int32, value: Int32, *, loc: Any = None, ip: Any = None
) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "red.release.cta.shared::cta.add.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _smem_load_acquire(addr: Int32, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.acquire.cta.shared::cta.u32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _smem_store(addr: Int32, value: Int32, *, loc: Any = None, ip: Any = None) -> None:
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.shared::cta.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _leave_group_if(
    stop: Int32, barrier: cutlass.Constexpr[int], threads: cutlass.Constexpr[int]
) -> None:
    if _group_any(stop, barrier, threads) != Int32(0):
        S.exit_block()


@cute.jit
def _delay(
    phase: cutlass.Constexpr[int],
    late: Any,
    delay_phase: Int32,
    delay_ns: Int64,
    debug: cutlass.Constexpr[bool],
) -> None:
    if cutlass.const_expr(debug):
        if late and delay_phase == Int32(phase):
            spin_ns(delay_ns)


@cute.jit
def _wait_count(
    addr: Int64,
    target: Int32,
    deadline: Int64,
    flag_table: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    flag = cute.make_ptr(Int32, addr, GMEM)
    seen = cute.arch.load(flag.llvm_ptr, Int32, sem="acquire", scope="sys")
    spins = Int32(0)
    stop = Int32(0)
    while seen < target:
        spins = spins + Int32(1)
        if spins % Int32(S.CHECK_EVERY) == Int32(0):
            control = peer_base(flag_table, world_size)
            if S.check_flag(control, deadline, addr, bounded):
                seen = target
                stop = Int32(1)
        if stop == Int32(0):
            seen = cute.arch.load(flag.llvm_ptr, Int32, sem="acquire", scope="sys")
    return stop


@cute.jit
def _store_count(addr: Int64, value: Int32) -> None:
    flag = cute.make_ptr(Int32, addr, GMEM)
    cute.arch.store(flag.llvm_ptr, value, sem="relaxed", scope="sys")


@cute.jit
def _wait_peers(
    phase: cutlass.Constexpr[int],
    target: Int32,
    reset: Any,
    t: Int32,
    rank: Int32,
    deadline: Int64,
    flag_table: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> Int32:
    bidx, _, _ = cute.arch.block_idx()
    stop = Int32(0)
    if t < world_size and t != rank:
        counts = (WS_PUSHED, WS_REDUCED)[phase]
        addr = flag_addr(peer_base(flag_table, rank), counts, bidx, t, world_size)
        stop = _wait_count(addr, target, deadline, flag_table, world_size, bounded)
        if stop == Int32(0) and reset:
            _delay(3 + phase, True, delay_phase, delay_ns, debug)
            _store_count(addr, Int32(0))
    return stop


@cute.jit
def _length(n_vec: Int32, q: Any, seg: Int32) -> Int32:
    return cutlass.min(cutlass.max(n_vec - q * seg, Int32(0)), seg)


@cute.jit
def _move(
    dst: Int64,
    src: Int64,
    lo: Int32,
    hi: Int32,
    t: Int32,
    threads: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
) -> None:
    step = threads * COPY_UNROLL
    rounds = cutlass.max(hi - lo, Int32(0)) // step
    for k in cutlass.range(rounds):
        first = lo + k * step + t
        vals = [
            vec_tensor(src, first + u * threads, dtype, vec).load()
            for u in range(COPY_UNROLL)
        ]
        for u in cutlass.range_constexpr(COPY_UNROLL):
            vec_tensor(dst, first + u * threads, dtype, vec).store(vals[u])
    for i in cutlass.range(lo + rounds * step + t, hi, threads):
        vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())


@cute.jit
def _reduce_vectors(
    index: list[Int32],
    inputs: list[Int64],
    outputs: list[Int64],
    scale: Float64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
) -> None:
    acc_t = acc_type(dtype)
    loaded = [
        [vec_tensor(inputs[r], i, dtype, vec).load() for r in range(world_size)]
        for i in index
    ]
    for u in cutlass.range_constexpr(len(index)):
        acc = convert(loaded[u][0], acc_t)
        for r in cutlass.range_constexpr(1, world_size):
            acc = combine(acc, convert(loaded[u][r], acc_t), acc_t, op)
        out = finish(acc, scale, acc_t, dtype, op, world_size)
        for o in outputs:
            vec_tensor(o, index[u], dtype, vec).store(out)


@cute.jit
def _push(
    src: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    seg: Int32,
    slot: Int32,
    chunk: Int32,
    count: Int32,
    t: Int32,
    done: Int32,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    debug: cutlass.Constexpr[bool],
) -> None:
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    threads = PUSH_WARPS * 32
    nbytes = vec * dtype.width // 8
    control = peer_base(flag_table, world_size)
    peers = [peer_base(scratch_table, r) for r in range(world_size)]
    for c in cutlass.range(count):
        dead = Int32(0)
        if t == 0:
            dead = Int32(S.dead(control) != Int64(0))
        _leave_group_if(dead, PUSH_BARRIER, threads)
        _delay(0, t >= 32 and c + 1 == count, delay_phase, delay_ns, debug)
        lo = (bidx + c * gdim) * chunk
        for q in cutlass.range_constexpr(world_size):
            if q != rank:
                _move(
                    peers[q] + Int64(rank * slot) * nbytes,
                    src + Int64(q * seg) * nbytes,
                    lo,
                    cutlass.min(lo + chunk, _length(n_vec, q, seg)),
                    t,
                    threads,
                    dtype,
                    vec,
                )
        cute.arch.barrier(barrier_id=PUSH_BARRIER, number_of_threads=threads)
        if t == 0:
            _smem_add_release(done + PUSHED, Int32(1))


@cute.jit
def _reduce(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    seg: Int32,
    slot: Int32,
    chunk: Int32,
    count: Int32,
    t: Int32,
    done: Int32,
    scale: Float64,
    deadline: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    threads = REDUCE_WARPS * 32
    nbytes = vec * dtype.width // 8
    mine = peer_base(scratch_table, rank)
    result = world_size * slot
    length = _length(n_vec, rank, seg)
    inputs = []
    outputs = []
    for r in cutlass.range_constexpr(world_size):
        held = mine + Int64(r * slot) * nbytes
        target = peer_base(scratch_table, r) + Int64(result + rank * slot) * nbytes
        if rank == r:
            held = src + Int64(rank * seg) * nbytes
            target = dst + Int64(rank * seg) * nbytes
        inputs.append(held)
        outputs.append(target)
    step = threads * REDUCE_UNROLL
    control = peer_base(flag_table, world_size)
    for c in cutlass.range(count):
        stop = _wait_peers(
            0,
            c + 1,
            c + 1 == count,
            t,
            rank,
            deadline,
            flag_table,
            delay_phase,
            delay_ns,
            world_size,
            bounded,
            debug,
        )
        if t == 0:
            stop = stop | Int32(S.dead(control) != Int64(0))
        _leave_group_if(stop, REDUCE_BARRIER, threads)
        _delay(1, t >= 32 and c + 1 == count, delay_phase, delay_ns, debug)
        lo = (bidx + c * gdim) * chunk
        hi = cutlass.min(lo + chunk, length)
        rounds = cutlass.max(hi - lo, Int32(0)) // step
        for k in cutlass.range(rounds):
            first = lo + k * step + t
            _reduce_vectors(
                [first + u * threads for u in range(REDUCE_UNROLL)],
                inputs,
                outputs,
                scale,
                world_size,
                dtype,
                vec,
                op,
            )
        for i in cutlass.range(lo + rounds * step + t, hi, threads):
            _reduce_vectors([i], inputs, outputs, scale, world_size, dtype, vec, op)
        cute.arch.barrier(barrier_id=REDUCE_BARRIER, number_of_threads=threads)
        if t == 0:
            _smem_add_release(done + REDUCED, Int32(1))


@cute.jit
def _copy(
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    seg: Int32,
    slot: Int32,
    chunk: Int32,
    count: Int32,
    t: Int32,
    deadline: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    bidx, _, _ = cute.arch.block_idx()
    gdim, _, _ = cute.arch.grid_dim()
    threads = COPY_WARPS * 32
    nbytes = vec * dtype.width // 8
    mine = peer_base(scratch_table, rank)
    result = world_size * slot
    for c in cutlass.range(count):
        stop = _wait_peers(
            1,
            c + 1,
            c + 1 == count,
            t,
            rank,
            deadline,
            flag_table,
            delay_phase,
            delay_ns,
            world_size,
            bounded,
            debug,
        )
        _leave_group_if(stop, COPY_BARRIER, threads)
        _delay(2, c + 1 == count, delay_phase, delay_ns, debug)
        lo = (bidx + c * gdim) * chunk
        for q in cutlass.range_constexpr(world_size):
            if q != rank:
                _move(
                    dst + Int64(q * seg) * nbytes,
                    mine + Int64(result + q * slot) * nbytes,
                    lo,
                    cutlass.min(lo + chunk, _length(n_vec, q, seg)),
                    t,
                    threads,
                    dtype,
                    vec,
                )


@cute.jit
def _signal(
    flag_table: Int64,
    rank: Int32,
    count: Int32,
    lane: Int32,
    done: Int32,
    world_size: cutlass.Constexpr[int],
) -> None:
    bidx, _, _ = cute.arch.block_idx()
    control = peer_base(flag_table, world_size)
    pushed = Int32(0)
    reduced = Int32(0)
    spins = Int32(0)
    while pushed < count or reduced < count:
        p = _smem_load_acquire(done + PUSHED)
        r = _smem_load_acquire(done + REDUCED)
        if p > pushed or r > reduced:
            if S.dead(control) != Int64(0):
                S.exit_block()
            cute.arch.fence_acq_rel_sys()
            for q in cutlass.range(lane, world_size, 32):
                if q != rank:
                    flags = peer_base(flag_table, q)
                    if p > pushed:
                        flag = flag_addr(flags, WS_PUSHED, bidx, rank, world_size)
                        _store_count(flag, p)
                    if r > reduced:
                        flag = flag_addr(flags, WS_REDUCED, bidx, rank, world_size)
                        _store_count(flag, r)
            pushed = p
            reduced = r
        else:
            spins = spins + Int32(1)
            if spins % Int32(S.CHECK_EVERY) == Int32(0):
                if S.stopped(control):
                    S.exit_block()


@cute.kernel
def _pyccl_two_shot_ws_all_reduce_kernel(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    seg: Int32,
    slot: Int32,
    chunk: Int32,
    scale: Float64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
) -> None:
    if n_vec >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        done = Int32(cute.arch.alloc_smem(Int32, 2, alignment=8).toint())
        if tidx < 2:
            _smem_store(done + 4 * tidx, Int32(0))
        enter(flag_table, world_size)
        count = ((seg + chunk - 1) // chunk - bidx + gdim - 1) // gdim
        reduce_start = PUSH_WARPS * 32
        copy_start = reduce_start + REDUCE_WARPS * 32
        signal_start = copy_start + COPY_WARPS * 32
        if tidx < reduce_start:
            _push(
                src,
                scratch_table,
                flag_table,
                rank,
                n_vec,
                seg,
                slot,
                chunk,
                count,
                tidx,
                done,
                delay_phase,
                delay_ns,
                world_size,
                dtype,
                vec,
                debug,
            )
        elif tidx < copy_start:
            _reduce(
                src,
                dst,
                scratch_table,
                flag_table,
                rank,
                n_vec,
                seg,
                slot,
                chunk,
                count,
                tidx - reduce_start,
                done,
                scale,
                deadline,
                delay_phase,
                delay_ns,
                world_size,
                dtype,
                vec,
                op,
                bounded,
                debug,
            )
        elif tidx < signal_start:
            _copy(
                dst,
                scratch_table,
                flag_table,
                rank,
                n_vec,
                seg,
                slot,
                chunk,
                count,
                tidx - copy_start,
                deadline,
                delay_phase,
                delay_ns,
                world_size,
                dtype,
                vec,
                bounded,
                debug,
            )
        else:
            _signal(flag_table, rank, count, tidx - signal_start, done, world_size)


@cute.jit
def _launch(
    src: Int64,
    dst: Int64,
    scratch_table: Int64,
    flag_table: Int64,
    rank: Int32,
    n_vec: Int32,
    seg: Int32,
    slot: Int32,
    chunk: Int32,
    scale: Float64,
    timeout_ns: Int64,
    delay_phase: Int32,
    delay_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    debug: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_two_shot_ws_all_reduce_kernel(
        src,
        dst,
        scratch_table,
        flag_table,
        rank,
        n_vec,
        seg,
        slot,
        chunk,
        scale,
        timeout_ns,
        delay_phase,
        delay_ns,
        world_size,
        dtype,
        vec,
        op,
        bounded,
        debug,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


def layout(n_vec: int, world_size: int) -> tuple[int, int]:
    seg = segment(n_vec, world_size)
    chunk = -(-seg // (MAX_BLOCKS * CHUNKS_PER_BLOCK))
    chunk = min(CHUNK, max(MIN_CHUNK, -(-chunk // CHUNK_ALIGN) * CHUNK_ALIGN))
    blocks = max(1, min(MAX_BLOCKS, -(-seg // (chunk * CHUNKS_PER_BLOCK))))
    return blocks, chunk


@cache
def kernel(
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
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
                Int32(1),
                Float64(0),
                Int64(0),
                Int32(0),
                Int64(0),
                Int32(0),
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                bounded,
                debug,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, WARMUP, 0, 0, 1, 1.0, 0, 0, 0, 1, raw_stream()),
        )
