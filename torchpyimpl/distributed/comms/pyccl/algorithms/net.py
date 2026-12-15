# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import enum
from dataclasses import dataclass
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
    finish,
    raw_stream,
    reduce_vectors,
    THREADS,
    VEC_BYTES,
    vec_tensor,
)
from torchpyimpl.distributed.comms.pyccl.device import mlx5 as M
from torchpyimpl.distributed.comms.pyccl.net import _fields as F


LL_THREADS: int = 1024
POST_THREADS: int = 1024
WARP: int = 32
ROW_ALIGN: int = 64
MAX_BLOCKS: int = 256
SKIP: int = -1


class Phase(enum.IntEnum):
    REDUCE_SCATTER = 0
    ALL_GATHER = 1


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _round_up(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


@dataclass(frozen=True)
class Layout:
    nodes: int
    slots: int
    piece: int
    ll_cap: int
    send: int
    rs: int
    ag_send: int
    ag: int
    ll_send: int
    ll_recv: int
    ll_dense: int
    nbytes: int

    @property
    def span(self) -> int:
        return self.slots * self.piece

    def split(self, nbytes: int) -> int:
        return _round_up(_ceil_div(nbytes, self.nodes), VEC_BYTES)


def slots(lag: int) -> int:
    return 2 * lag + 2


def layout(nodes: int, chunk_bytes: int, ll_cap: int, lag: int) -> Layout:
    piece = max(VEC_BYTES, chunk_bytes // nodes // 4096 * 4096)
    count = slots(lag)
    offsets = {}
    end = 0
    for name, size in (
        ("send", count * nodes * piece),
        ("rs", count * nodes * piece),
        ("ag_send", count * piece),
        ("ag", count * nodes * piece),
        ("ll_send", 2 * 2 * ll_cap),
        ("ll_recv", 2 * nodes * 2 * ll_cap),
        ("ll_dense", nodes * ll_cap),
    ):
        offsets[name] = end
        end += _round_up(size, 4096)
    return Layout(
        nodes=nodes, slots=count, piece=piece, ll_cap=ll_cap, nbytes=end, **offsets
    )


@cute.jit
def _drain(
    table: Int64,
    state: Int64,
    row: Int64,
    need: Int64,
    keep: cutlass.Constexpr[int],
    deadline: Int64,
    err: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    s = row * Int64(F.STATE)
    cq = M.field(table, row, F.CQ)
    cq_mask = M.field(table, row, F.CQ_MASK)
    cq_log = M.field(table, row, F.CQ_LOG)
    cq_num = M.field(table, row, F.CQ_NUM)
    cq_dbrec = M.field(table, row, F.CQ_DBREC)
    sq_num = M.field(table, row, F.SQ_NUM)
    pi = M.load_i64(state, s + F.PI)
    sq_done = M.load_i64(state, s + F.SQ_DONE)
    cq_pi = M.load_i64(state, s + F.CQ_PI)
    cq_ci = M.load_i64(state, s + F.CQ_CI)
    while (
        (pi + need - sq_done > sq_num)
        or (cq_pi + Int64(1) - cq_ci > cq_num)
        or (cq_pi - cq_ci > Int64(keep))
    ):
        tail = M.poll(cq, cq_mask, cq_log, cq_dbrec, cq_ci, row, deadline, err, bounded)
        sq_done = M.completed(tail, sq_done)
        cq_ci = cq_ci + Int64(1)
    M.store_i64(state, s + F.SQ_DONE, sq_done)
    M.store_i64(state, s + F.CQ_CI, cq_ci)


@cute.jit
def _post(
    table: Int64,
    state: Int64,
    row: Int64,
    remote_off: Int64,
    local_off: Int64,
    nbytes: Int64,
    imm: cutlass.Constexpr[bool],
    keep: cutlass.Constexpr[int],
    deadline: Int64,
    err: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    count = cutlass.max(
        (nbytes + Int64(M.MAX_WQE_BYTES - 1)) // Int64(M.MAX_WQE_BYTES), Int64(1)
    )
    _drain(table, state, row, count, keep, deadline, err, bounded)
    s = row * Int64(F.STATE)
    sq = M.field(table, row, F.SQ)
    sq_mask = M.field(table, row, F.SQ_MASK)
    qpn = M.field(table, row, F.QPN)
    remote = M.field(table, row, F.REMOTE) + remote_off
    rkey = M.field(table, row, F.RKEY)
    local = M.field(table, row, F.LOCAL) + local_off
    lkey = M.field(table, row, F.LKEY)
    pi = M.load_i64(state, s + F.PI)
    for c in cutlass.range(count - Int64(1)):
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
            Int64(M.MAX_WQE_BYTES),
        )
        pi = pi + Int64(1)
    off = (count - Int64(1)) * Int64(M.MAX_WQE_BYTES)
    last = cutlass.max(nbytes - off, Int64(0))
    if cutlass.const_expr(imm):
        M.post_write(
            sq,
            sq_mask,
            pi,
            qpn,
            M.OP_RDMA_WRITE_IMM,
            Int64(M.CQ_UPDATE),
            remote + off,
            rkey,
            local + off,
            lkey,
            last,
        )
    else:
        M.post_write(
            sq,
            sq_mask,
            pi,
            qpn,
            M.OP_RDMA_WRITE,
            Int64(M.CQ_UPDATE),
            remote + off,
            rkey,
            local + off,
            lkey,
            last,
        )
    pi = pi + Int64(1)
    M.ring(M.field(table, row, F.SQ_DBREC), M.field(table, row, F.DB), qpn, pi)
    M.store_i64(state, s + F.PI, pi)
    M.store_i64(state, s + F.CQ_PI, M.load_i64(state, s + F.CQ_PI) + Int64(1))


@cute.jit
def _receive(
    table: Int64,
    state: Int64,
    row: Int64,
    deadline: Int64,
    err: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    s = row * Int64(F.STATE)
    ci = M.load_i64(state, s + F.RCQ_CI)
    M.poll(
        M.field(table, row, F.RCQ),
        M.field(table, row, F.RCQ_MASK),
        M.field(table, row, F.RCQ_LOG),
        M.field(table, row, F.RCQ_DBREC),
        ci,
        row,
        deadline,
        err,
        bounded,
    )
    cute.arch.fence_acq_rel_sys()
    rq_pi = M.load_i64(state, s + F.RQ_PI) + Int64(1)
    M.st_relaxed_sys_u32(
        M.field(table, row, F.RQ_DBREC), M.bswap32(Int32(rq_pi & Int64(0xFFFF)))
    )
    M.store_i64(state, s + F.RCQ_CI, ci + Int64(1))
    M.store_i64(state, s + F.RQ_PI, rq_pi)


@cute.jit
def _node(row: Int64, me: Int32, per_peer: cutlass.Constexpr[int]) -> Int64:
    node = row // Int64(per_peer)
    if node >= Int64(me):
        node = node + Int64(1)
    return node


@cute.jit
def _part(
    length: Int64, parts: cutlass.Constexpr[int], align: cutlass.Constexpr[int]
) -> Int64:
    per = (length + Int64(parts - 1)) // Int64(parts)
    return (per + Int64(align - 1)) // Int64(align) * Int64(align)


@cute.kernel
def _pyccl_net_exchange_kernel(
    table: Int64,
    state: Int64,
    err: Int64,
    me: Int32,
    nbytes: Int64,
    split: Int64,
    piece: Int64,
    src_off: Int64,
    dst_off: Int64,
    timeout_ns: Int64,
    phase: cutlass.Constexpr[int],
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    rows = (nodes - 1) * per_peer
    if nbytes >= 0 and tidx % WARP == 0:
        deadline = cute.arch.globaltimer() + timeout_ns
        for r in cutlass.range(tidx // WARP, rows, POST_THREADS // WARP):
            row = Int64(r)
            n = _node(row, me, per_peer)
            k = row % Int64(per_peer)
            owner = Int64(me)
            src = src_off
            if cutlass.const_expr(phase == Phase.REDUCE_SCATTER):
                owner = n
                src = src_off + n * split
            length = cutlass.min(cutlass.max(nbytes - owner * split, Int64(0)), split)
            per = _part(length, per_peer, VEC_BYTES)
            off = cutlass.min(k * per, length)
            part = cutlass.min(per, length - off)
            _post(
                table,
                state,
                row,
                dst_off + Int64(me) * piece + off,
                src + off,
                part,
                True,
                1,
                deadline,
                err,
                bounded,
            )
        for r in cutlass.range(tidx // WARP, rows, POST_THREADS // WARP):
            _receive(table, state, Int64(r), deadline, err, bounded)


@cute.kernel
def _pyccl_net_reduce_kernel(
    region: Int64,
    out: Int64,
    me: Int32,
    count: Int32,
    split: Int64,
    piece: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    scale: Float64,
    nodes: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
) -> None:
    if count >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gdim, _, _ = cute.arch.grid_dim()
        acc_t = acc_type(dtype)
        bases = []
        for n in cutlass.range_constexpr(nodes):
            base = region + rs_off + Int64(n) * piece
            if Int32(n) == me:
                base = region + send_off + Int64(me) * split
            bases.append(base)
        for i in cutlass.range(bidx * bdim + tidx, count, gdim * bdim):
            acc = reduce_vectors(
                [vec_tensor(b, i, dtype, vec) for b in bases], acc_t, op
            )
            res = finish(acc, scale, acc_t, dtype, op, world_size)
            vec_tensor(region + ag_send_off, i, dtype, vec).store(res)
            vec_tensor(out, i, dtype, vec).store(res)


@cute.jit
def _clamp(x: Int64, hi: Int64) -> Int64:
    return cutlass.min(cutlass.max(x, Int64(0)), hi)


@cute.jit
def _peer_node(q: cutlass.Constexpr[int], me: Int32) -> Int64:
    node = Int64(q)
    if node >= Int64(me):
        node = node + Int64(1)
    return node


@cute.jit
def _copy_units(
    dst: Int64,
    src: Int64,
    nbytes: Int64,
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bdim, _, _ = cute.arch.block_dim()
    units = Int32(nbytes // Int64(vec * dtype.width // 8))
    for i in cutlass.range(tidx, units, bdim):
        vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())


@cute.jit
def _gather_window(
    table: Int64,
    state: Int64,
    err: Int64,
    region: Int64,
    dst: Int64,
    me: Int32,
    w: Int64,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    ag_off: Int64,
    k: Int64,
    deadline: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    count: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        for q in cutlass.range_constexpr(nodes - 1):
            _receive(table, state, Int64(q * per_peer) + k, deadline, err, bounded)
    cute.arch.sync_threads()
    p = w % Int64(count)
    base = w * wlen
    wl = cutlass.min(wlen, nbytes - base)
    off = k * sub
    line = Int64(nodes) * slot
    for n in cutlass.range_constexpr(nodes):
        if Int32(n) != me:
            length = _clamp(_clamp(wl - Int64(n) * split, split) - off, sub)
            _copy_units(
                dst + base + Int64(n) * split + off,
                region + ag_off + p * line + Int64(n) * slot + off,
                length,
                dtype,
                vec,
            )


@cute.kernel
def _pyccl_net_all_reduce_kernel(
    table: Int64,
    state: Int64,
    err: Int64,
    region: Int64,
    src: Int64,
    dst: Int64,
    me: Int32,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    ag_off: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if nbytes >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        deadline = cute.arch.globaltimer() + timeout_ns
        count = 2 * lag + 2
        keep = count + 1
        k = Int64(bidx)
        off = k * sub
        line = Int64(nodes) * slot
        acc_t = acc_type(dtype)
        windows = (nbytes + wlen - Int64(1)) // wlen
        for it in cutlass.range(Int32(windows) + Int32(2 * lag + 1)):
            i = Int64(it)
            if i < windows:
                p = i % Int64(count)
                base = i * wlen
                wl = cutlass.min(wlen, nbytes - base)
                for n in cutlass.range_constexpr(nodes):
                    length = _clamp(_clamp(wl - Int64(n) * split, split) - off, sub)
                    _copy_units(
                        region + send_off + p * line + Int64(n) * slot + off,
                        src + base + Int64(n) * split + off,
                        length,
                        dtype,
                        vec,
                    )
                cute.arch.sync_threads()
                if tidx == 0:
                    for q in cutlass.range_constexpr(nodes - 1):
                        n = _peer_node(q, me)
                        length = _clamp(_clamp(wl - n * split, split) - off, sub)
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
                            err,
                            bounded,
                        )
            g = i - Int64(2 * lag + 1)
            if g >= Int64(0):
                _gather_window(
                    table,
                    state,
                    err,
                    region,
                    dst,
                    me,
                    g,
                    nbytes,
                    wlen,
                    split,
                    sub,
                    slot,
                    ag_off,
                    k,
                    deadline,
                    nodes,
                    per_peer,
                    dtype,
                    vec,
                    count,
                    bounded,
                )
            j = i - Int64(lag)
            if j >= Int64(0):
                if j < windows:
                    p = j % Int64(count)
                    base = j * wlen
                    wl = cutlass.min(wlen, nbytes - base)
                    if tidx == 0:
                        for q in cutlass.range_constexpr(nodes - 1):
                            _receive(
                                table,
                                state,
                                Int64(q * per_peer) + k,
                                deadline,
                                err,
                                bounded,
                            )
                    cute.arch.sync_threads()
                    mine = _clamp(_clamp(wl - Int64(me) * split, split) - off, sub)
                    bases = []
                    for n in cutlass.range_constexpr(nodes):
                        b = region + rs_off + p * line + Int64(n) * slot + off
                        if Int32(n) == me:
                            b = region + send_off + p * line + Int64(me) * slot + off
                        bases.append(b)
                    out = dst + base + Int64(me) * split + off
                    staged = region + ag_send_off + p * slot + off
                    units = Int32(mine // Int64(vec * dtype.width // 8))
                    for u in cutlass.range(tidx, units, bdim):
                        acc = reduce_vectors(
                            [vec_tensor(b, u, dtype, vec) for b in bases], acc_t, op
                        )
                        res = finish(acc, scale, acc_t, dtype, op, world_size)
                        vec_tensor(staged, u, dtype, vec).store(res)
                        vec_tensor(out, u, dtype, vec).store(res)
                    cute.arch.sync_threads()
                    if tidx == 0:
                        for q in cutlass.range_constexpr(nodes - 1):
                            _post(
                                table,
                                state,
                                Int64(q * per_peer) + k,
                                ag_off + p * line + Int64(me) * slot + off,
                                ag_send_off + p * slot + off,
                                mine,
                                True,
                                keep,
                                deadline,
                                err,
                                bounded,
                            )


@cute.kernel
def _pyccl_net_ll_all_reduce_kernel(
    table: Int64,
    state: Int64,
    counter: Int64,
    err: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    nbytes: Int64,
    ll_cap: Int64,
    ll_send: Int64,
    ll_recv: Int64,
    ll_dense: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if nbytes >= 0:
        tidx, _, _ = cute.arch.thread_idx()
        rows = (nodes - 1) * per_peer
        deadline = cute.arch.globaltimer() + timeout_ns
        epoch = M.load_i64(counter, 0) + Int64(1)
        flag = epoch & Int64(0xFFFFFFFF)
        parity = epoch & Int64(1)
        words = nbytes // Int64(4)
        line = Int64(2) * ll_cap
        send = ll_send + parity * line
        recv = region + ll_recv + parity * Int64(nodes) * line
        if tidx % WARP == 0:
            for r in cutlass.range(tidx // WARP, rows, LL_THREADS // WARP):
                _drain(table, state, Int64(r), Int64(1), 1, deadline, err, bounded)
        cute.arch.sync_threads()
        for w in cutlass.range(tidx, Int32(words), LL_THREADS):
            word = Int64(M.ld_u32(src + Int64(w) * Int64(4))) & Int64(0xFFFFFFFF)
            M.st_u64(region + send + Int64(w) * Int64(8), (flag << Int64(32)) | word)
        cute.arch.sync_threads()
        if tidx % WARP == 0:
            for r in cutlass.range(tidx // WARP, rows, LL_THREADS // WARP):
                row = Int64(r)
                per = _part(words * Int64(8), per_peer, ROW_ALIGN)
                off = cutlass.min((row % Int64(per_peer)) * per, words * Int64(8))
                part = cutlass.min(per, words * Int64(8) - off)
                if part > Int64(0):
                    _post(
                        table,
                        state,
                        row,
                        ll_recv + parity * Int64(nodes) * line + Int64(me) * line + off,
                        send + off,
                        part,
                        False,
                        1,
                        deadline,
                        err,
                        bounded,
                    )
        for w in cutlass.range(tidx, Int32(words), LL_THREADS):
            for n in cutlass.range_constexpr(nodes):
                if Int32(n) != me:
                    addr = recv + Int64(n) * line + Int64(w) * Int64(8)
                    v = M.ld_relaxed_sys_u64(addr)
                    while (v >> Int64(32)) != flag:
                        if cutlass.const_expr(bounded):
                            if cute.arch.globaltimer() > deadline:
                                M.fail(err, F.ERR_LL_TIMEOUT, Int64(n), Int64(w), v)
                        v = M.ld_relaxed_sys_u64(addr)
                    M.st_u32(
                        region + ll_dense + Int64(n) * ll_cap + Int64(w) * Int64(4),
                        Int32(v),
                    )
        cute.arch.sync_threads()
        acc_t = acc_type(dtype)
        bases = []
        for n in cutlass.range_constexpr(nodes):
            base = region + ll_dense + Int64(n) * ll_cap
            if Int32(n) == me:
                base = src
            bases.append(base)
        units = Int32(nbytes // Int64(vec * dtype.width // 8))
        for i in cutlass.range(tidx, units, LL_THREADS):
            acc = reduce_vectors(
                [vec_tensor(b, i, dtype, vec) for b in bases], acc_t, op
            )
            vec_tensor(out, i, dtype, vec).store(
                finish(acc, scale, acc_t, dtype, op, world_size)
            )
        cute.arch.sync_threads()
        if tidx == 0:
            M.store_i64(counter, 0, epoch)


@cute.jit
def _launch_exchange(
    table: Int64,
    state: Int64,
    err: Int64,
    me: Int32,
    nbytes: Int64,
    split: Int64,
    piece: Int64,
    src_off: Int64,
    dst_off: Int64,
    timeout_ns: Int64,
    phase: cutlass.Constexpr[int],
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_exchange_kernel(
        table,
        state,
        err,
        me,
        nbytes,
        split,
        piece,
        src_off,
        dst_off,
        timeout_ns,
        phase,
        nodes,
        per_peer,
        bounded,
    ).launch(grid=[1, 1, 1], block=[POST_THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _launch_reduce(
    region: Int64,
    out: Int64,
    me: Int32,
    count: Int32,
    split: Int64,
    piece: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    scale: Float64,
    nodes: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    blocks: Int32,
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_reduce_kernel(
        region,
        out,
        me,
        count,
        split,
        piece,
        send_off,
        rs_off,
        ag_send_off,
        scale,
        nodes,
        world_size,
        dtype,
        vec,
        op,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _launch_ll(
    table: Int64,
    state: Int64,
    counter: Int64,
    err: Int64,
    region: Int64,
    src: Int64,
    out: Int64,
    me: Int32,
    nbytes: Int64,
    ll_cap: Int64,
    ll_send: Int64,
    ll_recv: Int64,
    ll_dense: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_ll_all_reduce_kernel(
        table,
        state,
        counter,
        err,
        region,
        src,
        out,
        me,
        nbytes,
        ll_cap,
        ll_send,
        ll_recv,
        ll_dense,
        scale,
        timeout_ns,
        nodes,
        per_peer,
        world_size,
        dtype,
        vec,
        op,
        bounded,
    ).launch(grid=[1, 1, 1], block=[LL_THREADS, 1, 1], smem=0, stream=stream)


@cute.jit
def _launch_all_reduce(
    table: Int64,
    state: Int64,
    err: Int64,
    region: Int64,
    src: Int64,
    dst: Int64,
    me: Int32,
    nbytes: Int64,
    wlen: Int64,
    split: Int64,
    sub: Int64,
    slot: Int64,
    send_off: Int64,
    rs_off: Int64,
    ag_send_off: Int64,
    ag_off: Int64,
    scale: Float64,
    timeout_ns: Int64,
    nodes: cutlass.Constexpr[int],
    per_peer: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    op: cutlass.Constexpr[int],
    lag: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_all_reduce_kernel(
        table,
        state,
        err,
        region,
        src,
        dst,
        me,
        nbytes,
        wlen,
        split,
        sub,
        slot,
        send_off,
        rs_off,
        ag_send_off,
        ag_off,
        scale,
        timeout_ns,
        nodes,
        per_peer,
        world_size,
        dtype,
        vec,
        op,
        lag,
        bounded,
    ).launch(grid=[per_peer, 1, 1], block=[THREADS, 1, 1], smem=0, stream=stream)


@cache
def all_reduce_kernel(
    nodes: int,
    per_peer: int,
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
    lag: int,
    bounded: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_all_reduce,
            (
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i32,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                Float64(0),
                i64,
                nodes,
                per_peer,
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                lag,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, SKIP, 1, 1, 1, 1, 0, 0, 0, 0, 1.0, 0, raw_stream()),
        )


def windows(nbytes: int, nodes: int, per_peer: int, piece: int) -> tuple[int, int, int]:
    grain = nodes * per_peer * VEC_BYTES
    capacity = nodes * (piece - per_peer * VEC_BYTES)
    count = _ceil_div(nbytes, capacity)
    wlen = _round_up(_ceil_div(nbytes, count), grain)
    split = wlen // nodes
    return wlen, split, split // per_peer


def reduce_blocks(count: int) -> int:
    return max(1, min(MAX_BLOCKS, -(-count // THREADS)))


@cache
def exchange_kernel(
    phase: Phase, nodes: int, per_peer: int, bounded: bool, device: int
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_exchange,
            (
                i64,
                i64,
                i64,
                i32,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                int(phase),
                nodes,
                per_peer,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, SKIP, 0, 0, 0, 0, 0, raw_stream()),
        )


@cache
def reduce_kernel(
    nodes: int, world_size: int, dtype: torch.dtype, vec: int, op: int, device: int
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_reduce,
            (
                i64,
                i64,
                i32,
                i32,
                i64,
                i64,
                i64,
                i64,
                i64,
                Float64(0),
                nodes,
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                i32,
                compile_stream(),
            ),
            (0, 0, 0, SKIP, 0, 0, 0, 0, 0, 1.0, 1, raw_stream()),
        )


@cache
def ll_kernel(
    nodes: int,
    per_peer: int,
    world_size: int,
    dtype: torch.dtype,
    vec: int,
    op: int,
    bounded: bool,
    device: int,
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch_ll,
            (
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i64,
                i32,
                i64,
                i64,
                i64,
                i64,
                i64,
                Float64(0),
                i64,
                nodes,
                per_peer,
                world_size,
                CUTE_DTYPES[dtype],
                vec,
                op,
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, 0, 0, 0, SKIP, 0, 0, 0, 0, 1.0, 0, raw_stream()),
        )
