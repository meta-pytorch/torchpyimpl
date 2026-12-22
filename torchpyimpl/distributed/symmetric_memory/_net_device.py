# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm

from torchpyimpl.distributed.symmetric_memory._net import (
    CQ,
    CQ_CI,
    CQ_DBREC,
    CQ_LOG,
    CQ_MASK,
    CQ_NUM,
    CQ_PI,
    DB,
    FIELDS,
    LKEY,
    LOCAL,
    PI,
    QPN,
    RCQ,
    RCQ_CI,
    RCQ_DBREC,
    RCQ_LOG,
    RCQ_MASK,
    REMOTE,
    RKEY,
    RQ_DBREC,
    RQ_PI,
    SQ,
    SQ_DBREC,
    SQ_DONE,
    SQ_MASK,
    SQ_NUM,
    STATE,
)


GMEM = cutlass.AddressSpace.gmem
OP_RDMA_WRITE: int = 0x08
OP_RDMA_WRITE_IMM: int = 0x09
CQ_UPDATE: int = 0x08
CQE_INVALID: int = 0xF
CQE_REQ_ERR: int = 13
CQE_RESP_ERR: int = 14
MAX_WQE_BYTES: int = 1 << 30
STOPPED: int = -1
CHECK_EVERY: int = 256
ERROR_CQE: int = 1
ERROR_WORDS: int = 4


def _ptr(addr: Any, dtype: Any = Int64) -> Any:
    return cute.make_ptr(dtype, addr, GMEM)


def load_i64(base: Int64, index: Any) -> Int64:
    return cute.arch.load((_ptr(base) + index).llvm_ptr, Int64)


def store_i64(base: Int64, index: Any, value: Int64) -> None:
    cute.arch.store((_ptr(base) + index).llvm_ptr, value)


def field(table: Int64, row: Int64, name: int) -> Int64:
    return load_i64(table, row * Int64(FIELDS) + Int64(name))


def bswap32(x: Int32) -> Int32:
    return Int32(llvm.intr_bswap(Int32(x).ir_value()))


def be32(x: Int64) -> Int64:
    return Int64(bswap32(Int32(x & Int64(0xFFFFFFFF)))) & Int64(0xFFFFFFFF)


def be64(x: Int64) -> Int64:
    return (be32(x) << Int64(32)) | be32(x >> Int64(32))


def st_u64(addr: Int64, value: Int64) -> None:
    cute.arch.store(_ptr(addr).llvm_ptr, Int64(value))


def st_sys_u32(addr: Int64, value: Int32) -> None:
    cute.arch.store(
        _ptr(addr, Int32).llvm_ptr, Int32(value), sem="relaxed", scope="sys"
    )


def ld_sys_u64(addr: Int64) -> Int64:
    return cute.arch.load(_ptr(addr).llvm_ptr, Int64, sem="relaxed", scope="sys")


def st_mmio_u64(addr: Int64, value: Int64) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(), Int64(value).ir_value()],
        "st.mmio.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@cute.jit
def _fail(error: Int64, cq: Int64, opcode: Int64, syndrome: Int64) -> None:
    if error != Int64(0):
        words = _ptr(error)
        for i, value in enumerate((Int64(ERROR_CQE), cq, opcode, syndrome)):
            cute.arch.store((words + i).llvm_ptr, value, sem="relaxed", scope="sys")
        cute.arch.fence_acq_rel_sys()
    llvm.intr_trap()


@cute.jit
def _write_wqe(
    sq: Int64,
    sq_mask: Int64,
    index: Int64,
    qpn: Int64,
    opcode: cutlass.Constexpr[int],
    flags: Int64,
    remote: Int64,
    rkey: Int64,
    local: Int64,
    lkey: Int64,
    nbytes: Int64,
) -> None:
    wqe = sq + ((index & sq_mask) << Int64(6))
    segments = Int64(3)
    if nbytes == Int64(0):
        segments = Int64(2)
    opmod = be32(((index & Int64(0xFFFF)) << Int64(8)) | Int64(opcode))
    qpn_ds = be32((qpn << Int64(8)) | segments)
    st_u64(wqe, (qpn_ds << Int64(32)) | opmod)
    st_u64(wqe + Int64(8), flags << Int64(24))
    st_u64(wqe + Int64(16), be64(remote))
    st_u64(wqe + Int64(24), be32(rkey))
    st_u64(wqe + Int64(32), (be32(lkey) << Int64(32)) | be32(nbytes))
    st_u64(wqe + Int64(40), be64(local))


def _ring(sq_dbrec: Int64, db: Int64, qpn: Int64, pi: Int64) -> None:
    cute.arch.fence_acq_rel_sys()
    st_sys_u32(sq_dbrec, bswap32(Int32(pi & Int64(0xFFFF))))
    cute.arch.fence_acq_rel_sys()
    st_mmio_u64(
        db,
        (be32(qpn << Int64(8)) << Int64(32)) | be32((pi & Int64(0xFFFF)) << Int64(8)),
    )


@cute.jit
def _poll(
    cq: Int64,
    cq_mask: Int64,
    cq_log: Int64,
    cq_dbrec: Int64,
    ci: Int64,
    abort_flag: Int64,
    deadline: Int64,
    error: Int64,
) -> Int64:
    cqe = cq + ((ci & cq_mask) << Int64(6))
    owner = (ci >> cq_log) & Int64(1)
    tail = ld_sys_u64(cqe + Int64(56))
    op_own = (tail >> Int64(56)) & Int64(0xFF)
    spins = Int32(0)
    aborted = Int32(0)
    while (
        ((op_own >> Int64(4)) == Int64(CQE_INVALID)) | ((op_own & Int64(1)) != owner)
    ) & (aborted == Int32(0)):
        spins = spins + Int32(1)
        if spins & Int32(CHECK_EVERY - 1) == Int32(0):
            aborted = cute.arch.load(
                _ptr(abort_flag, Int32).llvm_ptr, Int32, sem="relaxed", scope="sys"
            )
            if deadline > Int64(0) and cute.arch.globaltimer() > deadline:
                llvm.intr_trap()
        tail = ld_sys_u64(cqe + Int64(56))
        op_own = (tail >> Int64(56)) & Int64(0xFF)
    result = Int64(STOPPED)
    if aborted == Int32(0):
        opcode = op_own >> Int64(4)
        if (opcode == Int64(CQE_REQ_ERR)) | (opcode == Int64(CQE_RESP_ERR)):
            _fail(error, cq, opcode, ld_sys_u64(cqe + Int64(48)))
        st_sys_u32(cq_dbrec, bswap32(Int32((ci + Int64(1)) & Int64(0xFFFFFF))))
        result = tail
    return result


def _completed(tail: Int64, sq_done: Int64) -> Int64:
    high = ((tail >> Int64(32)) & Int64(0xFF)) << Int64(8)
    low = (tail >> Int64(40)) & Int64(0xFF)
    counter = high | low
    return sq_done + (((counter + Int64(1)) - sq_done) & Int64(0xFFFF))


@cute.jit
def drain(
    table: Int64,
    state: Int64,
    row: Int64,
    need: Int64,
    keep: Int64,
    abort_flag: Int64,
    deadline: Int64,
    error: Int64,
) -> Int32:
    s = row * Int64(STATE)
    cq = field(table, row, CQ)
    cq_mask = field(table, row, CQ_MASK)
    cq_log = field(table, row, CQ_LOG)
    cq_num = field(table, row, CQ_NUM)
    cq_dbrec = field(table, row, CQ_DBREC)
    sq_num = field(table, row, SQ_NUM)
    pi = load_i64(state, s + Int64(PI))
    sq_done = load_i64(state, s + Int64(SQ_DONE))
    cq_pi = load_i64(state, s + Int64(CQ_PI))
    cq_ci = load_i64(state, s + Int64(CQ_CI))
    live = Int32(1)
    while (live != Int32(0)) & (
        (pi + need - sq_done > sq_num)
        | (cq_pi + Int64(1) - cq_ci > cq_num)
        | (cq_pi - cq_ci > keep)
    ):
        tail = _poll(cq, cq_mask, cq_log, cq_dbrec, cq_ci, abort_flag, deadline, error)
        if tail == Int64(STOPPED):
            live = Int32(0)
        else:
            sq_done = _completed(tail, sq_done)
            cq_ci = cq_ci + Int64(1)
    store_i64(state, s + Int64(SQ_DONE), sq_done)
    store_i64(state, s + Int64(CQ_CI), cq_ci)
    return live


@cute.jit
def put(
    table: Int64,
    state: Int64,
    row: Int64,
    remote_off: Int64,
    local_off: Int64,
    nbytes: Int64,
    abort_flag: Int64,
    deadline: Int64,
    error: Int64,
    signal: cutlass.Constexpr[bool],
    keep: cutlass.Constexpr[int] = 0,
) -> Int32:
    count = cutlass.max(
        (nbytes + Int64(MAX_WQE_BYTES - 1)) // Int64(MAX_WQE_BYTES), Int64(1)
    )
    live = drain(table, state, row, count, Int64(keep), abort_flag, deadline, error)
    if live != Int32(0):
        s = row * Int64(STATE)
        sq = field(table, row, SQ)
        sq_mask = field(table, row, SQ_MASK)
        qpn = field(table, row, QPN)
        remote = field(table, row, REMOTE) + remote_off
        rkey = field(table, row, RKEY)
        local = field(table, row, LOCAL) + local_off
        lkey = field(table, row, LKEY)
        pi = load_i64(state, s + Int64(PI))
        for c in cutlass.range(count - Int64(1)):
            off = Int64(c) * Int64(MAX_WQE_BYTES)
            _write_wqe(
                sq,
                sq_mask,
                pi,
                qpn,
                OP_RDMA_WRITE,
                Int64(0),
                remote + off,
                rkey,
                local + off,
                lkey,
                Int64(MAX_WQE_BYTES),
            )
            pi = pi + Int64(1)
        off = (count - Int64(1)) * Int64(MAX_WQE_BYTES)
        last = cutlass.max(nbytes - off, Int64(0))
        _write_wqe(
            sq,
            sq_mask,
            pi,
            qpn,
            OP_RDMA_WRITE_IMM if cutlass.const_expr(signal) else OP_RDMA_WRITE,
            Int64(CQ_UPDATE),
            remote + off,
            rkey,
            local + off,
            lkey,
            last,
        )
        pi = pi + Int64(1)
        _ring(field(table, row, SQ_DBREC), field(table, row, DB), qpn, pi)
        store_i64(state, s + Int64(PI), pi)
        store_i64(state, s + Int64(CQ_PI), load_i64(state, s + Int64(CQ_PI)) + Int64(1))
    return live


@cute.jit
def flush(
    table: Int64,
    state: Int64,
    row: Int64,
    abort_flag: Int64,
    deadline: Int64,
    error: Int64,
) -> Int32:
    return drain(table, state, row, Int64(0), Int64(0), abort_flag, deadline, error)


@cute.jit
def wait_signal(
    table: Int64,
    state: Int64,
    row: Int64,
    abort_flag: Int64,
    deadline: Int64,
    error: Int64,
) -> Int32:
    s = row * Int64(STATE)
    ci = load_i64(state, s + Int64(RCQ_CI))
    tail = _poll(
        field(table, row, RCQ),
        field(table, row, RCQ_MASK),
        field(table, row, RCQ_LOG),
        field(table, row, RCQ_DBREC),
        ci,
        abort_flag,
        deadline,
        error,
    )
    cute.arch.fence_acq_rel_sys()
    live = Int32(0)
    if tail != Int64(STOPPED):
        rq_pi = load_i64(state, s + Int64(RQ_PI)) + Int64(1)
        st_sys_u32(field(table, row, RQ_DBREC), bswap32(Int32(rq_pi & Int64(0xFFFF))))
        store_i64(state, s + Int64(RCQ_CI), ci + Int64(1))
        store_i64(state, s + Int64(RQ_PI), rq_pi)
        live = Int32(1)
    return live
