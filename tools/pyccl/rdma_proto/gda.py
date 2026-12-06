# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import mmap

import cutlass
import cutlass.cute as cute
import ibverbs as ib
import torch
from cuda.bindings import driver as cu
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, T
from ibverbs import cuda as ibcuda


GMEM = cute.AddressSpace.gmem
ACCESS = (
    ib.AccessFlags.LOCAL_WRITE
    | ib.AccessFlags.REMOTE_WRITE
    | ib.AccessFlags.REMOTE_READ
    | ib.AccessFlags.REMOTE_ATOMIC
)
PAGE = mmap.PAGESIZE
OP_RDMA_WRITE = 0x08
OP_ATOMIC_FA = 0x12
OP_RDMA_WRITE_IMM = 0x09
CQE_RESP_WR_IMM = 1
CQ_UPDATE = 0x08
CQE_INVALID = 0xF
CQE_REQ_ERR = 13
CQE_RESP_ERR = 14

(
    F_SQ,
    F_SQ_MASK,
    F_SQ_NUM,
    F_QPN,
    F_SQ_DBREC,
    F_DB,
    F_CQ,
    F_CQ_MASK,
    F_CQ_LOG,
    F_CQ_NUM,
    F_CQ_DBREC,
    F_RADDR,
    F_RKEY,
    F_LADDR,
    F_LKEY,
    F_SIG_RADDR,
    F_SIG_RKEY,
    F_FETCH,
    F_FETCH_LKEY,
    F_LL_RADDR,
    F_LL_RKEY,
    F_LL_LADDR,
    F_LL_LKEY,
    F_LL_RECV_LOCAL,
    F_RQ_DBREC,
    F_RQ_NUM,
    F_RCQ,
    F_RCQ_MASK,
    F_RCQ_LOG,
    F_RCQ_DBREC,
) = range(30)
FIELDS = 32
S_PI, S_SQ_DONE, S_CQ_PI, S_CQ_CI, S_SENT, S_RQ_PI, S_RCQ_CI = range(7)
STATE = 8
INLINE = 0x80000000
ERR_TIMEOUT_CQ, ERR_CQE, ERR_TIMEOUT_SIGNAL = 1, 2, 3


def _asm(ptx, cons, *vals, res=None, loc=None, ip=None):
    return llvm.inline_asm(
        res,
        [v.ir_value(loc=loc, ip=ip) for v in vals],
        ptx,
        cons,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_u64(addr, val, *, loc=None, ip=None):
    _asm("st.global.u64 [$0], $1;", "l,l", Int64(addr), Int64(val), loc=loc, ip=ip)


@dsl_user_op
def st_relaxed_sys_u64(addr, val, *, loc=None, ip=None):
    _asm(
        "st.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        Int64(addr),
        Int64(val),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_relaxed_sys_u32(addr, val, *, loc=None, ip=None):
    _asm(
        "st.relaxed.sys.global.u32 [$0], $1;",
        "l,r",
        Int64(addr),
        Int32(val),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_mmio_u64(addr, val, *, loc=None, ip=None):
    _asm(
        "st.mmio.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        Int64(addr),
        Int64(val),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_relaxed_sys_u64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            "ld.relaxed.sys.global.u64 $0, [$1];",
            "=l,l",
            Int64(addr),
            res=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_acquire_sys_u64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            "ld.acquire.sys.global.u64 $0, [$1];",
            "=l,l",
            Int64(addr),
            res=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_i32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            "ld.global.nc.u32 $0, [$1];",
            "=r,l",
            Int64(addr),
            res=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_i32(addr, val, *, loc=None, ip=None):
    _asm("st.global.u32 [$0], $1;", "l,r", Int64(addr), Int32(val), loc=loc, ip=ip)


@dsl_user_op
def add_bf16x2(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            "{ .reg .f32 a0, a1, b0, b1; .reg .b32 t;"
            " and.b32 t, $1, 0xFFFF0000; mov.b32 a1, t; shl.b32 t, $1, 16; mov.b32 a0, t;"
            " and.b32 t, $2, 0xFFFF0000; mov.b32 b1, t; shl.b32 t, $2, 16; mov.b32 b0, t;"
            " add.rn.f32 a0, a0, b0; add.rn.f32 a1, a1, b1; cvt.rn.bf16x2.f32 $0, a1, a0; }",
            "=r,r,r",
            Int32(a),
            Int32(b),
            res=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_f32(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            "{ .reg .f32 a0, b0; mov.b32 a0, $1; mov.b32 b0, $2; add.rn.f32 a0, a0, b0; mov.b32 $0, a0; }",
            "=r,r,r",
            Int32(a),
            Int32(b),
            res=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bswap32(x, *, loc=None, ip=None):
    return Int32(
        _asm(
            "prmt.b32 $0, $1, 0, 0x0123;", "=r,r", Int32(x), res=T.i32(), loc=loc, ip=ip
        )
    )


@cute.jit
def u32be(x: Int64) -> Int64:
    return Int64(bswap32(Int32(x & Int64(0xFFFFFFFF)))) & Int64(0xFFFFFFFF)


@cute.jit
def be64(x: Int64) -> Int64:
    return (u32be(x) << Int64(32)) | u32be(x >> Int64(32))


@cute.jit
def load_i64(base: Int64, index) -> Int64:
    return cute.arch.load((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, Int64)


@cute.jit
def store_i64(base: Int64, index, value: Int64) -> None:
    cute.arch.store((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, value)


@cute.jit
def fail(err: Int64, code: cutlass.Constexpr[int], a: Int64, b: Int64) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    st_relaxed_sys_u64(err + Int64(24), Int64(tidx))
    st_relaxed_sys_u64(err + Int64(8), a)
    st_relaxed_sys_u64(err + Int64(16), b)
    cute.arch.fence_acq_rel_sys()
    st_relaxed_sys_u64(err, Int64(code))
    cute.arch.fence_acq_rel_sys()
    llvm.intr_trap()


@cute.jit
def wqe_ctrl(
    wqe: Int64,
    idx: Int64,
    qpn: Int64,
    opcode: cutlass.Constexpr[int],
    ds: cutlass.Constexpr[int],
    flags: Int64,
) -> None:
    opmod = u32be(((idx & Int64(0xFFFF)) << Int64(8)) | Int64(opcode))
    qpn_ds = u32be((qpn << Int64(8)) | Int64(ds))
    st_u64(wqe, (qpn_ds << Int64(32)) | opmod)
    st_u64(wqe + Int64(8), flags << Int64(24))


@cute.jit
def wqe_write(
    sq: Int64,
    sq_mask: Int64,
    idx: Int64,
    qpn: Int64,
    flags: Int64,
    raddr: Int64,
    rkey: Int64,
    laddr: Int64,
    lkey: Int64,
    nbytes: Int64,
) -> None:
    wqe = sq + ((idx & sq_mask) << Int64(6))
    wqe_ctrl(wqe, idx, qpn, OP_RDMA_WRITE, 3, flags)
    st_u64(wqe + Int64(16), be64(raddr))
    st_u64(wqe + Int64(24), u32be(rkey))
    st_u64(wqe + Int64(32), (u32be(lkey) << Int64(32)) | u32be(nbytes))
    st_u64(wqe + Int64(40), be64(laddr))


@cute.jit
def wqe_write_imm(
    sq: Int64,
    sq_mask: Int64,
    idx: Int64,
    qpn: Int64,
    flags: Int64,
    raddr: Int64,
    rkey: Int64,
    laddr: Int64,
    lkey: Int64,
    nbytes: Int64,
    imm: Int64,
) -> None:
    wqe = sq + ((idx & sq_mask) << Int64(6))
    opmod = u32be(((idx & Int64(0xFFFF)) << Int64(8)) | Int64(OP_RDMA_WRITE_IMM))
    qpn_ds = u32be((qpn << Int64(8)) | Int64(3))
    st_u64(wqe, (qpn_ds << Int64(32)) | opmod)
    st_u64(wqe + Int64(8), (u32be(imm) << Int64(32)) | (flags << Int64(24)))
    st_u64(wqe + Int64(16), be64(raddr))
    st_u64(wqe + Int64(24), u32be(rkey))
    st_u64(wqe + Int64(32), (u32be(lkey) << Int64(32)) | u32be(nbytes))
    st_u64(wqe + Int64(40), be64(laddr))


@cute.jit
def wqe_fetch_add(
    sq: Int64,
    sq_mask: Int64,
    idx: Int64,
    qpn: Int64,
    flags: Int64,
    raddr: Int64,
    rkey: Int64,
    laddr: Int64,
    lkey: Int64,
    add: Int64,
) -> None:
    wqe = sq + ((idx & sq_mask) << Int64(6))
    wqe_ctrl(wqe, idx, qpn, OP_ATOMIC_FA, 4, flags)
    st_u64(wqe + Int64(16), be64(raddr))
    st_u64(wqe + Int64(24), u32be(rkey))
    st_u64(wqe + Int64(32), be64(add))
    st_u64(wqe + Int64(40), be64(add))
    st_u64(wqe + Int64(48), (u32be(lkey) << Int64(32)) | u32be(Int64(8)))
    st_u64(wqe + Int64(56), be64(laddr))


@cute.jit
def wqe_write_inline8(
    sq: Int64,
    sq_mask: Int64,
    idx: Int64,
    qpn: Int64,
    flags: Int64,
    raddr: Int64,
    rkey: Int64,
    value: Int64,
) -> None:
    wqe = sq + ((idx & sq_mask) << Int64(6))
    wqe_ctrl(wqe, idx, qpn, OP_RDMA_WRITE, 3, flags)
    st_u64(wqe + Int64(16), be64(raddr))
    st_u64(wqe + Int64(24), u32be(rkey))
    st_u64(
        wqe + Int64(32),
        ((value & Int64(0xFFFFFFFF)) << Int64(32)) | u32be(Int64(INLINE | 8)),
    )
    st_u64(wqe + Int64(40), (value >> Int64(32)) & Int64(0xFFFFFFFF))


@cute.jit
def post_signal(
    sq: Int64,
    sq_mask: Int64,
    idx: Int64,
    qpn: Int64,
    raddr: Int64,
    rkey: Int64,
    fetch: Int64,
    fetch_lkey: Int64,
    value: Int64,
    mode: Int32,
) -> None:
    if mode == Int32(0):
        wqe_fetch_add(
            sq,
            sq_mask,
            idx,
            qpn,
            Int64(CQ_UPDATE),
            raddr,
            rkey,
            fetch,
            fetch_lkey,
            Int64(1),
        )
    else:
        wqe_write_inline8(sq, sq_mask, idx, qpn, Int64(CQ_UPDATE), raddr, rkey, value)


@cute.jit
def ring(sq_dbrec: Int64, db: Int64, qpn: Int64, pi: Int64) -> None:
    cute.arch.fence_acq_rel_sys()
    st_relaxed_sys_u32(sq_dbrec, bswap32(Int32(pi & Int64(0xFFFF))))
    cute.arch.fence_acq_rel_sys()
    st_mmio_u64(
        db,
        (u32be(qpn << Int64(8)) << Int64(32)) | u32be((pi & Int64(0xFFFF)) << Int64(8)),
    )


@cute.jit
def poll_one(
    cq: Int64,
    cq_mask: Int64,
    cq_log: Int64,
    cq_dbrec: Int64,
    ci: Int64,
    sq_done: Int64,
    deadline: Int64,
    err: Int64,
) -> Int64:
    cqe = cq + ((ci & cq_mask) << Int64(6))
    owner = (ci >> cq_log) & Int64(1)
    tail = ld_relaxed_sys_u64(cqe + Int64(56))
    op_own = (tail >> Int64(56)) & Int64(0xFF)
    while ((op_own >> Int64(4)) == Int64(CQE_INVALID)) or (
        (op_own & Int64(1)) != owner
    ):
        if cute.arch.globaltimer() > deadline:
            fail(err, ERR_TIMEOUT_CQ, ci, tail)
        tail = ld_relaxed_sys_u64(cqe + Int64(56))
        op_own = (tail >> Int64(56)) & Int64(0xFF)
    opcode = op_own >> Int64(4)
    if opcode == Int64(CQE_REQ_ERR) or opcode == Int64(CQE_RESP_ERR):
        fail(err, ERR_CQE, opcode, ld_relaxed_sys_u64(cqe + Int64(48)))
    st_relaxed_sys_u32(cq_dbrec, bswap32(Int32((ci + Int64(1)) & Int64(0xFFFFFF))))
    wc = (((tail >> Int64(32)) & Int64(0xFF)) << Int64(8)) | (
        (tail >> Int64(40)) & Int64(0xFF)
    )
    return sq_done + (((wc + Int64(1)) - sq_done) & Int64(0xFFFF))


@cute.jit
def wait_at_least(addr: Int64, target: Int64, deadline: Int64, err: Int64) -> None:
    while ld_acquire_sys_u64(addr) < target:
        if cute.arch.globaltimer() > deadline:
            fail(err, ERR_TIMEOUT_SIGNAL, target, ld_acquire_sys_u64(addr))


@cute.kernel
def put_kernel(
    table: Int64,
    state: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    rounds: Int32,
    mode: Int32,
    timeout_ns: Int64,
    err: Int64,
    dbg: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx % 32 == 0 and tidx // 32 < nq:
        q = Int64(tidx // 32)
        t0 = cute.arch.globaltimer()
        row = q * Int64(FIELDS)
        deadline = cute.arch.globaltimer() + timeout_ns
        sq = load_i64(table, row + F_SQ)
        sq_mask = load_i64(table, row + F_SQ_MASK)
        sq_num = load_i64(table, row + F_SQ_NUM)
        qpn = load_i64(table, row + F_QPN)
        sq_dbrec = load_i64(table, row + F_SQ_DBREC)
        db = load_i64(table, row + F_DB)
        cq = load_i64(table, row + F_CQ)
        cq_mask = load_i64(table, row + F_CQ_MASK)
        cq_log = load_i64(table, row + F_CQ_LOG)
        cq_num = load_i64(table, row + F_CQ_NUM)
        cq_dbrec = load_i64(table, row + F_CQ_DBREC)
        raddr = load_i64(table, row + F_RADDR) + q * nbytes
        rkey = load_i64(table, row + F_RKEY)
        laddr = load_i64(table, row + F_LADDR) + q * nbytes
        lkey = load_i64(table, row + F_LKEY)
        sig_raddr = load_i64(table, row + F_SIG_RADDR) + q * Int64(8)
        sig_rkey = load_i64(table, row + F_SIG_RKEY)
        fetch = load_i64(table, row + F_FETCH) + q * Int64(8)
        fetch_lkey = load_i64(table, row + F_FETCH_LKEY)
        srow = q * Int64(STATE)
        pi = load_i64(state, srow + S_PI)
        sq_done = load_i64(state, srow + S_SQ_DONE)
        cq_pi = load_i64(state, srow + S_CQ_PI)
        cq_ci = load_i64(state, srow + S_CQ_CI)
        sent = load_i64(state, srow + S_SENT)
        count = (nbytes + chunk - Int64(1)) // chunk
        need = count + Int64(1)
        for _r in cutlass.range(rounds):
            while (pi + need - sq_done > sq_num) or (cq_pi + Int64(1) - cq_ci > cq_num):
                sq_done = poll_one(
                    cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
                )
                cq_ci = cq_ci + Int64(1)
            for c in cutlass.range(count):
                off = Int64(c) * chunk
                wqe_write(
                    sq,
                    sq_mask,
                    pi,
                    qpn,
                    Int64(0),
                    raddr + off,
                    rkey,
                    laddr + off,
                    lkey,
                    cutlass.min(chunk, nbytes - off),
                )
                pi = pi + Int64(1)
            sent = sent + Int64(1)
            post_signal(
                sq, sq_mask, pi, qpn, sig_raddr, sig_rkey, fetch, fetch_lkey, sent, mode
            )
            pi = pi + Int64(1)
            cq_pi = cq_pi + Int64(1)
            ring(sq_dbrec, db, qpn, pi)
        while cq_ci != cq_pi:
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        store_i64(state, srow + S_PI, pi)
        store_i64(state, srow + S_SQ_DONE, sq_done)
        store_i64(state, srow + S_CQ_PI, cq_pi)
        store_i64(state, srow + S_CQ_CI, cq_ci)
        store_i64(state, srow + S_SENT, sent)
        store_i64(dbg, q * Int64(2), t0)
        store_i64(dbg, q * Int64(2) + Int64(1), cute.arch.globaltimer())


@cute.kernel
def wait_kernel(
    sig: Int64,
    nq: Int32,
    target: Int64,
    floor: Int64,
    timeout_ns: Int64,
    err: Int64,
    dbg: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < nq:
        t0 = cute.arch.globaltimer()
        deadline = t0 + timeout_ns
        addr = sig + Int64(tidx) * Int64(8)
        seen = floor
        drops = Int64(0)
        v = ld_acquire_sys_u64(addr)
        if v < seen:
            drops = drops + Int64(1)
        seen = cutlass.max(seen, v)
        while v < target and cute.arch.globaltimer() <= deadline:
            v = ld_acquire_sys_u64(addr)
            if v < seen:
                drops = drops + Int64(1)
            seen = cutlass.max(seen, v)
        if v < target:
            st_relaxed_sys_u64(err + Int64(8), target)
            st_relaxed_sys_u64(err + Int64(16), v)
            st_relaxed_sys_u64(err + Int64(24), Int64(tidx))
            st_relaxed_sys_u64(err + Int64(32), seen)
            cute.arch.fence_acq_rel_sys()
            st_relaxed_sys_u64(err, Int64(ERR_TIMEOUT_SIGNAL))
        store_i64(dbg, Int64(64) + Int64(tidx) * Int64(2), t0)
        store_i64(dbg, Int64(65) + Int64(tidx) * Int64(2), cute.arch.globaltimer())
        store_i64(dbg, Int64(96) + Int64(tidx), drops)


@cute.kernel
def exchange_kernel(
    table: Int64,
    state: Int64,
    sig: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    roff: Int64,
    target: Int64,
    timeout_ns: Int64,
    err: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx % 32 == 0 and tidx // 32 < nq:
        q = Int64(tidx // 32)
        row = q * Int64(FIELDS)
        deadline = cute.arch.globaltimer() + timeout_ns
        sq = load_i64(table, row + F_SQ)
        sq_mask = load_i64(table, row + F_SQ_MASK)
        sq_num = load_i64(table, row + F_SQ_NUM)
        qpn = load_i64(table, row + F_QPN)
        sq_dbrec = load_i64(table, row + F_SQ_DBREC)
        db = load_i64(table, row + F_DB)
        cq = load_i64(table, row + F_CQ)
        cq_mask = load_i64(table, row + F_CQ_MASK)
        cq_log = load_i64(table, row + F_CQ_LOG)
        cq_num = load_i64(table, row + F_CQ_NUM)
        cq_dbrec = load_i64(table, row + F_CQ_DBREC)
        nqs = Int64(nq)
        per_qp = (
            (((nbytes + nqs - Int64(1)) // nqs) + Int64(15)) // Int64(16) * Int64(16)
        )
        off = cutlass.min(q * per_qp, nbytes)
        length = cutlass.min(per_qp, nbytes - off)
        raddr = load_i64(table, row + F_RADDR) + roff + off
        rkey = load_i64(table, row + F_RKEY)
        laddr = load_i64(table, row + F_LADDR) + off
        lkey = load_i64(table, row + F_LKEY)
        sig_raddr = load_i64(table, row + F_SIG_RADDR) + q * Int64(8)
        sig_rkey = load_i64(table, row + F_SIG_RKEY)
        fetch = load_i64(table, row + F_FETCH) + q * Int64(8)
        fetch_lkey = load_i64(table, row + F_FETCH_LKEY)
        srow = q * Int64(STATE)
        pi = load_i64(state, srow + S_PI)
        sq_done = load_i64(state, srow + S_SQ_DONE)
        cq_pi = load_i64(state, srow + S_CQ_PI)
        cq_ci = load_i64(state, srow + S_CQ_CI)
        count = (length + chunk - Int64(1)) // chunk
        while (pi + count + Int64(1) - sq_done > sq_num) or (
            cq_pi + Int64(1) - cq_ci > cq_num
        ):
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        for c in cutlass.range(count):
            o = Int64(c) * chunk
            wqe_write(
                sq,
                sq_mask,
                pi,
                qpn,
                Int64(0),
                raddr + o,
                rkey,
                laddr + o,
                lkey,
                cutlass.min(chunk, length - o),
            )
            pi = pi + Int64(1)
        wqe_fetch_add(
            sq,
            sq_mask,
            pi,
            qpn,
            Int64(CQ_UPDATE),
            sig_raddr,
            sig_rkey,
            fetch,
            fetch_lkey,
            Int64(1),
        )
        pi = pi + Int64(1)
        cq_pi = cq_pi + Int64(1)
        ring(sq_dbrec, db, qpn, pi)
        wait_at_least(sig + q * Int64(8), target, deadline, err)
        while cq_ci != cq_pi:
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        store_i64(state, srow + S_PI, pi)
        store_i64(state, srow + S_SQ_DONE, sq_done)
        store_i64(state, srow + S_CQ_PI, cq_pi)
        store_i64(state, srow + S_CQ_CI, cq_ci)


@cute.kernel
def exchange_imm_kernel(
    table: Int64,
    state: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    roff: Int64,
    timeout_ns: Int64,
    err: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx % 32 == 0 and tidx // 32 < nq:
        q = Int64(tidx // 32)
        row = q * Int64(FIELDS)
        deadline = cute.arch.globaltimer() + timeout_ns
        sq = load_i64(table, row + F_SQ)
        sq_mask = load_i64(table, row + F_SQ_MASK)
        sq_num = load_i64(table, row + F_SQ_NUM)
        qpn = load_i64(table, row + F_QPN)
        sq_dbrec = load_i64(table, row + F_SQ_DBREC)
        db = load_i64(table, row + F_DB)
        cq = load_i64(table, row + F_CQ)
        cq_mask = load_i64(table, row + F_CQ_MASK)
        cq_log = load_i64(table, row + F_CQ_LOG)
        cq_num = load_i64(table, row + F_CQ_NUM)
        cq_dbrec = load_i64(table, row + F_CQ_DBREC)
        rq_dbrec = load_i64(table, row + F_RQ_DBREC)
        rcq = load_i64(table, row + F_RCQ)
        rcq_mask = load_i64(table, row + F_RCQ_MASK)
        rcq_log = load_i64(table, row + F_RCQ_LOG)
        rcq_dbrec = load_i64(table, row + F_RCQ_DBREC)
        nqs = Int64(nq)
        per_qp = (
            (((nbytes + nqs - Int64(1)) // nqs) + Int64(15)) // Int64(16) * Int64(16)
        )
        off = cutlass.min(q * per_qp, nbytes)
        length = cutlass.min(per_qp, nbytes - off)
        raddr = load_i64(table, row + F_RADDR) + roff + off
        rkey = load_i64(table, row + F_RKEY)
        laddr = load_i64(table, row + F_LADDR) + off
        lkey = load_i64(table, row + F_LKEY)
        srow = q * Int64(STATE)
        pi = load_i64(state, srow + S_PI)
        sq_done = load_i64(state, srow + S_SQ_DONE)
        cq_pi = load_i64(state, srow + S_CQ_PI)
        cq_ci = load_i64(state, srow + S_CQ_CI)
        rq_pi = load_i64(state, srow + S_RQ_PI)
        rcq_ci = load_i64(state, srow + S_RCQ_CI)
        count = cutlass.max((length + chunk - Int64(1)) // chunk, Int64(1))
        while (pi + count - sq_done > sq_num) or (cq_pi + Int64(1) - cq_ci > cq_num):
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        for c in cutlass.range(count - Int64(1)):
            o = Int64(c) * chunk
            wqe_write(
                sq, sq_mask, pi, qpn, Int64(0), raddr + o, rkey, laddr + o, lkey, chunk
            )
            pi = pi + Int64(1)
        o = (count - Int64(1)) * chunk
        wqe_write_imm(
            sq,
            sq_mask,
            pi,
            qpn,
            Int64(CQ_UPDATE),
            raddr + o,
            rkey,
            laddr + o,
            lkey,
            cutlass.max(length - o, Int64(0)),
            Int64(0),
        )
        pi = pi + Int64(1)
        cq_pi = cq_pi + Int64(1)
        ring(sq_dbrec, db, qpn, pi)
        poll_one(rcq, rcq_mask, rcq_log, rcq_dbrec, rcq_ci, Int64(0), deadline, err)
        rcq_ci = rcq_ci + Int64(1)
        rq_pi = rq_pi + Int64(1)
        st_relaxed_sys_u32(rq_dbrec, bswap32(Int32(rq_pi & Int64(0xFFFF))))
        while cq_ci != cq_pi:
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        store_i64(state, srow + S_PI, pi)
        store_i64(state, srow + S_SQ_DONE, sq_done)
        store_i64(state, srow + S_CQ_PI, cq_pi)
        store_i64(state, srow + S_CQ_CI, cq_ci)
        store_i64(state, srow + S_RQ_PI, rq_pi)
        store_i64(state, srow + S_RCQ_CI, rcq_ci)


@cute.kernel
def ll_allreduce_kernel(
    table: Int64,
    state: Int64,
    x: Int64,
    out: Int64,
    nwords: Int64,
    nq: Int32,
    slot: Int64,
    epoch: Int64,
    timeout_ns: Int64,
    err: Int64,
    is_bf16: cutlass.Constexpr[bool],
):
    tidx, _, _ = cute.arch.thread_idx()
    deadline = cute.arch.globaltimer() + timeout_ns
    if tidx % 32 == 0 and tidx // 32 < nq:
        q = Int64(tidx // 32)
        row = q * Int64(FIELDS)
        srow = q * Int64(STATE)
        cq = load_i64(table, row + F_CQ)
        cq_mask = load_i64(table, row + F_CQ_MASK)
        cq_log = load_i64(table, row + F_CQ_LOG)
        cq_dbrec = load_i64(table, row + F_CQ_DBREC)
        sq_done = load_i64(state, srow + S_SQ_DONE)
        cq_pi = load_i64(state, srow + S_CQ_PI)
        cq_ci = load_i64(state, srow + S_CQ_CI)
        while cq_pi - cq_ci > Int64(1):
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        store_i64(state, srow + S_SQ_DONE, sq_done)
        store_i64(state, srow + S_CQ_CI, cq_ci)
    cute.arch.sync_threads()
    send = load_i64(table, F_LL_LADDR) + slot
    flag = epoch << Int64(32)
    for i in cutlass.range(tidx, Int32(nwords), 1024):
        w = Int64(i)
        word = Int64(ld_i32(x + w * Int64(4))) & Int64(0xFFFFFFFF)
        st_u64(send + w * Int64(8), flag | word)
    cute.arch.sync_threads()
    if tidx % 32 == 0 and tidx // 32 < nq:
        q = Int64(tidx // 32)
        row = q * Int64(FIELDS)
        srow = q * Int64(STATE)
        sq = load_i64(table, row + F_SQ)
        sq_mask = load_i64(table, row + F_SQ_MASK)
        qpn = load_i64(table, row + F_QPN)
        sq_dbrec = load_i64(table, row + F_SQ_DBREC)
        db = load_i64(table, row + F_DB)
        pi = load_i64(state, srow + S_PI)
        cq_pi = load_i64(state, srow + S_CQ_PI)
        nbytes = nwords * Int64(8)
        nqs = Int64(nq)
        per_qp = (
            (((nbytes + nqs - Int64(1)) // nqs) + Int64(63)) // Int64(64) * Int64(64)
        )
        off = cutlass.min(q * per_qp, nbytes)
        length = cutlass.min(per_qp, nbytes - off)
        if length > Int64(0):
            wqe_write(
                sq,
                sq_mask,
                pi,
                qpn,
                Int64(CQ_UPDATE),
                load_i64(table, row + F_LL_RADDR) + slot + off,
                load_i64(table, row + F_LL_RKEY),
                load_i64(table, row + F_LL_LADDR) + slot + off,
                load_i64(table, row + F_LL_LKEY),
                length,
            )
            store_i64(state, srow + S_PI, pi + Int64(1))
            store_i64(state, srow + S_CQ_PI, cq_pi + Int64(1))
            ring(sq_dbrec, db, qpn, pi + Int64(1))
    recv = load_i64(table, F_LL_RECV_LOCAL) + slot
    for i in cutlass.range(tidx, Int32(nwords), 1024):
        w = Int64(i)
        v = ld_relaxed_sys_u64(recv + w * Int64(8))
        while (v >> Int64(32)) != epoch:
            if cute.arch.globaltimer() > deadline:
                fail(err, ERR_TIMEOUT_SIGNAL, w, v)
            v = ld_relaxed_sys_u64(recv + w * Int64(8))
        mine = ld_i32(x + w * Int64(4))
        theirs = Int32(v & Int64(0xFFFFFFFF))
        if cutlass.const_expr(is_bf16):
            st_i32(out + w * Int64(4), add_bf16x2(mine, theirs))
        else:
            st_i32(out + w * Int64(4), add_f32(mine, theirs))


@cute.kernel
def pingpong_kernel(
    table: Int64,
    state: Int64,
    sig: Int64,
    slot: Int32,
    iters: Int32,
    role: Int32,
    nbytes: Int64,
    base: Int64,
    mode: Int32,
    timeout_ns: Int64,
    err: Int64,
):
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        deadline = cute.arch.globaltimer() + timeout_ns
        sq = load_i64(table, F_SQ)
        sq_mask = load_i64(table, F_SQ_MASK)
        sq_num = load_i64(table, F_SQ_NUM)
        qpn = load_i64(table, F_QPN)
        sq_dbrec = load_i64(table, F_SQ_DBREC)
        db = load_i64(table, F_DB)
        cq = load_i64(table, F_CQ)
        cq_mask = load_i64(table, F_CQ_MASK)
        cq_log = load_i64(table, F_CQ_LOG)
        cq_num = load_i64(table, F_CQ_NUM)
        cq_dbrec = load_i64(table, F_CQ_DBREC)
        raddr = load_i64(table, F_RADDR)
        rkey = load_i64(table, F_RKEY)
        laddr = load_i64(table, F_LADDR)
        lkey = load_i64(table, F_LKEY)
        sig_raddr = load_i64(table, F_SIG_RADDR) + Int64(slot) * Int64(8)
        sig_rkey = load_i64(table, F_SIG_RKEY)
        fetch = load_i64(table, F_FETCH)
        fetch_lkey = load_i64(table, F_FETCH_LKEY)
        mine = sig + Int64(slot) * Int64(8)
        pi = load_i64(state, S_PI)
        sq_done = load_i64(state, S_SQ_DONE)
        cq_pi = load_i64(state, S_CQ_PI)
        cq_ci = load_i64(state, S_CQ_CI)
        for i in cutlass.range(iters):
            target = base + Int64(i) + Int64(1)
            if role == Int32(1):
                wait_at_least(mine, target, deadline, err)
            while (pi + Int64(2) - sq_done > sq_num) or (
                cq_pi + Int64(1) - cq_ci > cq_num
            ):
                sq_done = poll_one(
                    cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
                )
                cq_ci = cq_ci + Int64(1)
            if nbytes > Int64(0):
                wqe_write(
                    sq, sq_mask, pi, qpn, Int64(0), raddr, rkey, laddr, lkey, nbytes
                )
                pi = pi + Int64(1)
            post_signal(
                sq,
                sq_mask,
                pi,
                qpn,
                sig_raddr,
                sig_rkey,
                fetch,
                fetch_lkey,
                target,
                mode,
            )
            pi = pi + Int64(1)
            cq_pi = cq_pi + Int64(1)
            ring(sq_dbrec, db, qpn, pi)
            if role == Int32(0):
                wait_at_least(mine, target, deadline, err)
        while cq_ci != cq_pi:
            sq_done = poll_one(
                cq, cq_mask, cq_log, cq_dbrec, cq_ci, sq_done, deadline, err
            )
            cq_ci = cq_ci + Int64(1)
        store_i64(state, S_PI, pi)
        store_i64(state, S_SQ_DONE, sq_done)
        store_i64(state, S_CQ_PI, cq_pi)
        store_i64(state, S_CQ_CI, cq_ci)


@cute.jit
def launch_put(
    table: Int64,
    state: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    rounds: Int32,
    mode: Int32,
    timeout_ns: Int64,
    err: Int64,
    dbg: Int64,
    stream: cu.CUstream,
):
    put_kernel(
        table, state, nq, nbytes, chunk, rounds, mode, timeout_ns, err, dbg
    ).launch(grid=[1, 1, 1], block=[1024, 1, 1], stream=stream)


@cute.jit
def launch_wait(
    sig: Int64,
    nq: Int32,
    target: Int64,
    floor: Int64,
    timeout_ns: Int64,
    err: Int64,
    dbg: Int64,
    stream: cu.CUstream,
):
    wait_kernel(sig, nq, target, floor, timeout_ns, err, dbg).launch(
        grid=[1, 1, 1], block=[32, 1, 1], stream=stream
    )


@cute.jit
def launch_pingpong(
    table: Int64,
    state: Int64,
    sig: Int64,
    slot: Int32,
    iters: Int32,
    role: Int32,
    nbytes: Int64,
    base: Int64,
    mode: Int32,
    timeout_ns: Int64,
    err: Int64,
    stream: cu.CUstream,
):
    pingpong_kernel(
        table, state, sig, slot, iters, role, nbytes, base, mode, timeout_ns, err
    ).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)


@cute.jit
def launch_exchange(
    table: Int64,
    state: Int64,
    sig: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    roff: Int64,
    target: Int64,
    timeout_ns: Int64,
    err: Int64,
    stream: cu.CUstream,
):
    exchange_kernel(
        table, state, sig, nq, nbytes, chunk, roff, target, timeout_ns, err
    ).launch(grid=[1, 1, 1], block=[1024, 1, 1], stream=stream)


@cute.jit
def launch_ll(
    table: Int64,
    state: Int64,
    x: Int64,
    out: Int64,
    nwords: Int64,
    nq: Int32,
    slot: Int64,
    epoch: Int64,
    timeout_ns: Int64,
    err: Int64,
    is_bf16: cutlass.Constexpr[bool],
    stream: cu.CUstream,
):
    ll_allreduce_kernel(
        table, state, x, out, nwords, nq, slot, epoch, timeout_ns, err, is_bf16
    ).launch(grid=[1, 1, 1], block=[1024, 1, 1], stream=stream)


@cute.jit
def launch_exchange_imm(
    table: Int64,
    state: Int64,
    nq: Int32,
    nbytes: Int64,
    chunk: Int64,
    roff: Int64,
    timeout_ns: Int64,
    err: Int64,
    stream: cu.CUstream,
):
    exchange_imm_kernel(table, state, nq, nbytes, chunk, roff, timeout_ns, err).launch(
        grid=[1, 1, 1], block=[1024, 1, 1], stream=stream
    )


def compile_exchange_imm():
    from cutlass.base_dsl.compiler import EnableTVMFFI

    s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    i64, i32 = Int64(0), Int32(0)
    return cute.compile[EnableTVMFFI](
        launch_exchange_imm, i64, i64, i32, i64, i64, i64, i64, i64, s
    )


def compile_ll(is_bf16):
    from cutlass.base_dsl.compiler import EnableTVMFFI

    s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    i64, i32 = Int64(0), Int32(0)
    return cute.compile[EnableTVMFFI](
        launch_ll, i64, i64, i64, i64, i64, i32, i64, i64, i64, i64, is_bf16, s
    )


def compile_exchange():
    from cutlass.base_dsl.compiler import EnableTVMFFI

    s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    i64, i32 = Int64(0), Int32(0)
    return cute.compile[EnableTVMFFI](
        launch_exchange, i64, i64, i64, i32, i64, i64, i64, i64, i64, i64, s
    )


def compile_all():
    from cutlass.base_dsl.compiler import EnableTVMFFI

    s = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    i64, i32 = Int64(0), Int32(0)
    put = cute.compile[EnableTVMFFI](
        launch_put, i64, i64, i32, i64, i64, i32, i32, i64, i64, i64, s
    )
    wait = cute.compile[EnableTVMFFI](launch_wait, i64, i32, i64, i64, i64, i64, i64, s)
    pingpong = cute.compile[EnableTVMFFI](
        launch_pingpong, i64, i64, i64, i32, i32, i32, i64, i64, i32, i64, i64, s
    )
    return put, wait, pingpong


def _check(res):
    err = res[0] if isinstance(res, tuple) else res
    if int(err) != 0:
        raise RuntimeError(f"CUDA driver error {err}")
    return res[1] if isinstance(res, tuple) and len(res) > 1 else None


class HostMaps:
    def __init__(self):
        self.ranges = []
        self.devs = []

    def add(self, addr, size):
        self.ranges.append((addr & ~(PAGE - 1), (addr + size + PAGE - 1) & ~(PAGE - 1)))

    def register(self):
        merged = []
        for base, end in sorted(self.ranges):
            if merged and base <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((base, end))
        for base, end in merged:
            _check(cu.cuMemHostRegister(base, end - base, 0x1 | 0x2))
            self.devs.append(
                (base, end, int(_check(cu.cuMemHostGetDevicePointer(base, 0))))
            )

    def dev(self, addr):
        for base, end, dev in self.devs:
            if base <= addr < end:
                return dev + (addr - base)
        raise KeyError(hex(addr))


class Doorbells:
    def __init__(self):
        self.pages = {}

    def dev(self, addr):
        base = addr & ~(PAGE - 1)
        if base not in self.pages:
            _check(cu.cuMemHostRegister(base, PAGE, 0x1 | 0x2 | 0x4))
            self.pages[base] = int(_check(cu.cuMemHostGetDevicePointer(base, 0)))
        return self.pages[base] + (addr - base)


def roce_gid(ctx, dev, port=1):
    best = None
    for idx in range(ctx.query_port(port).gid_tbl_len):
        gid = ctx.query_gid(port, idx)
        if gid.raw == b"\0" * 16:
            continue
        try:
            with open(
                f"/sys/class/infiniband/{dev}/ports/{port}/gid_attrs/types/{idx}"
            ) as f:
                gtype = f.read()
        except OSError:
            continue
        score = (4 if "v2" in gtype.lower() else 0) + (
            0 if gid.raw[:2] == b"\xfe\x80" else 2
        )
        if best is None or score > best[0]:
            best = (score, idx, gid)
    return best[1], best[2]


class Nic:
    def __init__(self, name, n_qp, depth=256):
        self.name = name
        self.ctx = {d.name: d for d in ib.get_device_list()}[name].open()
        self.pd = self.ctx.alloc_pd()
        self.gid_index, self.gid = roce_gid(self.ctx, name)
        self.rd_atomic = self.ctx.query_device().max_qp_rd_atom
        self.cqs = [self.ctx.create_cq(depth) for _ in range(n_qp)]
        self.rcqs = [self.ctx.create_cq(depth) for _ in range(n_qp)]
        self.qps = [
            self.pd.create_qp(
                ib.QPInitAttr(
                    send_cq=cq,
                    recv_cq=rcq,
                    qp_type=ib.QPType.RC,
                    max_send_wr=depth,
                    max_recv_wr=depth,
                )
            )
            for cq, rcq in zip(self.cqs, self.rcqs)
        ]

    def qp_infos(self):
        port = self.ctx.query_port(1)
        return [
            ib.local_qp_info(qp, port, self.gid, port=1).to_bytes() for qp in self.qps
        ]

    def connect(self, remote, traffic_class=0):
        mtu = self.ctx.query_port(1).active_mtu
        for qp, info in zip(self.qps, remote):
            r = ib.QPInfo.from_bytes(info)
            qp.to_init(1, ACCESS)
            qp.to_rtr(
                r,
                sgid_index=self.gid_index,
                mtu=min(int(mtu), int(r.mtu)),
                hop_limit=255,
                traffic_class=traffic_class,
                max_dest_rd_atomic=self.rd_atomic,
            )
            qp.to_rts(0, max_rd_atomic=self.rd_atomic)
        return mtu

    def register(self, tensor):
        return ibcuda.register_tensor(self.pd, tensor, ACCESS)


def device_queues(nics):
    infos = [qp._mlx5dv_bridge_info() for nic in nics for qp in nic.qps]
    maps = HostMaps()
    for info in infos:
        assert info["sq_wqe_stride"] == 64 and info["sq_cqe_size"] == 64, info
        assert (
            info["sq_wqe_num"] & (info["sq_wqe_num"] - 1) == 0
            and info["sq_cqe_num"] & (info["sq_cqe_num"] - 1) == 0
        )
        maps.add(info["sq_wqe_addr"], info["sq_wqe_num"] * 64)
        maps.add(info["sq_dbrec"], 4)
        maps.add(info["sq_cqe_addr"], info["sq_cqe_num"] * 64)
        maps.add(info["sq_cq_dbrec"], 4)
        maps.add(info["rq_wqe_addr"], info["rq_wqe_num"] * info["rcv_wqe_size"])
        maps.add(info["rq_dbrec"], 4)
        maps.add(info["rq_cqe_addr"], info["rq_cqe_num"] * 64)
        maps.add(info["rq_cq_dbrec"], 4)
        assert (
            info["rq_cqe_size"] == 64
            and info["rq_cqe_num"] & (info["rq_cqe_num"] - 1) == 0
        )
        assert info["rq_cqe_addr"] != info["sq_cqe_addr"]
    maps.register()
    bells = Doorbells()
    queues = []
    for info in infos:
        for prefix in ("sq", "rq"):
            base, count = (
                maps.dev(info[f"{prefix}_cqe_addr"]),
                info[f"{prefix}_cqe_num"],
            )
            snap = bytearray(count * 64)
            _check(cu.cuMemcpyDtoH(snap, base, len(snap)))
            assert all(snap[i * 64 + 63] >> 4 == CQE_INVALID for i in range(count))
            _check(cu.cuMemsetD2D8(base + 63, 64, (CQE_INVALID << 4) | 1, 1, count))
            _check(cu.cuMemsetD32(maps.dev(info[f"{prefix}_cq_dbrec"]), 0, 1))
        cq, n = maps.dev(info["sq_cqe_addr"]), info["sq_cqe_num"]
        stride, nrq = info["rcv_wqe_size"], info["rq_wqe_num"]
        wqe = (b"\0" * 4 + (0x100).to_bytes(4, "big") + b"\0" * 8).ljust(stride, b"\0")
        _check(cu.cuMemcpyHtoD(maps.dev(info["rq_wqe_addr"]), wqe * nrq, stride * nrq))
        _check(
            cu.cuMemcpyHtoD(
                maps.dev(info["rq_dbrec"]), (nrq & 0xFFFF).to_bytes(4, "big"), 4
            )
        )
        rcq, rn = maps.dev(info["rq_cqe_addr"]), info["rq_cqe_num"]
        queues.append(
            {
                F_SQ: maps.dev(info["sq_wqe_addr"]),
                F_SQ_MASK: info["sq_wqe_num"] - 1,
                F_SQ_NUM: info["sq_wqe_num"],
                F_QPN: info["sq_qpn"],
                F_SQ_DBREC: maps.dev(info["sq_dbrec"]),
                F_DB: bells.dev(info["sq_db"]),
                F_CQ: cq,
                F_CQ_MASK: n - 1,
                F_CQ_LOG: n.bit_length() - 1,
                F_CQ_NUM: n,
                F_CQ_DBREC: maps.dev(info["sq_cq_dbrec"]),
                F_RQ_DBREC: maps.dev(info["rq_dbrec"]),
                F_RQ_NUM: nrq,
                F_RCQ: rcq,
                F_RCQ_MASK: rn - 1,
                F_RCQ_LOG: rn.bit_length() - 1,
                F_RCQ_DBREC: maps.dev(info["rq_cq_dbrec"]),
            }
        )
    return queues
