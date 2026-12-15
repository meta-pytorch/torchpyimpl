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
from cutlass.cutlass_dsl import dsl_user_op, T

from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.device.sync import GMEM
from torchpyimpl.distributed.comms.pyccl.net import _fields as F


OP_RDMA_WRITE: int = 0x08
OP_RDMA_WRITE_IMM: int = 0x09
OP_ATOMIC_FA: int = 0x12
ATOMIC_BYTES: int = 8
CQ_UPDATE: int = 0x08
CQE_INVALID: int = 0xF
CQE_REQ_ERR: int = 13
CQE_RESP_ERR: int = 14
INLINE_SEG: int = 0x80000000
MAX_WQE_BYTES: int = 1 << 30


def _asm(
    ptx: str, constraints: str, *values: Any, result: Any = None, loc: Any, ip: Any
) -> Any:
    return llvm.inline_asm(
        result,
        [v.ir_value(loc=loc, ip=ip) for v in values],
        ptx,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_u64(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm("st.global.u64 [$0], $1;", "l,l", Int64(addr), Int64(value), loc=loc, ip=ip)


@dsl_user_op
def st_u32(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm("st.global.u32 [$0], $1;", "l,r", Int64(addr), Int32(value), loc=loc, ip=ip)


@dsl_user_op
def st_relaxed_sys_u32(
    addr: Any, value: Any, *, loc: Any = None, ip: Any = None
) -> None:
    _asm(
        "st.relaxed.sys.global.u32 [$0], $1;",
        "l,r",
        Int64(addr),
        Int32(value),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_relaxed_sys_u64(
    addr: Any, value: Any, *, loc: Any = None, ip: Any = None
) -> None:
    _asm(
        "st.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        Int64(addr),
        Int64(value),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_mmio_u64(addr: Any, value: Any, *, loc: Any = None, ip: Any = None) -> None:
    _asm(
        "st.mmio.relaxed.sys.global.u64 [$0], $1;",
        "l,l",
        Int64(addr),
        Int64(value),
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_u32(addr: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        _asm(
            "ld.global.u32 $0, [$1];",
            "=r,l",
            Int64(addr),
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_sys_u64(addr: Any, *, loc: Any = None, ip: Any = None) -> Int64:
    return Int64(
        _asm(
            "ld.relaxed.sys.global.u64 $0, [$1];",
            "=l,l",
            Int64(addr),
            result=T.i64(),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bswap32(x: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        _asm(
            "prmt.b32 $0, $1, 0, 0x0123;",
            "=r,r",
            Int32(x),
            result=T.i32(),
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def be32(x: Int64) -> Int64:
    return Int64(Int64(bswap32(Int32(x & Int64(0xFFFFFFFF)))) & Int64(0xFFFFFFFF))


@cute.jit
def be64(x: Int64) -> Int64:
    return (be32(x) << Int64(32)) | be32(x >> Int64(32))


@cute.jit
def load_i64(base: Int64, index: Any) -> Int64:
    return cute.arch.load((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, Int64)


@cute.jit
def store_i64(base: Int64, index: Any, value: Int64) -> None:
    cute.arch.store((cute.make_ptr(Int64, base, GMEM) + index).llvm_ptr, value)


@cute.jit
def field(table: Int64, row: Any, name: cutlass.Constexpr[int]) -> Int64:
    return load_i64(table, Int64(row) * Int64(F.FIELDS) + Int64(name))


@cute.jit
def _ctrl(
    wqe: Int64,
    index: Int64,
    qpn: Int64,
    opcode: cutlass.Constexpr[int],
    segments: Int64,
    flags: Int64,
    imm: Int64,
) -> None:
    opmod = be32(((index & Int64(0xFFFF)) << Int64(8)) | Int64(opcode))
    qpn_ds = be32((qpn << Int64(8)) | segments)
    st_u64(wqe, (qpn_ds << Int64(32)) | opmod)
    st_u64(wqe + Int64(8), (be32(imm) << Int64(32)) | (flags << Int64(24)))


@cute.jit
def post_write(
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
    _ctrl(wqe, index, qpn, opcode, segments, flags, Int64(0))
    st_u64(wqe + Int64(16), be64(remote))
    st_u64(wqe + Int64(24), be32(rkey))
    st_u64(wqe + Int64(32), (be32(lkey) << Int64(32)) | be32(nbytes))
    st_u64(wqe + Int64(40), be64(local))


@cute.jit
def post_fetch_add(
    sq: Int64,
    sq_mask: Int64,
    index: Int64,
    qpn: Int64,
    flags: Int64,
    remote: Int64,
    rkey: Int64,
    local: Int64,
    lkey: Int64,
    add: Int64,
) -> None:
    wqe = sq + ((index & sq_mask) << Int64(6))
    _ctrl(wqe, index, qpn, OP_ATOMIC_FA, Int64(4), flags, Int64(0))
    st_u64(wqe + Int64(16), be64(remote))
    st_u64(wqe + Int64(24), be32(rkey))
    st_u64(wqe + Int64(32), be64(add))
    st_u64(wqe + Int64(40), Int64(0))
    st_u64(wqe + Int64(48), (be32(lkey) << Int64(32)) | be32(Int64(ATOMIC_BYTES)))
    st_u64(wqe + Int64(56), be64(local))


@cute.jit
def ring(sq_dbrec: Int64, db: Int64, qpn: Int64, pi: Int64) -> None:
    cute.arch.fence_acq_rel_sys()
    st_relaxed_sys_u32(sq_dbrec, bswap32(Int32(pi & Int64(0xFFFF))))
    cute.arch.fence_acq_rel_sys()
    st_mmio_u64(
        db,
        (be32(qpn << Int64(8)) << Int64(32)) | be32((pi & Int64(0xFFFF)) << Int64(8)),
    )


@cute.jit
def poll(
    cq: Int64,
    cq_mask: Int64,
    cq_log: Int64,
    cq_dbrec: Int64,
    ci: Int64,
    deadline: Int64,
    status: Int64,
    bounded: cutlass.Constexpr[bool],
) -> Int64:
    cqe = cq + ((ci & cq_mask) << Int64(6))
    owner = (ci >> cq_log) & Int64(1)
    tail = ld_relaxed_sys_u64(cqe + Int64(56))
    op_own = (tail >> Int64(56)) & Int64(0xFF)
    spins = Int32(0)
    while ((op_own >> Int64(4)) == Int64(CQE_INVALID)) or (
        (op_own & Int64(1)) != owner
    ):
        tail = ld_relaxed_sys_u64(cqe + Int64(56))
        op_own = (tail >> Int64(56)) & Int64(0xFF)
        spins = spins + Int32(1)
        if S.check(
            status,
            spins,
            deadline,
            S.CQ_TIMEOUT,
            cq,
            ci,
            tail,
            bounded,
            S.POLL_CHECK_EVERY,
        ) != Int64(0):
            tail = Int64(S.STOPPED)
            op_own = owner
    if tail != Int64(S.STOPPED):
        opcode = op_own >> Int64(4)
        if opcode == Int64(CQE_REQ_ERR) or opcode == Int64(CQE_RESP_ERR):
            S.fail(status, S.CQE_ERROR, cq, opcode, ld_relaxed_sys_u64(cqe + Int64(48)))
            tail = Int64(S.STOPPED)
        else:
            st_relaxed_sys_u32(
                cq_dbrec, bswap32(Int32((ci + Int64(1)) & Int64(0xFFFFFF)))
            )
    return tail


@cute.jit
def completed(tail: Int64, sq_done: Int64) -> Int64:
    high = Int64(((tail >> Int64(32)) & Int64(0xFF)) << Int64(8))
    low = Int64((tail >> Int64(40)) & Int64(0xFF))
    counter = Int64(high | low)
    return Int64(sq_done + (((counter + Int64(1)) - sq_done) & Int64(0xFFFF)))
