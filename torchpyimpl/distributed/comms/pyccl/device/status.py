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


GMEM = cute.AddressSpace.gmem
ABORT, CODE, WHERE, A, B = range(5)
WORDS: int = 8
RECORD, DEAD, LOCK = range(3)
CONTROL_WORDS: int = 4
CQ_TIMEOUT: int = 1
CQE_ERROR: int = 2
LL_TIMEOUT: int = 3
FLAG_TIMEOUT: int = 4
WINDOW_MISMATCH: int = 5
STOPPED: int = -1
CHECK_EVERY: int = 16
POLL_CHECK_EVERY: int = 64


@dsl_user_op
def block_any(pred: Any, *, loc: Any = None, ip: Any = None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p, q; setp.ne.u32 q, $1, 0; bar.red.or.pred p, 0, q; "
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
def exit_block(*, loc: Any = None, ip: Any = None) -> None:
    llvm.inline_asm(
        None,
        [],
        "exit;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _word(base: Int64, index: cutlass.Constexpr[int]) -> cute.Pointer:
    return cute.make_ptr(Int64, base, GMEM) + index


@cute.jit
def dead(control: Int64) -> Int64:
    return cute.arch.load(
        _word(control, DEAD).llvm_ptr, Int64, sem="relaxed", scope="gpu"
    )


@cute.jit
def halt(control: Int64) -> None:
    cute.arch.store(_word(control, DEAD).llvm_ptr, Int64(1), sem="relaxed", scope="gpu")


@cute.jit
def _record(control: Int64) -> Int64:
    return cute.arch.load(_word(control, RECORD).llvm_ptr, Int64)


@cute.jit
def stopped(control: Int64) -> cutlass.Boolean:
    abort = cute.arch.load(
        _word(_record(control), ABORT).llvm_ptr, Int64, sem="relaxed", scope="sys"
    )
    return (abort | dead(control)) != Int64(0)


@cute.jit
def _store(record: Int64, index: cutlass.Constexpr[int], value: Int64) -> None:
    cute.arch.store(_word(record, index).llvm_ptr, value, sem="relaxed", scope="sys")


@cute.jit
def mark(control: Int64, code: cutlass.Constexpr[int], where: Int64) -> None:
    halt(control)
    record = _record(control)
    _store(record, WHERE, where)
    cute.arch.fence_acq_rel_sys()
    _store(record, CODE, Int64(code))
    cute.arch.fence_acq_rel_sys()
    _store(record, ABORT, Int64(1))


@cute.jit
def fail(
    control: Int64, code: cutlass.Constexpr[int], where: Int64, a: Int64, b: Int64
) -> None:
    halt(control)
    owner = cute.arch.atomic_cas(
        ptr=cute.make_ptr(Int32, control + Int64(8 * LOCK), GMEM).llvm_ptr,
        cmp=Int32(0),
        val=Int32(1),
        sem="relaxed",
        scope="gpu",
    )
    if owner == Int32(0):
        record = _record(control)
        _store(record, A, a)
        _store(record, B, b)
        mark(control, code, where)


@cute.jit
def check(
    control: Int64,
    spins: Int32,
    deadline: Int64,
    code: cutlass.Constexpr[int],
    where: Int64,
    a: Int64,
    b: Int64,
    bounded: cutlass.Constexpr[bool],
    every: cutlass.Constexpr[int] = CHECK_EVERY,
) -> Int64:
    stop = Int64(0)
    if (spins & Int32(every - 1)) == Int32(0):
        if stopped(control):
            halt(control)
            stop = Int64(1)
        if cutlass.const_expr(bounded):
            if stop == Int64(0) and cute.arch.globaltimer() > deadline:
                fail(control, code, where, a, b)
                stop = Int64(1)
    return stop


@cute.jit
def check_flag(
    control: Int64, deadline: Int64, where: Int64, bounded: cutlass.Constexpr[bool]
) -> cutlass.Boolean:
    stop = stopped(control)
    if stop:
        halt(control)
    if cutlass.const_expr(bounded):
        if not stop and cute.arch.globaltimer() > deadline:
            mark(control, FLAG_TIMEOUT, where)
            stop = cutlass.Boolean(True)
    return stop
