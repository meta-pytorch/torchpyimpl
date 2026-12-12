# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T


GMEM = cute.AddressSpace.gmem
VEC_BYTES = 16

DTYPES: dict[torch.dtype, int] = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def _asm(ptx: str, constraints: str, n_out: int, *args: Int32 | Int64) -> list[Int32]:
    values = [a.ir_value() for a in args]
    if n_out == 0:
        llvm.inline_asm(None, values, ptx, constraints, has_side_effects=True)
        return []
    fields = ",".join(["i32"] * n_out)
    # pyrefly: ignore [missing-attribute]
    struct = ir.Type.parse(f"!llvm.struct<({fields})>")
    regs = llvm.inline_asm(struct, values, ptx, constraints, has_side_effects=True)
    return [Int32(llvm.extractvalue(T.i32(), regs, [i])) for i in range(n_out)]


def _ptr(addr: Int64) -> Int64:
    return cute.make_ptr(Int32, addr, GMEM).toint()


def ld_v4(addr: Int64) -> list[Int32]:
    return _asm(
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", 4, _ptr(addr)
    )


def st_v4(addr: Int64, v: list[Int32]) -> None:
    _asm("st.global.v4.b32 [$0], {$1, $2, $3, $4};", "l,r,r,r,r", 0, _ptr(addr), *v)


def mc_st_v4(addr: Int64, v: list[Int32]) -> None:
    ptx = "multimem.st.relaxed.sys.global.v4.f32 [$0], {$1, $2, $3, $4};"
    _asm(ptx, "l,r,r,r,r", 0, _ptr(addr), *v)


_LD_REDUCE = ("v4.f32", "acc::f32.v4.bf16x2", "acc::f32.v4.f16x2")


def mc_ld_reduce_v4(addr: Int64, kind: int) -> list[Int32]:
    ptx = f"multimem.ld_reduce.weak.global.add.{_LD_REDUCE[kind]} {{$0, $1, $2, $3}}, [$4];"
    return _asm(ptx, "=r,=r,=r,=r,l", 4, _ptr(addr))


def _add_f32(a: Int32, b: Int32) -> Int32:
    return _asm("add.f32 $0, $1, $2;", "=r,r,r", 1, a, b)[0]


def _unpack(v: Int32, kind: int) -> list[Int32]:
    if kind == 0:
        return [v]
    if kind == 1:
        return [Int32(v << Int32(16)), Int32(v & Int32(-65536))]
    ptx = (
        "{ .reg .f16 l, h; mov.b32 {l, h}, $2; cvt.f32.f16 $0, l; cvt.f32.f16 $1, h; }"
    )
    return _asm(ptx, "=r,=r,r", 2, v)


def _pack(f: list[Int32], kind: int) -> Int32:
    if kind == 0:
        return f[0]
    cvt = "bf16x2" if kind == 1 else "f16x2"
    return _asm(f"cvt.rn.{cvt}.f32 $0, $1, $2;", "=r,r,r", 1, f[1], f[0])[0]


def unpack_v4(v: list[Int32], kind: int) -> list[Int32]:
    out = []
    for r in v:
        out += _unpack(r, kind)
    return out


def add_v4(acc: list[Int32], v: list[Int32], kind: int) -> list[Int32]:
    return [_add_f32(a, b) for a, b in zip(acc, unpack_v4(v, kind))]


def pack_v4(acc: list[Int32], kind: int) -> list[Int32]:
    per = 1 if kind == 0 else 2
    return [_pack(acc[i * per : (i + 1) * per], kind) for i in range(4)]
