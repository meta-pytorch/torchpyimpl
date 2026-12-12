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
