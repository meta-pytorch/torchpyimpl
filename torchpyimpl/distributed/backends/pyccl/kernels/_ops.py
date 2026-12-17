# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Device helpers for the pyccl kernels.

Each helper adds a few PTX instructions through CuTeDSL. A helper without
dynamic control flow is a plain function: it runs when the kernel is traced
and adds its instructions in place. Only a helper with ``if`` or ``while`` on
runtime values needs ``@cute.jit``. Addresses are 64-bit integers, and a
16-byte vector is a list of 32-bit words.
"""

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import cutlass.cute as cute
import torch
from cutlass import AddressSpace, BFloat16, Float16, Float32, Int32, Int64, Vector
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import T


if TYPE_CHECKING:
    from collections.abc import Sequence


GMEM = AddressSpace.gmem
VEC_BYTES = 16

DTYPES: dict[torch.dtype, int] = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def gptr(addr: Int64, dtype: Any = Int32) -> Any:
    """Return a global-memory pointer of ``dtype`` at the address ``addr``."""
    return cute.make_ptr(dtype, addr, GMEM)


def attr(text: str) -> Any:
    """Parse an MLIR attribute, for example a memory order or a scope."""
    # pyrefly: ignore [missing-attribute]
    return ir.Attribute.parse(text)


def vec(values: Sequence[Any], dtype: Any) -> Vector:
    """Pack 32-bit words into a vector and view it as ``dtype``."""
    return Vector.from_elements(tuple(values), Int32).bitcast(dtype)


def words(v: Vector) -> list[Int32]:
    """Return the 32-bit words of the vector ``v``."""
    return list(v.bitcast(Int32).to_elements())


def ld_v4(addr: Int64) -> list[Int32]:
    """Load 16 bytes from ``addr`` (16-byte aligned) as four 32-bit words."""
    return words(cute.arch.load(gptr(addr), T.vector(4, element_type=T.i32())))


def st_v4(addr: Int64, v: Sequence[Int32]) -> None:
    """Store four 32-bit words to ``addr`` (16-byte aligned) in one store."""
    cute.arch.store(gptr(addr), vec(v, Int32))


def mc_st_v4(addr: Int64, v: Sequence[Int32]) -> None:
    """Store 16 bytes to the multicast address ``addr``, relaxed order.

    One multimem.st writes the four words at the same offset on every rank.
    """
    nvvm.multimem_st(
        vec(v, Float32).ir_value(),
        gptr(addr).llvm_ptr,
        attr("#nvvm.mem_order<relaxed>"),
        attr("#nvvm.mem_scope<sys>"),
        T.f32(),
    )


def mc_st_release(addr: Int64, value: Int32) -> None:
    """Store a 32-bit value to the multicast address ``addr``.

    One multimem.st with release order at system scope writes the value at the
    same offset on every rank. A peer that reads the value with an acquire
    load also sees the earlier writes of this thread.
    """
    nvvm.multimem_st(
        value.ir_value(),
        gptr(addr).llvm_ptr,
        attr("#nvvm.mem_order<release>"),
        attr("#nvvm.mem_scope<sys>"),
        T.i32(),
    )


def mc_ld_reduce_v4(addr: Int64, kind: int) -> list[Int32]:
    """Load the sum over all ranks of 16 bytes at the multicast ``addr``.

    One multimem.ld_reduce reads the 16 bytes at the same offset on every rank
    and adds them in the NVLink switch. ``kind`` selects the data type: 0
    float32 (4 values), 1 bfloat16 or 2 float16 (8 values that add in
    float32). The result has the type of the input.
    """
    if kind == 0:
        res = T.vector(4, element_type=T.f32())
        dtype, acc = T.f32(), None
    else:
        res = T.vector(8, element_type=T.i16() if kind == 1 else T.f16())
        dtype, acc = (T.bf16() if kind == 1 else T.f16()), T.f32()
    out = nvvm.multimem_ld_reduce(
        res,
        gptr(addr).llvm_ptr,
        attr("#nvvm.mem_order<weak>"),
        attr("#nvvm.red_op<add>"),
        dtype,
        acc_prec=acc,
    )
    return words(Vector(out))


_TYPES = (Float32, BFloat16, Float16)


def unpack_v4(v: Sequence[Int32], kind: int) -> list[Int32]:
    """Convert one 16-byte vector of type ``kind`` to float32 words.

    The result has 4 words for float32 and 8 words for bfloat16 or float16.
    """
    if kind == 0:
        return list(v)
    return words(vec(v, _TYPES[kind]).to(Float32))


def add_v4(acc: Sequence[Int32], v: Sequence[Int32], kind: int) -> list[Int32]:
    """Add the vector ``v`` of type ``kind`` to the float32 words ``acc``.

    Each add rounds to the nearest value and does not fuse with a multiply.
    """
    lhs = vec(acc, Float32).to_elements()
    rhs = vec(unpack_v4(v, kind), Float32).to_elements()
    rnd = nvvm.FPRoundingMode.RN
    out = [
        Float32(nvvm.addf(a.ir_value(), b.ir_value(), rnd=rnd))
        for a, b in zip(lhs, rhs, strict=True)
    ]
    return words(Vector.from_elements(tuple(out), Float32))


def pack_v4(acc: Sequence[Int32], kind: int) -> list[Int32]:
    """Convert float32 words back to one 16-byte vector of type ``kind``."""
    if kind == 0:
        return list(acc)
    return words(vec(acc, Float32).to(_TYPES[kind]))
