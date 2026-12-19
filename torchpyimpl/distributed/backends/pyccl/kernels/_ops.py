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
from cutlass import AddressSpace, Float32, Int32, Int64, Uint8, Vector
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import T


if TYPE_CHECKING:
    from collections.abc import Sequence


GMEM = AddressSpace.gmem
VEC_BYTES = 16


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


def ld_u8(addr: Int64) -> Int32:
    """Load one byte from ``addr`` as a 32-bit integer."""
    return Int32(cute.arch.load(gptr(addr, Uint8), Uint8))


def st_u8(addr: Int64, v: Int32) -> None:
    """Store the low byte of ``v`` to ``addr``."""
    cute.arch.store(gptr(addr, Uint8), Uint8(v))


def block_any(pred: Int32) -> Int32:
    """Synchronize the threads of the block, and reduce ``pred`` with OR.

    The result is not 0 if ``pred`` is not 0 in one or more threads.
    """
    op = nvvm.BarrierOp(
        results=[T.i32()],
        reductionOp=nvvm.BarrierReduction.OR,
        reductionPredicate=pred.ir_value(),
    )
    return Int32(op.results[0])
