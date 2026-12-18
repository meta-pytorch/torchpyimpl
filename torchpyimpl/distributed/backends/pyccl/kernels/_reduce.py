# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reduction kinds for the pyccl kernels, and the device helpers for them.

A Reduction has a Kind: the Lane (the element type), the RedOp and the Scale.
The Kind is a compile-time kernel argument (``kind``), or None for a copy
without a scale. multimem.ld_reduce does a kind in the NVLink switch only if
the kind is in _MULTIMEM. The LL kernel does all kinds on the GPU with
combine_v4. PREMUL_SUM and a float AVG multiply by a factor. An integer AVG
divides the sum by world_size.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import auto, Enum, IntEnum, StrEnum
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
from cutlass import (
    BFloat16,
    Float16,
    Float32,
    Float64,
    Int32,
    Int64,
    Int8,
    Uint16,
    Uint32,
    Uint64,
    Uint8,
    Vector,
)
from cutlass._mlir.dialects import arith, nvvm
from cutlass.cutlass_dsl import T

from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    attr,
    gptr,
    vec,
    VEC_BYTES,
    words,
)


_RedOpType = dist.ReduceOp.RedOpType


class Lane(IntEnum):
    """The element type of one value of a 16-byte vector.

    F32, BF16, F16 and F64 are floats. S8 to U64 are signed and unsigned
    integers of 8 to 64 bits. PRED is a bool in a 32-bit word.
    """

    F32 = 0
    BF16 = 1
    F16 = 2
    F64 = 3
    S8 = 4
    U8 = 5
    S32 = 6
    U32 = 7
    S64 = 8
    U64 = 9
    PRED = 10


class RedOp(StrEnum):
    """The op of a reduction. The value is the name of the op in PTX."""

    ADD = "add"
    MIN = "min"
    MAX = "max"
    MUL = "mul"
    OR = "or"
    AND = "and"


class Scale(Enum):
    """The scale step of a reduction.

    NONE: no scale. MUL: multiply by a factor, for AVG and PREMUL_SUM of
    floats. DIV: divide the sum by world_size, for AVG of integers.
    """

    NONE = auto()
    MUL = auto()
    DIV = auto()


FLOAT_LANES = (Lane.F32, Lane.BF16, Lane.F16, Lane.F64)
INT_LANES = (Lane.S8, Lane.U8, Lane.S32, Lane.U32, Lane.S64, Lane.U64)
_WIDE = (Lane.F64, Lane.S64, Lane.U64)
_HALF = (Lane.BF16, Lane.F16)

LANES: dict[torch.dtype, Lane] = {
    torch.float32: Lane.F32,
    torch.complex64: Lane.F32,
    torch.bfloat16: Lane.BF16,
    torch.float16: Lane.F16,
    torch.complex32: Lane.F16,
    torch.float64: Lane.F64,
    torch.complex128: Lane.F64,
    torch.int8: Lane.S8,
    torch.uint8: Lane.U8,
    torch.int32: Lane.S32,
    torch.uint32: Lane.U32,
    torch.int64: Lane.S64,
    torch.uint64: Lane.U64,
    torch.bool: Lane.PRED,
}

_LANE_DTYPES = {
    Lane.F32: torch.float32,
    Lane.BF16: torch.bfloat16,
    Lane.F16: torch.float16,
    Lane.F64: torch.float64,
}

_OPS = {
    dist.ReduceOp.SUM: RedOp.ADD,
    dist.ReduceOp.MIN: RedOp.MIN,
    dist.ReduceOp.MAX: RedOp.MAX,
    dist.ReduceOp.PRODUCT: RedOp.MUL,
}
_PRED_OPS = {
    dist.ReduceOp.SUM: RedOp.OR,
    dist.ReduceOp.MAX: RedOp.OR,
    dist.ReduceOp.MIN: RedOp.AND,
    dist.ReduceOp.PRODUCT: RedOp.AND,
}
_COMPLEX_OPS = frozenset(
    {dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.PREMUL_SUM}
)

_MULTIMEM = frozenset(
    [
        (lane, RedOp.ADD)
        for lane in (
            Lane.F32,
            Lane.BF16,
            Lane.F16,
            Lane.F64,
            Lane.S32,
            Lane.U32,
            Lane.S64,
            Lane.U64,
        )
    ]
    + [
        (lane, op)
        for lane in (Lane.BF16, Lane.F16, Lane.S32, Lane.U32, Lane.S64, Lane.U64)
        for op in (RedOp.MIN, RedOp.MAX)
    ]
    + [(Lane.PRED, RedOp.OR), (Lane.PRED, RedOp.AND)]
)


@dataclass(frozen=True)
class Kind:
    """A reduction on the device: the lane type, the op and the scale."""

    lane: Lane
    op: RedOp
    scale: Scale = Scale.NONE

    @property
    def multimem(self) -> bool:
        """True if multimem.ld_reduce can do this kind."""
        return (self.lane, self.op) in _MULTIMEM


@dataclass(frozen=True, eq=False)
class Reduction:
    """A Kind and its factor, for one collective.

    ``factor`` is a float or a tensor with one value. The kernels use it only
    when the scale of the kind is MUL.
    """

    kind: Kind
    factor: float | torch.Tensor = 1.0

    @property
    def multimem(self) -> bool:
        """True if the multimem kernels can do this reduction."""
        return self.kind.multimem

    @property
    def in_place(self) -> bool:
        """True if the in-place kernels on symmetric memory can do it.

        The kind must be a multimem kind without a MUL scale. An in-place
        kernel can multiply only the sum, which can overflow in float16 and
        rounds differently from NCCL.
        """
        return self.kind.multimem and self.kind.scale != Scale.MUL

    def scale_args(self, device: int) -> tuple[int, int, torch.Tensor | None]:
        """Return ``(scale, scale_ptr, keep)`` for the kernel arguments.

        For a float factor, ``scale`` holds its bits and ``scale_ptr`` is 0. For a
        tensor factor, ``scale_ptr`` is the address of a copy on ``device``, and
        the caller must keep ``keep`` until the launch. Without a MUL scale,
        all values are 0 or None.
        """
        if self.kind.scale != Scale.MUL:
            return 0, 0, None
        dtype = _LANE_DTYPES[self.kind.lane]
        if isinstance(self.factor, torch.Tensor):
            where = torch.device("cuda", device)
            scalar = self.factor.to(device=where, dtype=dtype).reshape(1)
            scalar.record_stream(torch.cuda.current_stream(device))
            return 0, scalar.data_ptr(), scalar
        return _bits(float(self.factor), dtype), 0, None


_INTS = {2: torch.int16, 4: torch.int32, 8: torch.int64}


@functools.lru_cache(maxsize=256)
def _bits(factor: float, dtype: torch.dtype) -> int:
    """Return the bits of ``factor`` as a value of ``dtype``.

    For a 16-bit type, the two halves of the 32-bit result hold the same bits.
    """
    raw = int(torch.tensor([factor], dtype=dtype).view(_INTS[dtype.itemsize]).item())
    if dtype.itemsize == 2:
        raw &= 0xFFFF
        return raw | raw << 16
    return raw & 0xFFFFFFFF if dtype.itemsize == 4 else raw


def sum_reduction(dtype: torch.dtype) -> Reduction:
    """Return the SUM reduction for ``dtype``."""
    return Reduction(Kind(LANES[dtype], RedOp.ADD))


def reduction(
    dtype: torch.dtype,
    op: dist.ReduceOp | _RedOpType = dist.ReduceOp.SUM,
    world_size: int = 1,
) -> Reduction | None:
    """Return the Reduction for ``dtype`` and ``op``, or None.

    None means that no pyccl kernel can do the reduction. A complex dtype
    reduces its real and imaginary parts as float lanes, so it takes only
    SUM, AVG and PREMUL_SUM. A bool reduction uses OR or AND.
    """
    lane = LANES.get(dtype)
    kind = op if isinstance(op, _RedOpType) else op.op
    if lane is None or (dtype.is_complex and kind not in _COMPLEX_OPS):
        return None
    if lane == Lane.PRED:
        name = _PRED_OPS.get(kind)
        return None if name is None else Reduction(Kind(lane, name))
    if kind in _OPS:
        return Reduction(Kind(lane, _OPS[kind]))
    floating = lane in FLOAT_LANES
    if kind == dist.ReduceOp.AVG:
        if floating:
            return Reduction(Kind(lane, RedOp.ADD, Scale.MUL), 1.0 / world_size)
        return Reduction(Kind(lane, RedOp.ADD, Scale.DIV))
    if kind == dist.ReduceOp.PREMUL_SUM and floating and not isinstance(op, _RedOpType):
        return Reduction(Kind(lane, RedOp.ADD, Scale.MUL), op.factor)
    return None


_TYPES: dict[Lane, Any] = {
    Lane.F32: Float32,
    Lane.BF16: BFloat16,
    Lane.F16: Float16,
    Lane.F64: Float64,
    Lane.S8: Int8,
    Lane.U8: Uint8,
    Lane.S32: Int32,
    Lane.U32: Uint32,
    Lane.S64: Int64,
    Lane.U64: Uint64,
    Lane.PRED: Int32,
}
_ACC_TYPES: dict[Lane, Any] = {
    **_TYPES,
    Lane.BF16: Float32,
    Lane.F16: Float32,
    Lane.S8: Int32,
    Lane.U8: Uint32,
}
_SIGNED = (Lane.S8, Lane.S32, Lane.S64)


def _data_type(lane: Lane, op: RedOp) -> Any:
    """Return the MLIR type of one lane for multimem.ld_reduce.

    An s64 add uses the u64 type, which gives the same bits.
    """
    if lane in FLOAT_LANES:
        floats = {Lane.F32: T.f32, Lane.BF16: T.bf16, Lane.F16: T.f16, Lane.F64: T.f64}
        return floats[lane]()
    if lane == Lane.PRED:
        return T.i32()
    width = _TYPES[lane].width
    signed = lane in _SIGNED and not (lane == Lane.S64 and op == RedOp.ADD)
    return getattr(T, f"{'s' if signed else 'u'}i{width}")()


def _ld_reduce(res: Any, addr: Int64, kind: Kind, acc: Any) -> Any:
    """Emit one multimem.ld_reduce of the type ``res`` at ``addr``."""
    return nvvm.multimem_ld_reduce(
        res,
        gptr(addr).llvm_ptr,
        attr("#nvvm.mem_order<weak>"),
        attr(f"#nvvm.red_op<{kind.op}>"),
        _data_type(kind.lane, kind.op),
        acc_prec=acc,
    )


def mc_ld_reduce_v4(addr: Int64, kind: Kind) -> list[Int32]:
    """Load the reduction over all ranks of 16 bytes at the multicast ``addr``.

    multimem.ld_reduce reads the 16 bytes at the same offset on every rank and
    reduces them in the NVLink switch. f32 and the 16-bit floats use one
    vector instruction. A 16-bit float add accumulates in float32. The other
    lanes use one instruction for each 32-bit or 64-bit value. The result
    has the lane type.
    """
    lane = kind.lane
    if lane == Lane.F32:
        res = T.vector(4, element_type=T.f32())
        return words(Vector(_ld_reduce(res, addr, kind, None)))
    if lane in _HALF:
        res = T.vector(8, element_type=T.f16() if lane == Lane.F16 else T.i16())
        acc = T.f32() if kind.op == RedOp.ADD else None
        return words(Vector(_ld_reduce(res, addr, kind, acc)))
    elt = _TYPES[lane] if lane in _WIDE else Int32
    step = elt.width // 8
    parts = [
        elt(_ld_reduce(elt.mlir_type, addr + Int64(offset), kind, None))
        for offset in range(0, VEC_BYTES, step)
    ]
    return words(Vector.from_elements(tuple(parts), elt))


def unpack_v4(v: list[Int32], kind: Kind) -> list[Int32]:
    """Convert one 16-byte vector to words of the accumulator type of ``kind``.

    16-bit floats become float32, and 8-bit integers become 32-bit integers.
    The other lanes do not change.
    """
    lane = kind.lane
    if _ACC_TYPES[lane] is _TYPES[lane]:
        return list(v)
    return words(vec(v, _TYPES[lane]).to(_ACC_TYPES[lane]))


def pack_v4(acc: list[Int32], kind: Kind) -> list[Int32]:
    """Convert accumulator words back to one 16-byte vector of the lane type."""
    lane = kind.lane
    if _ACC_TYPES[lane] is _TYPES[lane]:
        return list(acc)
    return words(vec(acc, _ACC_TYPES[lane]).to(_TYPES[lane]))


def _combine(a: Any, b: Any, kind: Kind) -> Any:
    """Combine two values with the op of ``kind``.

    A float add rounds to the nearest value and does not fuse with a multiply.
    """
    op, lane = kind.op, kind.lane
    if lane == Lane.PRED:
        return a | b if op == RedOp.OR else a & b
    floating = lane in FLOAT_LANES
    if op == RedOp.ADD:
        if floating:
            rnd = nvvm.FPRoundingMode.RN
            return type(a)(nvvm.addf(a.ir_value(), b.ir_value(), rnd=rnd))
        return a + b
    if op == RedOp.MUL:
        return a * b
    if lane == Lane.F64:
        ptx = f"{op}.f64 {{$w0}}, {{$r0}}, {{$r1}};"
        return cute.arch.inline_ptx(
            ptx, write_only_types=[Float64], read_only_args=[a, b]
        )
    if floating:
        fn = nvvm.fmax if op == RedOp.MAX else nvvm.fmin
        return Float32(fn(a.ir_value(), b.ir_value()))
    return cutlass.max(a, b) if op == RedOp.MAX else cutlass.min(a, b)


def combine_v4(acc: list[Int32], v: list[Int32], kind: Kind) -> list[Int32]:
    """Combine the vector ``v`` into the accumulator words ``acc``.

    ``v`` has the lane type of ``kind``, and ``acc`` has its accumulator type.
    """
    dtype = _ACC_TYPES[kind.lane]
    lhs = vec(acc, dtype).to_elements()
    rhs = vec(unpack_v4(v, kind), dtype).to_elements()
    out = [_combine(a, b, kind) for a, b in zip(lhs, rhs, strict=True)]
    return words(Vector.from_elements(tuple(out), dtype))


@cute.jit
def _load_scale(scale: Int64, scale_ptr: Int64, width: cutlass.Constexpr[int]) -> Int64:
    """Read the factor from ``scale_ptr`` if it is not 0, else return ``scale``."""
    factor = scale
    if scale_ptr != Int64(0):
        if cutlass.const_expr(width == 64):
            factor = Int64(cute.arch.load(gptr(scale_ptr, Int64), Int64))
        elif cutlass.const_expr(width == 32):
            factor = Int64(cute.arch.load(gptr(scale_ptr, Uint32), Uint32))
        else:
            factor = Int64(cute.arch.load(gptr(scale_ptr, Uint16), Uint16))
    return factor


def load_factor(scale: Int64, scale_ptr: Int64, kind: Kind | None) -> Int64:
    """Return the bits of the factor for a MUL scale.

    For the other kinds, the result is ``scale`` and the kernel does not use it.
    """
    if kind is None or kind.scale != Scale.MUL:
        return scale
    return _load_scale(scale, scale_ptr, _TYPES[kind.lane].width)


def _scalar(factor: Int64, dtype: Any) -> Any:
    """View the bits ``factor`` as one value of ``dtype``."""
    if dtype.width == 64:
        return Vector.from_elements((factor,), Int64).bitcast(dtype).to_elements()[0]
    return vec([Int32(factor)], dtype).to_elements()[0]


def _mul_v4(v: list[Int32], kind: Kind, factor: Int64) -> list[Int32]:
    """Multiply each value of the vector by the factor."""
    dtype = _TYPES[kind.lane]
    return words(vec(v, dtype) * _scalar(factor, dtype))


def _div_v4(v: list[Int32], kind: Kind, divisor: int) -> list[Int32]:
    """Divide each integer value of the vector by ``divisor``, toward zero."""
    lane = kind.lane
    dtype = _ACC_TYPES[lane]
    div = arith.divsi if lane in _SIGNED else arith.divui
    k = dtype(divisor).ir_value()
    xs = vec(unpack_v4(v, kind), dtype).to_elements()
    out = [dtype(div(x.ir_value(), k)) for x in xs]
    return pack_v4(words(Vector.from_elements(tuple(out), dtype)), kind)


def scale_in(v: list[Int32], kind: Kind | None, factor: Int64) -> list[Int32]:
    """Apply a MUL scale to an input vector, before the reduction.

    The other kinds and None return ``v``.
    """
    if kind is None or kind.scale != Scale.MUL:
        return v
    return _mul_v4(v, kind, factor)


def scale_out(
    v: list[Int32], kind: Kind, factor: Int64, world_size: int, staged: bool
) -> list[Int32]:
    """Apply the scale to a result vector, after the reduction.

    A DIV scale divides by ``world_size``. A MUL scale multiplies by the
    factor only if the input was not ``staged``, because the staged copy
    applied it. The other kinds return ``v``.
    """
    scale = kind.scale
    if scale == Scale.MUL and not staged:
        return _mul_v4(v, kind, factor)
    if scale == Scale.DIV:
        return _div_v4(v, kind, world_size)
    return v
