# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver
from cutlass import Float32, Float64, Int32, Int64

from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp
from torchpyimpl.distributed.comms.pyccl.device.sync import FLAG_BLOCKS, GMEM, spin_ns


THREADS: int = 512
VEC_BYTES: int = 16
NO_DELAY: tuple[int, int] = (-1, 0)
WARMUP: int = -1
SMALL_LAUNCH_BLOCKS: int = 128
LARGE_LAUNCH_VECTORS: int = (64 << 20) // VEC_BYTES

CUTE_DTYPES: dict[torch.dtype, type[cutlass.Numeric]] = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
    torch.float64: cutlass.Float64,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    torch.float8_e5m2: cutlass.Float8E5M2,
    torch.int8: cutlass.Int8,
    torch.uint8: cutlass.Uint8,
    torch.int32: cutlass.Int32,
    torch.uint32: cutlass.Uint32,
    torch.int64: cutlass.Int64,
    torch.uint64: cutlass.Uint64,
}
_WIDENED: tuple[type[cutlass.Numeric], ...] = (
    cutlass.BFloat16,
    cutlass.Float16,
    cutlass.Float8E4M3FN,
    cutlass.Float8E5M2,
)
_FP8: tuple[type[cutlass.Numeric], ...] = (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
_FP8_GROUP: int = 4
E5M2_OVERFLOW: float = 61440.0
_E5M2_INF: int = 0x7C
_E5M2_NEG_INF: int = 0xFC
COPY_UNITS: dict[int, tuple[type[cutlass.Numeric], int]] = {
    16: (cutlass.Int32, 4),
    8: (cutlass.Int32, 2),
    4: (cutlass.Int32, 1),
    2: (cutlass.Int16, 1),
    1: (cutlass.Uint8, 1),
}


def launch_blocks(n_vec: int, work_vectors: int) -> int:
    large = work_vectors >= LARGE_LAUNCH_VECTORS
    cap = FLAG_BLOCKS if large else SMALL_LAUNCH_BLOCKS
    return max(1, min(cap, -(-n_vec // THREADS)))


def copy_unit(*values: int) -> int:
    return next(u for u in COPY_UNITS if all(v % u == 0 for v in values))


@cute.jit
def vec_tensor(
    base: Int64, index: Any, dtype: cutlass.Constexpr, vec: cutlass.Constexpr[int]
) -> cute.Tensor:
    nbytes = vec * dtype.width // 8
    ptr = cute.make_ptr(dtype, base + Int64(index) * nbytes, GMEM, assumed_align=nbytes)
    return cute.make_tensor(ptr, cute.make_layout(vec))


@cute.jit
def debug_delay(
    phase: cutlass.Constexpr[int],
    delay_phase: Int32,
    delay_ns: Int64,
    debug: cutlass.Constexpr[bool],
) -> None:
    if cutlass.const_expr(debug):
        if delay_phase == Int32(phase):
            spin_ns(delay_ns)


def acc_type(dtype: type[cutlass.Numeric]) -> type[cutlass.Numeric]:
    return cutlass.Float32 if dtype in _WIDENED else dtype


@cute.jit
def _min_max(
    a: cute.TensorSSA,
    b: cute.TensorSSA,
    acc_t: cutlass.Constexpr,
    op: cutlass.Constexpr[int],
) -> cute.TensorSSA:
    if cutlass.const_expr(acc_t.is_float):
        bits_t = cutlass.Int32 if acc_t.width == 32 else cutlass.Int64
        a_bits = a.bitcast(bits_t)
        b_bits = b.bitcast(bits_t)
        if cutlass.const_expr(op == ReduceOp.MAX):
            tie = (a_bits & b_bits).bitcast(acc_t)
            return cute.where(a == b, tie, cute.math.max(a, b))
        tie = (a_bits | b_bits).bitcast(acc_t)
        return cute.where(a == b, tie, cute.math.min(a, b))
    if cutlass.const_expr(op == ReduceOp.MAX):
        return cute.math.max(a, b)
    return cute.math.min(a, b)


@cute.jit
def combine(
    a: cute.TensorSSA,
    b: cute.TensorSSA,
    acc_t: cutlass.Constexpr,
    op: cutlass.Constexpr[int],
) -> cute.TensorSSA:
    if cutlass.const_expr(op == ReduceOp.PRODUCT):
        return a * b
    if cutlass.const_expr(op in (ReduceOp.MIN, ReduceOp.MAX)):
        return _min_max(a, b, acc_t, op)
    return a + b


@cute.jit
def convert(x: cute.TensorSSA, dtype: cutlass.Constexpr) -> cute.TensorSSA:
    n = cute.size(x.shape)
    fp8 = x.dtype in _FP8 or dtype in _FP8
    if cutlass.const_expr(not fp8 or n % _FP8_GROUP == 0):
        return x.to(dtype)
    wide = cute.make_rmem_tensor(cute.make_layout(_FP8_GROUP), x.dtype)
    wide.fill(0)
    for i in cutlass.range_constexpr(n):
        wide[i] = x[i]
    converted = wide.load().to(dtype)
    out = cute.make_rmem_tensor(cute.make_layout(n), dtype)
    for i in cutlass.range_constexpr(n):
        out[i] = converted[i]
    return out.load()


@cute.jit
def reduce_vectors(
    tensors: list[cute.Tensor], acc_t: cutlass.Constexpr, op: cutlass.Constexpr[int]
) -> cute.TensorSSA:
    acc = convert(tensors[0].load(), acc_t)
    for t in tensors[1:]:
        acc = combine(acc, convert(t.load(), acc_t), acc_t, op)
    return acc


@cute.jit
def _truncated_quotient(
    x: cute.TensorSSA, d: cutlass.Constexpr[int], acc_t: cutlass.Constexpr
) -> cute.TensorSSA:
    q = x // acc_t(d)
    if cutlass.const_expr(acc_t.signed):
        inexact = x - q * acc_t(d) != acc_t(0)
        return cute.where(inexact & (x < acc_t(0)), q + acc_t(1), q)
    return q


@cute.jit
def finish(
    acc: cute.TensorSSA,
    scale: Float64,
    acc_t: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    op: cutlass.Constexpr[int],
    world_size: cutlass.Constexpr[int],
) -> cute.TensorSSA:
    if cutlass.const_expr(op == ReduceOp.AVG):
        if cutlass.const_expr(acc_t.is_float):
            acc = acc / acc_t(world_size)
        else:
            acc = _truncated_quotient(acc, world_size, acc_t)
    if cutlass.const_expr(op == ReduceOp.PREMUL_SUM):
        acc = acc * acc_t(scale)
    out = convert(acc, dtype)
    if cutlass.const_expr(dtype is cutlass.Float8E5M2):
        out = _e5m2_overflow(acc, out)
    return out


@cute.jit
def _e5m2_overflow(acc: cute.TensorSSA, out: cute.TensorSSA) -> cute.TensorSSA:
    bits = out.bitcast(cutlass.Uint8)
    inf = cute.where(
        acc > Float32(0.0),
        cute.full_like(bits, _E5M2_INF),
        cute.full_like(bits, _E5M2_NEG_INF),
    )
    big = (acc >= Float32(E5M2_OVERFLOW)) | (acc <= Float32(-E5M2_OVERFLOW))
    return cute.where(big, inf, bits).bitcast(cutlass.Float8E5M2)


def compile_stream() -> cuda_driver.CUstream:
    return cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)


def raw_stream() -> int:
    return torch.cuda.current_stream().cuda_stream
