# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses

import torch

from torchpyimpl.distributed.comms.pyccl._ops import ACC_DTYPES, LEVEL_ONE_OPS, ReduceOp


_PRECISION: dict[torch.dtype, int] = {
    torch.float16: 11,
    torch.bfloat16: 8,
    torch.float32: 24,
    torch.float64: 53,
}
_MIN_EXPONENT: dict[torch.dtype, int] = {
    torch.float16: -14,
    torch.bfloat16: -126,
    torch.float32: -126,
    torch.float64: -1022,
}
_BITS_VIEW: dict[torch.dtype, torch.dtype] = {
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
    torch.int8: torch.int8,
    torch.uint8: torch.uint8,
    torch.int32: torch.int32,
    torch.int64: torch.int64,
    torch.bool: torch.uint8,
}


def precision(dtype: torch.dtype) -> int:
    if dtype not in _PRECISION:
        raise ValueError(f"no floating-point format data for {dtype}")
    return _PRECISION[dtype]


def unit_roundoff(dtype: torch.dtype) -> float:
    return 2.0 ** -precision(dtype)


def ulp(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    p = precision(dtype)
    mag = x.to(torch.float64).abs()
    _, e = torch.frexp(mag)
    emin = _MIN_EXPONENT[dtype]
    exp = torch.where(mag == 0, torch.full_like(e, emin), torch.clamp(e - 1, min=emin))
    out = torch.ldexp(torch.ones_like(mag), exp - (p - 1))
    return torch.where(torch.isfinite(mag), out, torch.full_like(mag, float("nan")))


def bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(_BITS_VIEW[x.dtype])


def round_to(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    x = x.to(torch.float64)
    if dtype == torch.float64:
        return x.clone()
    near = x.to(dtype)
    neg_inf = torch.full_like(near, float("-inf"))
    pos_inf = torch.full_like(near, float("inf"))
    cands = torch.stack(
        [torch.nextafter(near, neg_inf), near, torch.nextafter(near, pos_inf)]
    )
    dist = (cands.to(torch.float64) - x).abs()
    dist = torch.where(torch.isnan(dist), torch.full_like(dist, float("inf")), dist)
    best = dist == dist.min(dim=0, keepdim=True).values
    even = (bits(cands) & 1) == 0
    pick = torch.where(
        (best & even).any(dim=0),
        (best & even).byte().argmax(dim=0),
        best.byte().argmax(0),
    )
    out = cands.gather(0, pick.unsqueeze(0)).squeeze(0)

    fmax = torch.finfo(dtype).max
    threshold = fmax + 0.5 * float(ulp(torch.tensor(fmax), dtype))
    big = x.abs() >= threshold
    out = torch.where(big, torch.copysign(pos_inf, x.to(dtype)), out)
    out = torch.where(
        ~big & torch.isinf(out) & torch.isfinite(x), near.sign() * fmax, out
    )
    out = torch.where(torch.isnan(x), torch.full_like(out, float("nan")), out)
    return torch.where(x == 0, near, out)


def _min_max(a: torch.Tensor, b: torch.Tensor, op: ReduceOp) -> torch.Tensor:
    if not a.dtype.is_floating_point:
        return torch.maximum(a, b) if op is ReduceOp.MAX else torch.minimum(a, b)
    if op is ReduceOp.MAX:
        tie, pick = bits(a) & bits(b), torch.fmax(a, b)
    else:
        tie, pick = bits(a) | bits(b), torch.fmin(a, b)
    return torch.where(a == b, tie.view(a.dtype), pick)


def _combine(a: torch.Tensor, b: torch.Tensor, op: ReduceOp) -> torch.Tensor:
    if op is ReduceOp.PRODUCT:
        return a * b
    if op in (ReduceOp.MIN, ReduceOp.MAX):
        return _min_max(a, b, op)
    return a + b


def _fold(inputs: list[torch.Tensor], op: ReduceOp, dtype: torch.dtype) -> torch.Tensor:
    acc = inputs[0].to(dtype)
    for x in inputs[1:]:
        acc = _combine(acc, x.to(dtype), op)
    return acc


def reference(
    inputs: list[torch.Tensor],
    op: ReduceOp = ReduceOp.SUM,
    factor: float | None = None,
) -> torch.Tensor:
    if not inputs[0].dtype.is_floating_point:
        return contract(inputs, op, factor)
    acc = _fold(inputs, op, torch.float64)
    if op is ReduceOp.AVG:
        acc = acc / len(inputs)
    if op is ReduceOp.PREMUL_SUM:
        acc = acc * _factor(factor)
    return acc


def contract(
    inputs: list[torch.Tensor],
    op: ReduceOp = ReduceOp.SUM,
    factor: float | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dtype = inputs[0].dtype
    acc_dtype = ACC_DTYPES[dtype]
    acc = _fold(inputs, op, acc_dtype)
    if op is ReduceOp.AVG:
        if dtype.is_floating_point:
            acc = acc / torch.tensor(len(inputs), dtype=acc_dtype)
        else:
            acc = torch.div(acc, len(inputs), rounding_mode="trunc").to(acc_dtype)
    if op is ReduceOp.PREMUL_SUM:
        acc = acc * torch.tensor(_factor(factor), dtype=torch.float64).to(acc_dtype)
    return acc.to(out_dtype or dtype)


def contract_levels(
    groups: list[list[torch.Tensor]],
    op: ReduceOp = ReduceOp.SUM,
    factor: float | None = None,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    dtype = groups[0][0].dtype
    acc_dtype = ACC_DTYPES[dtype]
    partials = [contract(g, LEVEL_ONE_OPS.get(op, op), None, out_dtype) for g in groups]
    world_size = sum(len(g) for g in groups)
    acc = _fold(partials, op, acc_dtype)
    if op is ReduceOp.AVG:
        if dtype.is_floating_point:
            acc = acc / torch.tensor(world_size, dtype=acc_dtype)
        else:
            acc = torch.div(acc, world_size, rounding_mode="trunc").to(acc_dtype)
    if op is ReduceOp.PREMUL_SUM:
        acc = acc * torch.tensor(_factor(factor), dtype=torch.float64).to(acc_dtype)
    return acc.to(out_dtype or dtype)


def sum_overflows(inputs: list[torch.Tensor]) -> torch.Tensor:
    acc_dtype = ACC_DTYPES[inputs[0].dtype]
    total = _fold(inputs, ReduceOp.SUM, torch.float64).abs()
    return total >= torch.finfo(acc_dtype).max


def _factor(factor: float | None) -> float:
    if factor is None:
        raise ValueError("PREMUL_SUM needs a factor")
    return factor


def _smallest_subnormal(dtype: torch.dtype) -> float:
    return 2.0 ** (_MIN_EXPONENT[dtype] - precision(dtype) + 1)


def _gamma(k: int, u: float) -> float:
    return k * u / (1 - k * u)


def error_bound(
    inputs: list[torch.Tensor],
    op: ReduceOp = ReduceOp.SUM,
    factor: float | None = None,
    *,
    acc_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    out_dtype = inputs[0].dtype
    acc_dtype = acc_dtype or ACC_DTYPES[out_dtype]
    n = len(inputs)
    u = unit_roundoff(acc_dtype)
    ref = reference(inputs, op, factor).abs()
    abs_sum = _fold([x.abs() for x in inputs], ReduceOp.SUM, torch.float64)
    sum_err = _gamma(n - 1, u) * abs_sum + n * unit_roundoff(torch.float64) * abs_sum
    if op is ReduceOp.SUM:
        bound = sum_err
    elif op is ReduceOp.AVG:
        bound = sum_err / n + u * (ref + sum_err / n)
    elif op is ReduceOp.PREMUL_SUM:
        f = abs(_factor(factor))
        bound = (1 + u) * f * sum_err + 2 * u * (ref + f * sum_err)
    elif op is ReduceOp.PRODUCT:
        bound = _gamma(n, u) * ref
    else:
        bound = torch.zeros_like(ref)
    if op in (ReduceOp.AVG, ReduceOp.PREMUL_SUM, ReduceOp.PRODUCT):
        bound = bound + n * _smallest_subnormal(acc_dtype)
    if precision(out_dtype) < precision(acc_dtype):
        bound = bound + 0.5 * ulp(ref + bound, out_dtype)
    return bound


@dataclasses.dataclass(frozen=True)
class ErrorStats:
    numel: int
    max_abs_error: float
    max_ulp_error: float
    mean_ulp_error: float
    correctly_rounded: float
    bound_violations: int
    nonfinite_mismatches: int


def error_stats(
    out: torch.Tensor, ref: torch.Tensor, bound: torch.Tensor | None = None
) -> ErrorStats:
    out = out.detach().cpu().reshape(-1)
    ref = ref.detach().cpu().to(torch.float64).reshape(-1)
    expected = round_to(ref, out.dtype)
    o = out.to(torch.float64)
    e = expected.to(torch.float64)
    nonfinite = (
        (torch.isnan(o) != torch.isnan(e))
        | (torch.isinf(o) != torch.isinf(e))
        | (torch.isinf(o) & torch.isinf(e) & (o != e))
    )
    finite = torch.isfinite(o) & torch.isfinite(ref)
    err = torch.where(finite, (o - ref).abs(), torch.zeros_like(ref))
    ulp_err = torch.where(finite, err / ulp(ref, out.dtype), torch.zeros_like(ref))
    rounded = (bits(out) == bits(expected)) | (torch.isnan(o) & torch.isnan(e))
    violations = 0
    if bound is not None:
        b = bound.detach().cpu().to(torch.float64).reshape(-1)
        violations = int((finite & (err > b)).sum())
    numel = out.numel()
    return ErrorStats(
        numel=numel,
        max_abs_error=float(err.max()) if numel else 0.0,
        max_ulp_error=float(ulp_err.max()) if numel else 0.0,
        mean_ulp_error=float(ulp_err.mean()) if numel else 0.0,
        correctly_rounded=float(rounded.double().mean()) if numel else 1.0,
        bound_violations=violations,
        nonfinite_mismatches=int(nonfinite.sum()),
    )


def first_bitwise_mismatch(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[int, float, float] | None:
    a = a.detach().cpu().reshape(-1)
    b = b.detach().cpu().reshape(-1)
    if a.dtype != b.dtype or a.numel() != b.numel():
        raise ValueError(
            f"cannot compare {a.dtype}[{a.numel()}] with {b.dtype}[{b.numel()}]"
        )
    diff = (bits(a) != bits(b)).nonzero()
    if diff.numel() == 0:
        return None
    i = int(diff[0, 0])
    return i, float(a[i]), float(b[i])
