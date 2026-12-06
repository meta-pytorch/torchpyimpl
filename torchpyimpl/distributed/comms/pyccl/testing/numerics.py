# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses

import torch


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
}
_OPS: tuple[str, ...] = ("sum", "avg", "max", "min", "prod")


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


def reference(inputs: list[torch.Tensor], op: str = "sum") -> torch.Tensor:
    if op not in _OPS:
        raise ValueError(f"op must be one of {_OPS}, got {op!r}")
    acc = inputs[0].to(torch.float64).clone()
    for x in inputs[1:]:
        y = x.to(torch.float64)
        if op in ("sum", "avg"):
            acc = acc + y
        elif op == "prod":
            acc = acc * y
        elif op == "max":
            acc = torch.maximum(acc, y)
        else:
            acc = torch.minimum(acc, y)
    if op == "avg":
        acc = acc / len(inputs)
    return acc


def fp32_accumulated_sum(inputs: list[torch.Tensor]) -> torch.Tensor:
    acc = inputs[0].to(torch.float32)
    for x in inputs[1:]:
        acc = acc + x.to(torch.float32)
    return acc.to(inputs[0].dtype)


def sum_error_bound(
    inputs: list[torch.Tensor], acc_dtype: torch.dtype, out_dtype: torch.dtype
) -> torch.Tensor:
    n = len(inputs)
    abs_sum = torch.zeros_like(inputs[0], dtype=torch.float64)
    for x in inputs:
        abs_sum = abs_sum + x.to(torch.float64).abs()
    k = n - 1
    u = unit_roundoff(acc_dtype)
    bound = (k * u / (1 - k * u)) * abs_sum
    bound = bound + n * unit_roundoff(torch.float64) * abs_sum
    if precision(out_dtype) < precision(acc_dtype):
        mag = reference(inputs).abs() + bound
        bound = bound + 0.5 * ulp(mag, out_dtype)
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
