# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import itertools
import random

import pytest
import torch

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


_LOW = [torch.bfloat16, torch.float16]
_ALL = [torch.bfloat16, torch.float16, torch.float32]
_FP8 = [torch.float8_e4m3fn, torch.float8_e5m2]


def _grid(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    values = raw.view(dtype)
    keep = torch.isfinite(values) & (raw != torch.iinfo(torch.int16).min)
    values, raw = values[keep].double(), raw[keep]
    order = torch.argsort(values)
    return values[order], raw[order]


def _brute_round(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    grid, raw = _grid(dtype)
    i = torch.searchsorted(grid, x).clamp(1, grid.numel() - 1)
    lo, hi = grid[i - 1], grid[i]
    d_lo, d_hi = (x - lo).abs(), (hi - x).abs()
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (raw[i] % 2 == 0))
    return torch.where(pick_hi, raw[i], raw[i - 1])


def _probe_values(dtype: torch.dtype, n: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    grid, _ = _grid(dtype)
    fmax = torch.finfo(dtype).max
    tiny = torch.finfo(dtype).smallest_normal * 2.0 ** -(T.precision(dtype) - 1)
    lo_exp, hi_exp = torch.log2(torch.tensor(tiny)), torch.log2(torch.tensor(fmax))
    exps = torch.rand(n, generator=gen, dtype=torch.float64) * (hi_exp - lo_exp)
    signs = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).double()
    spread = signs * torch.exp2(exps + lo_exp)
    j = torch.randint(0, grid.numel() - 1, (n,), generator=gen)
    mid = (grid[j] + grid[j + 1]) / 2
    nudge = mid * 2.0**-40
    probes = torch.cat([spread, mid, mid + nudge, mid - nudge])
    return probes[probes.abs() < fmax]


@pytest.mark.parametrize("dtype", _LOW)
def test_round_to_matches_brute_force(dtype: torch.dtype) -> None:
    x = _probe_values(dtype, 20_000)
    got = T.bits(T.round_to(x, dtype))
    want = _brute_round(x, dtype)
    bad = (got != want).nonzero()
    assert bad.numel() == 0, (dtype, x[bad[:5, 0]].tolist())


def test_round_to_rounds_one_time() -> None:
    x = torch.tensor([1 + 2**-8 + 2**-30], dtype=torch.float64)
    assert x.to(torch.float32).to(torch.bfloat16).item() == 1.0
    assert T.round_to(x, torch.bfloat16).item() == 1 + 2**-7


@pytest.mark.parametrize("dtype", _ALL)
def test_round_to_overflow_and_special_values(dtype: torch.dtype) -> None:
    fmax = torch.finfo(dtype).max
    half_ulp = 0.5 * float(T.ulp(torch.tensor(fmax), dtype))
    x = torch.tensor(
        [fmax + half_ulp * 0.99, fmax + half_ulp, -(fmax + half_ulp), float("nan")],
        dtype=torch.float64,
    )
    out = T.round_to(x, dtype)
    assert out[0].item() == fmax
    assert out[1].item() == float("inf")
    assert out[2].item() == float("-inf")
    assert torch.isnan(out[3])
    zeros = T.round_to(torch.tensor([-0.0, 0.0], dtype=torch.float64), dtype)
    assert torch.signbit(zeros).tolist() == [True, False]


def _fp8_probes(dtype: torch.dtype) -> torch.Tensor:
    grid = torch.arange(128, dtype=torch.int32).to(torch.uint8).view(dtype).float()
    grid = grid[torch.isfinite(grid)]
    mid = (grid[:-1] + grid[1:]) / 2
    nudge = mid * 2.0**-20
    top = float(grid[-1])
    edges = torch.tensor(
        [top * 1.03, top * 1.0625, top * 1.07, top * 2, float("inf"), 2.0**-30]
    )
    gen = torch.Generator().manual_seed(2)
    spread = torch.exp2(torch.rand(20_000, generator=gen) * 40 - 25)
    x = torch.cat([grid, mid, mid + nudge, mid - nudge, edges, spread])
    return torch.cat([x, -x])


@pytest.mark.parametrize("dtype", _FP8)
def test_fp8_round_to_matches_the_torch_conversion(dtype: torch.dtype) -> None:
    x = _fp8_probes(dtype)
    got = T.bits(T.round_to(x.double(), dtype))
    want = T.bits(x.to(dtype))
    bad = (got != want).nonzero()
    assert bad.numel() == 0, (dtype, x[bad[:5, 0]].tolist())


def test_fp8_overflow_rules() -> None:
    inf = float("inf")
    big = torch.tensor([463.9, 464.0, 1e6, inf, -inf], dtype=torch.float64)
    assert T.round_to(big, torch.float8_e4m3fn).float().tolist() == [
        448.0,
        448.0,
        448.0,
        448.0,
        -448.0,
    ]
    big = torch.tensor([61439.9, 61440.0, 1e6, inf, -1e6], dtype=torch.float64)
    assert T.round_to(big, torch.float8_e5m2).float().tolist() == [
        57344.0,
        inf,
        inf,
        inf,
        -inf,
    ]
    nan = torch.tensor([float("nan")], dtype=torch.float64)
    for dtype in _FP8:
        assert torch.isnan(T.round_to(nan, dtype).float()).all()
        zeros = T.round_to(torch.tensor([-0.0, 0.0, -(2.0**-30)]), dtype)
        assert torch.signbit(zeros.float()).tolist() == [True, False, True]


@pytest.mark.parametrize("dtype", _ALL + _FP8)
def test_ulp_known_values(dtype: torch.dtype) -> None:
    p = T.precision(dtype)
    tiny = torch.finfo(dtype).smallest_normal * 2.0 ** -(p - 1)
    x = torch.tensor([1.0, -1.0, 3.0, 0.0, tiny], dtype=torch.float64)
    expected = [2.0 ** -(p - 1), 2.0 ** -(p - 1), 2.0 ** -(p - 2), tiny, tiny]
    assert T.ulp(x, dtype).tolist() == expected


def _fp32_accumulate(inputs: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    acc = inputs[0].float()
    for x in inputs[1:]:
        acc = acc + x.float()
    return acc.to(dtype)


def _rounded_each_step(inputs: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    acc = inputs[0]
    for x in inputs[1:]:
        acc = (acc.float() + x.float()).to(dtype)
    return acc


@pytest.mark.parametrize("dtype", _ALL)
@pytest.mark.parametrize("pattern", [T.Pattern.NORMAL, T.Pattern.CANCEL])
@pytest.mark.parametrize("world_size", [2, 3, 8])
def test_sum_bound_holds_for_fp32_accumulation(
    dtype: torch.dtype, pattern: T.Pattern, world_size: int
) -> None:
    inputs = T.make_inputs(pattern, world_size, 50_000, dtype)
    ref = T.reference(inputs)
    bound = T.error_bound(inputs)
    stats = T.error_stats(_fp32_accumulate(inputs, dtype), ref, bound)
    assert stats.bound_violations == 0, stats
    assert stats.nonfinite_mismatches == 0, stats


@pytest.mark.parametrize("dtype", _LOW)
def test_sum_bound_rejects_rounding_after_each_step(dtype: torch.dtype) -> None:
    inputs = T.make_inputs(T.Pattern.CANCEL, 8, 50_000, dtype)
    bound = T.error_bound(inputs)
    stats = T.error_stats(_rounded_each_step(inputs, dtype), T.reference(inputs), bound)
    assert stats.bound_violations > 0, stats


def test_error_stats_counts_each_kind_of_error() -> None:
    inputs = T.make_inputs(T.Pattern.NORMAL, 4, 1000, torch.bfloat16)
    ref = T.reference(inputs)
    bound = T.error_bound(inputs)
    out = _fp32_accumulate(inputs, torch.bfloat16)
    clean = T.error_stats(out, ref, bound)
    assert clean.bound_violations == 0
    assert clean.correctly_rounded > 0.99

    bad = out.clone()
    bad[10] = bad[10].double() + 4 * T.ulp(bad[10:11], torch.bfloat16)[0]
    bad[20] = float("nan")
    stats = T.error_stats(bad, ref, bound)
    assert stats.bound_violations == 1
    assert stats.nonfinite_mismatches == 1
    assert T.first_bitwise_mismatch(bad, out) is not None
    assert T.first_bitwise_mismatch(out, out.clone()) is None


@pytest.mark.parametrize("dtype", _ALL)
@pytest.mark.parametrize("world_size", [2, 5, 8])
def test_exact_pattern_sums_exactly_in_any_order(
    dtype: torch.dtype, world_size: int
) -> None:
    inputs = T.make_inputs(T.Pattern.EXACT, world_size, 4096, dtype)
    want = T.round_to(T.reference(inputs), dtype)
    orders = list(itertools.permutations(range(world_size)))
    for order in random.Random(0).sample(orders, min(len(orders), 20)):
        got = _rounded_each_step([inputs[r] for r in order], dtype)
        assert T.first_bitwise_mismatch(got, want) is None, order


def test_neg_zero_reference_keeps_the_sign() -> None:
    inputs = T.make_inputs(T.Pattern.NEG_ZERO, 4, 16, torch.bfloat16)
    assert torch.signbit(T.round_to(T.reference(inputs), torch.bfloat16)).all()


def test_special_pattern_reference_has_each_special_value() -> None:
    inputs = T.make_inputs(T.Pattern.SPECIAL, 4, 10_000, torch.bfloat16)
    expected = T.round_to(T.reference(inputs), torch.bfloat16)
    assert torch.isnan(expected).any()
    assert (expected == float("inf")).any()
    assert torch.signbit(expected[expected == 0]).any()


@pytest.mark.parametrize("pattern", list(T.Pattern))
def test_make_input_is_deterministic(pattern: T.Pattern) -> None:
    a = T.make_input(pattern, 1, 4, 512, torch.bfloat16, seed=3)
    b = T.make_input(pattern, 1, 4, 512, torch.bfloat16, seed=3)
    assert T.first_bitwise_mismatch(a, b) is None
    if pattern is not T.Pattern.NEG_ZERO:
        c = T.make_input(pattern, 2, 4, 512, torch.bfloat16, seed=3)
        assert T.first_bitwise_mismatch(a, c) is not None


_FLOAT_OPS = [op for op in ReduceOp if op is not ReduceOp.SUM]
_SCALED = (ReduceOp.AVG, ReduceOp.PREMUL_SUM)


@pytest.mark.parametrize("op", _SCALED)
def test_scaled_ops_overflow_when_the_sum_overflows(op: ReduceOp) -> None:
    big = torch.full((1,), torch.finfo(torch.bfloat16).max, dtype=torch.bfloat16)
    assert T.sum_overflows([big, big]).all()
    out = T.contract([big, big], op, 0.5 if op is ReduceOp.PREMUL_SUM else None)
    assert torch.isinf(out).all()


@pytest.mark.parametrize("dtype", [*_ALL, torch.float64])
def test_min_max_skip_nan_and_order_signed_zeros(dtype: torch.dtype) -> None:
    nan, inf = float("nan"), float("inf")
    a = torch.tensor([nan, 1.0, nan, -0.0, 0.0, 1.0], dtype=dtype)
    b = torch.tensor([1.0, nan, nan, 0.0, -0.0, -inf], dtype=dtype)
    for xs in ([a, b], [b, a]):
        hi = T.contract(xs, ReduceOp.MAX)
        lo = T.contract(xs, ReduceOp.MIN)
        assert torch.isnan(hi).tolist() == [False, False, True, False, False, False]
        assert hi[[0, 1, 3, 4, 5]].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
        assert not torch.signbit(hi[[3, 4]]).any()
        assert lo[[0, 1, 3, 4, 5]].tolist() == [1.0, 1.0, -0.0, -0.0, -inf]
        assert torch.signbit(lo[[3, 4]]).all()


def test_integer_avg_truncates_toward_zero() -> None:
    x = torch.tensor([7, -7, 5, 1], dtype=torch.int32)
    assert T.contract([x, 2 * x], ReduceOp.AVG).tolist() == [10, -10, 7, 1]


@pytest.mark.parametrize("op", [ReduceOp.SUM, ReduceOp.AVG, ReduceOp.PRODUCT])
def test_integer_ops_wrap_around(op: ReduceOp) -> None:
    x = torch.tensor([100, -100], dtype=torch.int8)
    want = {
        ReduceOp.SUM: [-56, 56],
        ReduceOp.AVG: [-28, 28],
        ReduceOp.PRODUCT: [16, 16],
    }
    assert T.contract([x, x], op).tolist() == want[op]


def test_premul_sum_rounds_one_time() -> None:
    x = torch.tensor([1.0, 3.0], dtype=torch.bfloat16)
    out = T.contract([x, x], ReduceOp.PREMUL_SUM, 0.1)
    assert out.float().tolist() == [0.2001953125, 0.6015625]
    ref = T.reference([x, x], ReduceOp.PREMUL_SUM, 0.1)
    assert torch.equal(T.bits(out), T.bits(T.round_to(ref, torch.bfloat16)))


@pytest.mark.parametrize("op", _FLOAT_OPS)
@pytest.mark.parametrize("dtype", [*_ALL, torch.float64])
@pytest.mark.parametrize(
    "pattern", [T.Pattern.NORMAL, T.Pattern.CANCEL, T.Pattern.SPECIAL]
)
@pytest.mark.parametrize("world_size", [2, 3, 8])
def test_contract_is_within_the_error_bound(
    op: ReduceOp, dtype: torch.dtype, pattern: T.Pattern, world_size: int
) -> None:
    factor = 1 / 3 if op is ReduceOp.PREMUL_SUM else None
    inputs = T.make_inputs(pattern, world_size, 20_000, dtype)
    keep = ~T.sum_overflows(inputs) if op in _SCALED else slice(None)
    stats = T.error_stats(
        T.contract(inputs, op, factor)[keep],
        T.reference(inputs, op, factor)[keep],
        T.error_bound(inputs, op, factor)[keep],
    )
    assert stats.bound_violations == 0, stats
    assert stats.nonfinite_mismatches == 0, stats
