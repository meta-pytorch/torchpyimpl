# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import enum

import torch

from torchpyimpl.distributed.comms.pyccl.testing.numerics import precision


class Pattern(enum.Enum):
    NORMAL = "normal"
    EXACT = "exact"
    CANCEL = "cancel"
    NEG_ZERO = "neg_zero"
    SPECIAL = "special"


_PATTERN_IDS: dict[Pattern, int] = {p: i for i, p in enumerate(Pattern)}
_EXACT_MAX: int = 1024


def _generator(pattern: Pattern, rank: int, seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(
        seed * 1_000_003 + rank * 7_919 + _PATTERN_IDS[pattern]
    )


def exact_magnitude(dtype: torch.dtype, world_size: int) -> int:
    return max(1, min(_EXACT_MAX, 2 ** precision(dtype) // world_size))


def _hashed(numel: int, rank: int, seed: int) -> torch.Tensor:
    h = torch.arange(numel, dtype=torch.int64) * 2_654_435_761
    h = (h + rank * 40_503 + seed * 97 + 0x9E37) % (1 << 32)
    return h ^ (h >> 13)


def make_input(
    pattern: Pattern,
    rank: int,
    world_size: int,
    numel: int,
    dtype: torch.dtype,
    *,
    seed: int = 0,
) -> torch.Tensor:
    gen = _generator(pattern, rank, seed)
    if dtype == torch.uint64:
        return torch.randint(
            -(2**63), 2**63 - 1, (numel,), generator=gen, dtype=torch.int64
        ).view(torch.uint64)
    if not dtype.is_floating_point:
        info = torch.iinfo(dtype)
        return torch.randint(
            info.min, info.max, (numel,), generator=gen, dtype=torch.int64
        ).to(dtype)
    if pattern is Pattern.NORMAL:
        return torch.randn(numel, generator=gen).to(dtype)
    if pattern is Pattern.EXACT:
        k = exact_magnitude(dtype, world_size)
        return (_hashed(numel, rank, seed) % (2 * k + 1) - k).to(dtype)
    if pattern is Pattern.CANCEL:
        big = float(2 ** (precision(dtype) // 2))
        sign = 1.0 if rank % 2 == 0 else -1.0
        if world_size % 2 == 1 and rank == world_size - 1:
            sign = 0.0
        small = torch.randn(numel, generator=gen)
        return (sign * big + small).to(dtype)
    if pattern is Pattern.NEG_ZERO:
        return torch.full((numel,), -0.0, dtype=dtype)
    return _special(rank, numel, dtype, gen)


def _special(
    rank: int, numel: int, dtype: torch.dtype, gen: torch.Generator
) -> torch.Tensor:
    x = torch.randn(numel, generator=gen).to(dtype).double()
    idx = torch.arange(numel)
    info = torch.finfo(dtype)
    x[idx % 97 == rank * 3] = float("nan")
    if rank == 0:
        x[idx % 89 == 1] = float("inf")
        x[idx % 83 == 2] = float("inf")
    if rank == 1:
        x[idx % 89 == 1] = float("-inf")
    x[idx % 79 == 3] = info.max
    x[idx % 73 == 4] = -0.0
    x[idx % 67 == 6] = -0.0 if rank % 2 else 0.0
    x[idx % 61 == 7] = 0.0 if rank % 2 else -0.0
    x[idx % 71 == 5] = info.smallest_normal * 2.0 ** -(precision(dtype) - 1)
    return x.to(dtype)


def make_inputs(
    pattern: Pattern,
    world_size: int,
    numel: int,
    dtype: torch.dtype,
    *,
    seed: int = 0,
) -> list[torch.Tensor]:
    return [
        make_input(pattern, r, world_size, numel, dtype, seed=seed)
        for r in range(world_size)
    ]
