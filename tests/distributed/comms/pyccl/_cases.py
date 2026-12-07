# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import itertools
import random
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterator

    from torchpyimpl.distributed.comms.pyccl import Communicator

import _world
import torch

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
FLOATS = (torch.bfloat16, torch.float16, torch.float32, torch.float64, *FP8)
INTS = (torch.int8, torch.uint8, torch.int32, torch.uint32, torch.int64, torch.uint64)
DTYPES = FLOATS + INTS
REDUCTIONS = ("all_reduce", "reduce", "reduce_scatter", "reduce_scatter_wide")
EXCHANGES = ("all_gather", "all_to_all", "broadcast", "gather", "scatter")
P2P = ("ring", "all_pairs")
FAMILIES = {
    "all_reduce": ("all_reduce",),
    "reduce": ("reduce", "reduce_scatter", "reduce_scatter_wide"),
    "exchange": EXCHANGES,
    "p2p": P2P,
}
_SCATTERED = ("reduce_scatter", "reduce_scatter_wide", "all_to_all", "scatter")
WIDE_INPUTS = (torch.bfloat16, torch.float16, *FP8)
_ROOTED = ("reduce", "broadcast", "gather", "scatter")
FACTOR = 1 / 3


@dataclasses.dataclass(frozen=True)
class Case:
    collective: str
    dtype: torch.dtype
    numel: int
    op: ReduceOp = ReduceOp.SUM
    pattern: T.Pattern = T.Pattern.NORMAL
    root: int = 0
    offset: int = 0
    seed: int = 0

    @property
    def factor(self) -> float | None:
        return FACTOR if self.op is ReduceOp.PREMUL_SUM else None

    def __str__(self) -> str:
        op = f"/{self.op.name}" if self.collective in REDUCTIONS else ""
        root = f"/root={self.root}" if self.collective in _ROOTED else ""
        return (
            f"{self.collective}{op}/{self.dtype}/{self.pattern.value}/n={self.numel}"
            f"{root}/offset={self.offset}"
        )


def ops(dtype: torch.dtype) -> list[ReduceOp]:
    return [
        op for op in ReduceOp if dtype.is_floating_point or op != ReduceOp.PREMUL_SUM
    ]


def patterns(dtype: torch.dtype, op: ReduceOp) -> list[T.Pattern]:
    if not dtype.is_floating_point:
        return [T.Pattern.NORMAL]
    if op in (ReduceOp.MIN, ReduceOp.MAX, ReduceOp.SUM):
        return [T.Pattern.NORMAL, T.Pattern.SPECIAL, T.Pattern.NEG_ZERO]
    return [T.Pattern.NORMAL, T.Pattern.SPECIAL]


def cases(
    family: str,
    world_size: int,
    dtypes: tuple[torch.dtype, ...] = DTYPES,
    sizes: tuple[int, ...] = (1, 37, 4096, 70_001),
) -> Iterator[Case]:
    roots = sorted({0, world_size - 1})
    for collective in FAMILIES[family]:
        for dtype, numel in itertools.product(dtypes, sizes):
            if collective == "reduce_scatter_wide" and dtype not in WIDE_INPUTS:
                continue
            offset = numel % 2
            if collective in REDUCTIONS:
                for op in ops(dtype):
                    for pattern in patterns(dtype, op):
                        for root in roots if collective in _ROOTED else [0]:
                            yield Case(
                                collective, dtype, numel, op, pattern, root, offset
                            )
            else:
                for root in roots if collective in _ROOTED else [0]:
                    yield Case(collective, dtype, numel, root=root, offset=offset)


def random_cases(world_size: int, count: int, seed: int) -> list[Case]:
    rng = random.Random(seed)
    out = []
    for i in range(count):
        collective = rng.choice(REDUCTIONS + EXCHANGES + P2P)
        dtype = rng.choice((torch.bfloat16, torch.float32, torch.int32))
        if collective == "reduce_scatter_wide":
            dtype = rng.choice(WIDE_INPUTS)
        op = rng.choice(ops(dtype)) if collective in REDUCTIONS else ReduceOp.SUM
        out.append(
            Case(
                collective,
                dtype,
                rng.choice((5, 3000, 9000, 40_000)),
                op,
                root=rng.randrange(world_size),
                offset=rng.randrange(2),
                seed=i,
            )
        )
    return out


def inputs(case: Case, world_size: int) -> list[torch.Tensor]:
    numel = case.numel * (world_size if case.collective in _SCATTERED else 1)
    return T.make_inputs(case.pattern, world_size, numel, case.dtype, seed=case.seed)


@dataclasses.dataclass
class Buffers:
    input: torch.Tensor
    output: torch.Tensor | None


def prepare(
    case: Case, rank: int, world_size: int, xs: list[torch.Tensor], device: Any
) -> Buffers:
    offset = case.offset * (rank % 2)
    x = _world.guarded(xs[rank], device, offset)
    n = case.numel
    sizes = {
        "reduce_scatter": n,
        "reduce_scatter_wide": n,
        "all_gather": world_size * n,
        "all_to_all": world_size * n,
        "gather": world_size * n if rank == case.root else 0,
        "scatter": n,
        "ring": n,
        "all_pairs": world_size * n,
    }
    if case.collective not in sizes or sizes[case.collective] == 0:
        return Buffers(x, None)
    wide = case.collective == "reduce_scatter_wide"
    out = torch.zeros(
        sizes[case.collective], dtype=torch.float32 if wide else case.dtype
    )
    return Buffers(x, _world.guarded(out, device, offset))


def run(comm: Communicator, case: Case, b: Buffers) -> None:
    rank, w, n = comm.rank, comm.world_size, case.numel
    c = case.collective
    if c == "all_reduce":
        comm.all_reduce(b.input, case.op, factor=case.factor)
    elif c == "reduce":
        comm.reduce(b.input, case.root, case.op, factor=case.factor)
    elif c in ("reduce_scatter", "reduce_scatter_wide"):
        comm.reduce_scatter(_out(b), b.input, case.op, factor=case.factor)
    elif c == "all_gather":
        comm.all_gather(_out(b), b.input)
    elif c == "all_to_all":
        comm.all_to_all(_out(b), b.input)
    elif c == "broadcast":
        comm.broadcast(b.input, case.root)
    elif c == "gather":
        comm.gather(b.output, b.input, case.root)
    elif c == "scatter":
        comm.scatter(_out(b), b.input if rank == case.root else None, case.root)
    elif c == "ring":
        comm.batch_p2p([(b.input, (rank + 1) % w)], [(_out(b), (rank - 1) % w)])
    else:
        out = _out(b)
        peers = [p for p in range(w) if p != rank]
        comm.batch_p2p(
            [(b.input, p) for p in peers],
            [(out[p * n : (p + 1) * n], p) for p in peers],
        )


def _out(b: Buffers) -> torch.Tensor:
    if b.output is None:
        raise ValueError("the case needs an output buffer")
    return b.output


def result(case: Case, b: Buffers) -> torch.Tensor | None:
    if case.collective in ("all_reduce", "reduce", "broadcast"):
        return b.input
    return b.output


def expected(
    case: Case, rank: int, world_size: int, xs: list[torch.Tensor]
) -> torch.Tensor | None:
    n, root, c = case.numel, case.root, case.collective
    if c == "all_reduce":
        return T.contract(xs, case.op, case.factor)
    if c == "reduce":
        return T.contract(xs, case.op, case.factor) if rank == root else xs[rank]
    if c in ("reduce_scatter", "reduce_scatter_wide"):
        parts = [x[rank * n : (rank + 1) * n] for x in xs]
        wide = torch.float32 if c == "reduce_scatter_wide" else None
        return T.contract(parts, case.op, case.factor, wide)
    if c == "all_gather":
        return torch.cat(xs)
    if c == "all_to_all":
        return torch.cat([x[rank * n : (rank + 1) * n] for x in xs])
    if c == "broadcast":
        return xs[root]
    if c == "gather":
        return torch.cat(xs) if rank == root else None
    if c == "scatter":
        return xs[root][rank * n : (rank + 1) * n]
    if c == "ring":
        return xs[(rank - 1) % world_size]
    zero = torch.zeros(n, dtype=case.dtype)
    return torch.cat([zero if p == rank else x for p, x in enumerate(xs)])


def check(
    case: Case, rank: int, world_size: int, xs: list[torch.Tensor], b: Buffers
) -> dict[str, Any]:
    want = expected(case, rank, world_size, xs)
    got = result(case, b)
    if want is None or got is None:
        return {"case": str(case), "mismatch": None, "digest": ""}
    r = _world.compare(got.cpu(), want)
    guards = _world.guards_intact(b.input) and (
        b.output is None or _world.guards_intact(b.output)
    )
    return {
        "case": str(case),
        "mismatch": r["mismatch"] if guards else "guard band changed",
        "digest": r["digest"],
    }
