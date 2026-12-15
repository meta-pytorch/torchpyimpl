# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import BACKEND, FLOAT8, wait, world_size


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    Tensors = list[torch.Tensor]
    Run = Callable[[str, bool, Tensors], Tensors]
    Data = Callable[[int], tuple[Tensors, Tensors]]
    Builder = Callable[[int, int, "tuple[torch.dtype, ...]", bool], "list[_Case]"]


pytestmark = pytest.mark.multi_gpu

R = dist.ReduceOp
REFERENCE = "nccl"

FLOATS = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
INTS = (torch.int8, torch.uint8, torch.int32, torch.int64)
WIDE_UINTS = (torch.uint32, torch.uint64)
NO_NCCL = (torch.int16, torch.uint16)
COMPLEX = (torch.complex32, torch.complex64, torch.complex128)
E8M0 = torch.float8_e8m0fnu
FLOAT4 = torch.float4_e2m1fn_x2
NO_REDUCTION = (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz, E8M0, FLOAT4)
NATIVE_FP8 = (torch.float8_e4m3fn, torch.float8_e5m2)
REDUCE_OPS = (R.SUM, R.PRODUCT, R.MIN, R.MAX)
EQUAL_DTYPES = (*FLOATS, torch.complex64, torch.complex128)

DTYPE_GROUPS = {
    "floats": FLOATS,
    "ints": (*INTS, *WIDE_UINTS, *NO_NCCL, torch.bool),
    "complex": COMPLEX,
    "float8": (*FLOAT8, E8M0, FLOAT4),
}
ALL = tuple(d for group in DTYPE_GROUPS.values() for d in group)
GRAPH_DTYPES = (
    torch.bfloat16,
    torch.float32,
    torch.int64,
    torch.bool,
    torch.complex64,
    torch.float8_e4m3fn,
    torch.uint32,
)


@dataclass(frozen=True)
class _Reject:
    nccl_only: bool
    error: type[Exception] = RuntimeError


BOTH = _Reject(nccl_only=False)
NCCL_ONLY = _Reject(nccl_only=True)


def _both(reject: _Reject | None) -> bool:
    return reject is not None and not reject.nccl_only


def _move_reject(dtype: torch.dtype, *, gather: bool = False) -> _Reject | None:
    if dtype in NO_NCCL:
        return BOTH
    if dtype in (*WIDE_UINTS, E8M0) or (gather and dtype.is_complex):
        return NCCL_ONLY
    return None


@functools.cache
def _fp8_reduces() -> bool:
    count = torch.cuda.device_count()
    return min(torch.cuda.get_device_capability(i) for i in range(count)) >= (9, 0)


def _reduce_reject(
    dtype: torch.dtype,
    op: R.RedOpType,
    n: int,
    *,
    all_reduce: bool = False,
    scatter: bool = False,
) -> _Reject | None:
    if dtype in NO_NCCL or dtype in NO_REDUCTION:
        return BOTH
    if n and dtype in NATIVE_FP8 and not _fp8_reduces():
        return BOTH
    if dtype.is_complex and op != R.SUM:
        return _Reject(
            nccl_only=False, error=ValueError if all_reduce else RuntimeError
        )
    if dtype in WIDE_UINTS or (scatter and dtype.is_complex):
        return NCCL_ONLY
    return None


@dataclass(frozen=True)
class _Case:
    name: str
    run: Run
    data: Data
    reject: _Reject | None = None
    exact: bool = True


def _values(rank: int, n: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed * 1000 + rank)
    if dtype == torch.bool:
        return torch.randint(0, 2, (n,), generator=gen).bool()
    if dtype == FLOAT4:
        return torch.randint(0, 256, (n,), generator=gen).to(torch.uint8).view(dtype)
    if dtype == E8M0:
        return torch.pow(2.0, torch.randint(-3, 4, (n,), generator=gen)).to(dtype)
    if dtype in FLOAT8:
        return torch.randint(-1, 2, (n,), generator=gen).float().to(dtype)
    if dtype.is_complex:
        parts = torch.randint(-3, 4, (n, 2), generator=gen).float()
        return torch.view_as_complex(parts).to(dtype)
    low = -2 if dtype.is_signed else 0
    return torch.randint(low, 3, (n,), generator=gen).to(dtype)


def _all_values(ws: int, n: int, dtype: torch.dtype, seed: int) -> Tensors:
    return [_values(r, n, dtype, seed) for r in range(ws)]


def _reduce(op: R.RedOpType, vals: Sequence[torch.Tensor]) -> torch.Tensor:
    dtype = vals[0].dtype
    if dtype == torch.bool:
        stacked = torch.stack(list(vals)).to(torch.uint8)
        if op == R.PRODUCT:
            return stacked.prod(0).bool()
        return (stacked.amin(0) if op == R.MIN else stacked.amax(0)).bool()
    wide = torch.complex128 if dtype.is_complex else torch.float64
    stacked = torch.stack([v.to(wide) for v in vals])
    if op == R.SUM:
        out = stacked.sum(0)
    elif op == R.PRODUCT:
        out = stacked.prod(0)
    else:
        out = stacked.amin(0) if op == R.MIN else stacked.amax(0)
    if not dtype.is_floating_point and not dtype.is_complex:
        out = out.to(torch.int64)
    return out.to(dtype)


def _cat(tensors: Sequence[torch.Tensor]) -> torch.Tensor:
    dtype = tensors[0].dtype
    return torch.cat([t.view(torch.uint8) for t in tensors]).view(dtype)


def _same(got: torch.Tensor, want: torch.Tensor) -> bool:
    if got.dtype in EQUAL_DTYPES:
        return torch.equal(got, want)
    return torch.equal(got.view(torch.uint8), want.view(torch.uint8))


def _close(got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype) -> bool:
    tol = {torch.float16: 1e-2, torch.complex32: 1e-2, torch.bfloat16: 5e-2}
    t = tol.get(dtype, 1e-5)
    return torch.allclose(got.to(want.dtype), want, rtol=t, atol=t)


def _match(case: _Case, got: Tensors, want: Tensors) -> bool:
    if len(got) != len(want):
        return False
    if case.exact:
        return all(_same(g, w) for g, w in zip(got, want))
    return all(_close(g, w, g.dtype) for g, w in zip(got, want))


def _cuda(tensors: Tensors) -> Tensors:
    return [t.cuda() for t in tensors]


def _cpu(tensors: Tensors) -> Tensors:
    return [t.cpu() for t in tensors]


class _Checks:
    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.cases = 0
        self.failures: list[str] = []

    def expect(self, ok: bool, what: str) -> None:
        self.cases += 1
        if not ok:
            self.failures.append(what)

    def done(self) -> None:
        assert self.cases, f"rank {self.rank}: no case compared any result"
        assert not self.failures, (
            f"rank {self.rank}: {len(self.failures)} of {self.cases} checks failed, "
            "first: " + "; ".join(self.failures[:5])
        )


@functools.cache
def _reference() -> dist.ProcessGroup:
    return dist.new_group(backend=REFERENCE)


def _group(side: str) -> dist.ProcessGroup:
    if side == REFERENCE:
        return _reference()
    return dist.distributed_c10d._get_default_group()


def _eager(checks: _Checks, case: _Case, seed: int) -> None:
    ins, want = case.data(seed)
    reject = case.reject
    if reject is not None:
        with pytest.raises(reject.error):
            case.run(REFERENCE, False, _cuda(ins))
        if not reject.nccl_only:
            for async_op in (False, True):
                with pytest.raises(reject.error):
                    case.run(BACKEND, async_op, _cuda(ins))
            return
    ref = None if reject is not None else _cpu(case.run(REFERENCE, False, _cuda(ins)))
    for async_op in (False, True):
        got = _cpu(case.run(BACKEND, async_op, _cuda(ins)))
        what = f"{case.name} async_op={async_op}"
        checks.expect(_match(case, got, want), f"{what} vs expected")
        if ref is not None:
            checks.expect(_match(case, got, ref), f"{what} vs nccl")


def _replays(
    case: _Case, side: str, async_op: bool, seeds: Sequence[int]
) -> list[Tensors]:
    static = _cuda(case.data(seeds[0])[0])
    current = torch.cuda.current_stream()
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(current)
    with torch.cuda.stream(side_stream):
        case.run(side, async_op, static)
    current.wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outs = case.run(side, async_op, static)
    results = []
    for seed in seeds:
        for s, x in zip(static, case.data(seed)[0], strict=True):
            s.copy_(x)
        graph.replay()
        results.append(_cpu(outs))
    return results


def _graphed(checks: _Checks, case: _Case, seeds: Sequence[int]) -> None:
    reject = case.reject
    if reject is not None and not reject.nccl_only:
        return
    ref = None if reject is not None else _replays(case, REFERENCE, False, seeds)
    for async_op in (False, True):
        mine = _replays(case, BACKEND, async_op, seeds)
        for i, seed in enumerate(seeds):
            what = f"{case.name} async_op={async_op} graph replay {i}"
            checks.expect(
                _match(case, mine[i], case.data(seed)[1]), f"{what} vs expected"
            )
            if ref is not None:
                checks.expect(_match(case, mine[i], ref[i]), f"{what} vs nccl")


def _all_reduce_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    big = (torch.float32, torch.bfloat16, torch.int64)
    sizes = (7, 1031) if graphed else (0, 1, 7, 1031, 1 << 18)
    for dtype, n, op in itertools.product(dtypes, sizes, REDUCE_OPS):
        if n > 1031 and dtype not in big:
            continue
        reject = _reduce_reject(dtype, op, n, all_reduce=True)

        def run(
            side: str, async_op: bool, ins: Tensors, op: R.RedOpType = op
        ) -> Tensors:
            t = ins[0].clone()
            wait(dist.all_reduce(t, op=op, group=_group(side), async_op=async_op))
            return [t]

        def data(
            seed: int,
            dtype: torch.dtype = dtype,
            n: int = n,
            op: R.RedOpType = op,
            reject: _Reject | None = reject,
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], [] if _both(reject) else [_reduce(op, vals)]

        cases.append(_Case(f"all_reduce {dtype} n={n} {op}", run, data, reject))
    return cases


def _inexact_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    sizes = (7, 1031) if graphed else (1, 1031, 1 << 16)
    names = ("AVG", "PREMUL_SUM float", "PREMUL_SUM tensor")
    for dtype, n, name in itertools.product(dtypes, sizes, names):
        factor = torch.tensor([0.25], device="cuda", dtype=dtype.to_real())
        scale = {"AVG": 1 / ws, "PREMUL_SUM float": 0.5}.get(name, 0.25)

        def make(name: str = name, factor: torch.Tensor = factor) -> dist.ReduceOp:
            if name == "AVG":
                return dist.ReduceOp(R.AVG)
            return dist._make_nccl_premul_sum(0.5 if name.endswith("float") else factor)

        def run(
            side: str,
            async_op: bool,
            ins: Tensors,
            make: Callable[[], dist.ReduceOp] = make,
        ) -> Tensors:
            t = ins[0].clone()
            wait(dist.all_reduce(t, op=make(), group=_group(side), async_op=async_op))
            return [t]

        def data(
            seed: int, dtype: torch.dtype = dtype, n: int = n, scale: float = scale
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            wide = torch.complex128 if dtype.is_complex else torch.float64
            return [vals[rank]], [sum(v.to(wide) for v in vals) * scale]

        cases.append(_Case(f"all_reduce {dtype} n={n} {name}", run, data, exact=False))
    if graphed:
        return cases
    rejected = [
        ("PREMUL_SUM on int32", torch.int32, dist._make_nccl_premul_sum(0.5), BOTH),
        ("AVG on bool", torch.bool, dist.ReduceOp(R.AVG), _Reject(False, TypeError)),
    ]
    for name, dtype, op, reject in rejected:

        def run_rejected(
            side: str, async_op: bool, ins: Tensors, op: dist.ReduceOp = op
        ) -> Tensors:
            t = ins[0].clone()
            wait(dist.all_reduce(t, op=op, group=_group(side), async_op=async_op))
            return [t]

        def data_rejected(
            seed: int, dtype: torch.dtype = dtype
        ) -> tuple[Tensors, Tensors]:
            return [_values(rank, 4, dtype, seed)], []

        cases.append(_Case(name, run_rejected, data_rejected, reject))
    return cases


def _rooted_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    roots = sorted({0, ws // 2, ws - 1})
    sizes = (7,) if graphed else (0, 7, 1031)
    for dtype, n, root in itertools.product(dtypes, sizes, roots):
        is_root = rank == root

        def bcast(side: str, async_op: bool, ins: Tensors, root: int = root) -> Tensors:
            t = ins[0].clone()
            wait(dist.broadcast(t, src=root, group=_group(side), async_op=async_op))
            return [t]

        def bcast_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n, root: int = root
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], [vals[root]]

        case = f"{dtype} n={n} root={root}"
        cases.append(_Case(f"broadcast {case}", bcast, bcast_data, _move_reject(dtype)))

        for op in REDUCE_OPS:
            reject = _reduce_reject(dtype, op, n)

            def reduce(
                side: str,
                async_op: bool,
                ins: Tensors,
                root: int = root,
                op: R.RedOpType = op,
                is_root: bool = is_root,
            ) -> Tensors:
                t = ins[0].clone()
                group = _group(side)
                wait(dist.reduce(t, dst=root, op=op, group=group, async_op=async_op))
                return [t] if is_root else []

            def reduce_data(
                seed: int,
                dtype: torch.dtype = dtype,
                n: int = n,
                op: R.RedOpType = op,
                is_root: bool = is_root,
                reject: _Reject | None = reject,
            ) -> tuple[Tensors, Tensors]:
                vals = _all_values(ws, n, dtype, seed)
                want = is_root and not _both(reject)
                return [vals[rank]], [_reduce(op, vals)] if want else []

            cases.append(_Case(f"reduce {case} {op}", reduce, reduce_data, reject))

        def gather(
            side: str,
            async_op: bool,
            ins: Tensors,
            root: int = root,
            dtype: torch.dtype = dtype,
            n: int = n,
            is_root: bool = is_root,
        ) -> Tensors:
            outs = [torch.empty(n, dtype=dtype, device="cuda") for _ in range(ws)]
            group = _group(side)
            wait(
                dist.gather(
                    ins[0],
                    outs if is_root else None,
                    dst=root,
                    group=group,
                    async_op=async_op,
                )
            )
            return outs if is_root else []

        def gather_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n, is_root: bool = is_root
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], vals if is_root else []

        reject = _move_reject(dtype, gather=True)
        cases.append(_Case(f"gather {case}", gather, gather_data, reject))

        def scatter(
            side: str,
            async_op: bool,
            ins: Tensors,
            root: int = root,
            dtype: torch.dtype = dtype,
            n: int = n,
            is_root: bool = is_root,
        ) -> Tensors:
            out = torch.empty(n, dtype=dtype, device="cuda")
            group = _group(side)
            chunks = ins if is_root else None
            wait(dist.scatter(out, chunks, src=root, group=group, async_op=async_op))
            return [out]

        def scatter_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n, is_root: bool = is_root
        ) -> tuple[Tensors, Tensors]:
            chunks = _all_values(ws, n, dtype, seed)
            return chunks if is_root else [], [chunks[rank]]

        cases.append(
            _Case(f"scatter {case}", scatter, scatter_data, _move_reject(dtype))
        )
    return cases


def _gather_scatter_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    sizes = (7,) if graphed else (0, 1, 1031)
    for dtype, n in itertools.product(dtypes, sizes):
        move = _move_reject(dtype)

        def ag_list(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            outs = [torch.empty(n, dtype=dtype, device="cuda") for _ in range(ws)]
            wait(dist.all_gather(outs, ins[0], group=_group(side), async_op=async_op))
            return outs

        def ag_list_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], vals

        cases.append(_Case(f"all_gather {dtype} n={n}", ag_list, ag_list_data, move))

        def ag_tensor(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            out = torch.empty(ws * n, dtype=dtype, device="cuda")
            group = _group(side)
            wait(
                dist.all_gather_into_tensor(out, ins[0], group=group, async_op=async_op)
            )
            return [out]

        def ag_tensor_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], [_cat(vals)]

        name = f"all_gather_into_tensor {dtype} n={n}"
        cases.append(_Case(name, ag_tensor, ag_tensor_data, move))

        for op in REDUCE_OPS:
            reject = _reduce_reject(dtype, op, n, scatter=True)

            def rs_data(
                seed: int,
                dtype: torch.dtype = dtype,
                n: int = n,
                op: R.RedOpType = op,
                reject: _Reject | None = reject,
            ) -> tuple[Tensors, Tensors]:
                full = _all_values(ws, ws * n, dtype, seed)
                if _both(reject):
                    return [full[rank]], []
                shards = [f[rank * n : (rank + 1) * n] for f in full]
                return [full[rank]], [_reduce(op, shards)]

            def rs_tensor(
                side: str,
                async_op: bool,
                ins: Tensors,
                dtype: torch.dtype = dtype,
                n: int = n,
                op: R.RedOpType = op,
            ) -> Tensors:
                out = torch.empty(n, dtype=dtype, device="cuda")
                group = _group(side)
                wait(
                    dist.reduce_scatter_tensor(
                        out, ins[0], op=op, group=group, async_op=async_op
                    )
                )
                return [out]

            def rs_list(
                side: str,
                async_op: bool,
                ins: Tensors,
                dtype: torch.dtype = dtype,
                n: int = n,
                op: R.RedOpType = op,
            ) -> Tensors:
                out = torch.empty(n, dtype=dtype, device="cuda")
                chunks = list(ins[0].view(ws, n).unbind(0))
                group = _group(side)
                wait(
                    dist.reduce_scatter(
                        out, chunks, op=op, group=group, async_op=async_op
                    )
                )
                return [out]

            case = f"{dtype} n={n} {op}"
            cases.append(
                _Case(f"reduce_scatter_tensor {case}", rs_tensor, rs_data, reject)
            )
            cases.append(_Case(f"reduce_scatter {case}", rs_list, rs_data, reject))
    return cases


def _splits(ws: int, salt: int) -> list[list[int]]:
    return [[(src * 7 + dst * 3 + salt) % 4 for dst in range(ws)] for src in range(ws)]


def _all_to_all_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    rows_options = (5,) if graphed else (0, 1, 5)
    for salt, (dtype, rows) in enumerate(itertools.product(dtypes, rows_options)):
        move = _move_reject(dtype)

        def even(side: str, async_op: bool, ins: Tensors, rows: int = rows) -> Tensors:
            inp = ins[0].view(ws * rows, 3)
            out = torch.empty_like(inp)
            group = _group(side)
            wait(dist.all_to_all_single(out, inp, group=group, async_op=async_op))
            return [out]

        def even_data(
            seed: int, dtype: torch.dtype = dtype, rows: int = rows
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, ws * rows * 3, dtype, seed)
            mine = [v.view(ws, rows * 3)[rank] for v in vals]
            return [vals[rank]], [_cat(mine).view(ws * rows, 3)]

        name = f"all_to_all_single even {dtype} rows={rows}"
        cases.append(_Case(name, even, even_data, move))

        splits = _splits(ws, salt)
        send = splits[rank]
        recv = [splits[src][rank] for src in range(ws)]

        def uneven_data(
            seed: int, dtype: torch.dtype = dtype, splits: list[list[int]] = splits
        ) -> tuple[Tensors, Tensors]:
            data = [
                _values(src, sum(splits[src]) * 2, dtype, seed) for src in range(ws)
            ]
            pieces = []
            for src in range(ws):
                offset = sum(splits[src][:rank])
                rows_of = data[src].view(-1, 2)
                pieces.append(rows_of[offset : offset + splits[src][rank]])
            return [data[rank]], pieces

        def uneven(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            send: list[int] = send,
            recv: list[int] = recv,
        ) -> Tensors:
            out = torch.empty(sum(recv), 2, dtype=dtype, device="cuda")
            wait(
                dist.all_to_all_single(
                    out,
                    ins[0].view(-1, 2),
                    output_split_sizes=recv,
                    input_split_sizes=send,
                    group=_group(side),
                    async_op=async_op,
                )
            )
            return list(out.split(recv))

        name = f"all_to_all_single uneven {dtype} splits={send}"
        cases.append(_Case(name, uneven, uneven_data, move))

        def as_list(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            send: list[int] = send,
            recv: list[int] = recv,
        ) -> Tensors:
            inputs = list(ins[0].view(-1, 2).split(send))
            outs = [torch.empty(r, 2, dtype=dtype, device="cuda") for r in recv]
            wait(dist.all_to_all(outs, inputs, group=_group(side), async_op=async_op))
            return outs

        cases.append(
            _Case(f"all_to_all {dtype} splits={send}", as_list, uneven_data, move)
        )
    return cases


def _point_to_point_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    nxt, prv = (rank + 1) % ws, (rank - 1) % ws
    sizes = (7,) if graphed else (0, 1, 1031, 1 << 18)
    for dtype, n in itertools.product(dtypes, sizes):
        if n > 1031 and dtype not in (torch.float32, torch.uint8):
            continue
        move = _move_reject(dtype)

        def data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, n, dtype, seed)
            return [vals[rank]], [vals[prv]]

        def batch(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            group = _group(side)
            out = torch.empty(n, dtype=dtype, device="cuda")
            ops = [
                dist.P2POp(dist.isend, ins[0], nxt, group=group),
                dist.P2POp(dist.irecv, out, prv, group=group),
            ]
            for work in dist.batch_isend_irecv(ops):
                work.wait()
            return [out]

        def ring(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            group = _group(side)
            out = torch.empty(n, dtype=dtype, device="cuda")
            if async_op:
                order = [
                    lambda: dist.isend(ins[0], nxt, group=group),
                    lambda: dist.irecv(out, prv, group=group),
                ]
                works = [op() for op in (order if rank % 2 == 0 else order[::-1])]
                for work in works:
                    wait(work)
            elif rank % 2 == 0:
                dist.send(ins[0], nxt, group=group)
                dist.recv(out, prv, group=group)
            else:
                dist.recv(out, prv, group=group)
                dist.send(ins[0], nxt, group=group)
            return [out]

        cases.append(_Case(f"batch_isend_irecv ring {dtype} n={n}", batch, data, move))
        cases.append(_Case(f"send/recv ring {dtype} n={n}", ring, data, move))
    return cases


@functools.cache
def _halves() -> dict[str, tuple[dist.ProcessGroup, dist.ProcessGroup]]:
    rank = dist.get_rank()
    ranks = range(dist.get_world_size())
    even = [r for r in ranks if r % 2 == 0]
    odd = [r for r in ranks if r % 2]
    mine_index = rank % 2
    made = [dist.new_group(even, backend=BACKEND), dist.new_group(odd, backend=BACKEND)]
    refs = [
        dist.new_group(even, backend=REFERENCE),
        dist.new_group(odd, backend=REFERENCE),
    ]
    split = dist.split_group(split_ranks=[even, odd])
    assert split is not None
    ref = refs[mine_index]
    return {"new_group": (made[mine_index], ref), "split_group": (split, ref)}


def _subgroup_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    members = [r for r in range(ws) if r % 2 == rank % 2]
    root = members[-1]
    for kind, dtype in itertools.product(("new_group", "split_group"), dtypes):

        def group_of(side: str, kind: str = kind) -> dist.ProcessGroup:
            mine, ref = _halves()[kind]
            return ref if side == REFERENCE else mine

        def ar(side: str, async_op: bool, ins: Tensors, group_of=group_of) -> Tensors:
            t = ins[0].clone()
            wait(dist.all_reduce(t, group=group_of(side), async_op=async_op))
            return [t]

        def ar_data(seed: int, dtype: torch.dtype = dtype) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, 1031, dtype, seed)
            return [vals[rank]], [_reduce(R.SUM, [vals[r] for r in members])]

        def bcast(
            side: str, async_op: bool, ins: Tensors, group_of=group_of
        ) -> Tensors:
            t = ins[0].clone()
            wait(dist.broadcast(t, src=root, group=group_of(side), async_op=async_op))
            return [t]

        def bcast_data(
            seed: int, dtype: torch.dtype = dtype
        ) -> tuple[Tensors, Tensors]:
            vals = _all_values(ws, 1031, dtype, seed)
            return [vals[rank]], [vals[root]]

        cases.append(_Case(f"{kind} all_reduce {dtype}", ar, ar_data))
        cases.append(_Case(f"{kind} broadcast {dtype}", bcast, bcast_data))
    return cases


def _coalesced_cases(
    rank: int, ws: int, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> list[_Case]:
    cases = []
    device = torch.device("cuda", rank)
    sizes = (7,) if graphed else (1, 1031)
    for dtype, n in itertools.product(dtypes, sizes):
        if _move_reject(dtype) is not None or dtype in NO_REDUCTION:
            continue

        def ar(side: str, async_op: bool, ins: Tensors) -> Tensors:
            group = _group(side)
            ts = [t.clone() for t in ins]
            with dist._coalescing_manager(group, device, async_ops=async_op) as cm:
                for t in ts:
                    dist.all_reduce(t, group=group)
            if async_op:
                cm.wait()
            return ts

        def ar_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            vals = [_all_values(ws, n, dtype, seed + i) for i in range(2)]
            return [v[rank] for v in vals], [_reduce(R.SUM, v) for v in vals]

        def ag(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            group = _group(side)
            outs = [torch.empty(ws * n, dtype=dtype, device="cuda") for _ in ins]
            with dist._coalescing_manager(group, device, async_ops=async_op) as cm:
                for out, t in zip(outs, ins):
                    dist.all_gather_into_tensor(out, t, group=group)
            if async_op:
                cm.wait()
            return outs

        def ag_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            vals = [_all_values(ws, n, dtype, seed + i) for i in range(2)]
            return [v[rank] for v in vals], [_cat(v) for v in vals]

        def rs(
            side: str,
            async_op: bool,
            ins: Tensors,
            dtype: torch.dtype = dtype,
            n: int = n,
        ) -> Tensors:
            group = _group(side)
            outs = [torch.empty(n, dtype=dtype, device="cuda") for _ in ins]
            with dist._coalescing_manager(group, device, async_ops=async_op) as cm:
                for out, t in zip(outs, ins):
                    dist.reduce_scatter_tensor(out, t, group=group)
            if async_op:
                cm.wait()
            return outs

        def rs_data(
            seed: int, dtype: torch.dtype = dtype, n: int = n
        ) -> tuple[Tensors, Tensors]:
            fulls = [_all_values(ws, ws * n, dtype, seed + i) for i in range(2)]
            wants = [
                _reduce(R.SUM, [f[rank * n : (rank + 1) * n] for f in full])
                for full in fulls
            ]
            return [full[rank] for full in fulls], wants

        cases.append(_Case(f"coalesced all_reduce {dtype} n={n}", ar, ar_data))
        cases.append(
            _Case(f"coalesced all_gather_into_tensor {dtype} n={n}", ag, ag_data)
        )
        if not dtype.is_complex:
            name = f"coalesced reduce_scatter_tensor {dtype} n={n}"
            cases.append(_Case(name, rs, rs_data))
    return cases


FAMILIES: dict[str, Builder] = {
    "all_reduce": _all_reduce_cases,
    "inexact": _inexact_cases,
    "rooted": _rooted_cases,
    "gather_scatter": _gather_scatter_cases,
    "all_to_all": _all_to_all_cases,
    "point_to_point": _point_to_point_cases,
    "subgroups": _subgroup_cases,
    "coalesced": _coalesced_cases,
}
FIXED_DTYPES = {
    "inexact": (*FLOATS, *COMPLEX),
    "subgroups": (torch.float32, torch.int64, torch.bfloat16),
    "coalesced": (*FLOATS, *INTS, torch.bool, torch.complex64),
}


@dist_worker(backend=BACKEND)
def _compare(
    rank: int, ws: int, family: str, dtypes: tuple[torch.dtype, ...], graphed: bool
) -> None:
    checks = _Checks(rank)
    cases = FAMILIES[family](rank, ws, dtypes, graphed)
    for i, case in enumerate(cases):
        if graphed:
            _graphed(checks, case, (2 * i, 2 * i + 1))
        else:
            _eager(checks, case, i)
    checks.done()


def _params() -> list[object]:
    params = []
    for family in FAMILIES:
        if family in FIXED_DTYPES:
            params.append(pytest.param(family, FIXED_DTYPES[family], id=family))
            continue
        for group, dtypes in DTYPE_GROUPS.items():
            params.append(pytest.param(family, dtypes, id=f"{family}-{group}"))
    return params


@pytest.mark.parametrize(("family", "dtypes"), _params())
def test_matches_nccl(family: str, dtypes: tuple[torch.dtype, ...]) -> None:
    ws = world_size()
    mp.spawn(_compare, args=(ws, store_path(), family, dtypes, False), nprocs=ws)


@pytest.mark.parametrize("family", list(FAMILIES))
def test_matches_nccl_in_cuda_graphs(family: str) -> None:
    dtypes = FIXED_DTYPES.get(family, ALL)
    graph_dtypes = tuple(d for d in GRAPH_DTYPES if d in dtypes)
    ws = world_size()
    mp.spawn(_compare, args=(ws, store_path(), family, graph_dtypes, True), nprocs=ws)
