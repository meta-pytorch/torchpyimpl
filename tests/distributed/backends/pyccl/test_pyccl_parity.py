# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import contextlib
import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.pyccl._model import Algo, ALGORITHMS, Op
from torchpyimpl.distributed.backends.pyccl.kernels._ops import VEC_BYTES
from torchpyimpl.distributed.backends.pyccl.kernels.ll import ll_slot_bytes


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torchpyimpl.distributed.backends.pyccl import PyCCLBackend


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_K, _M = 1 << 10, 1 << 20
SIZES = (20, 48, 4 * _K, 64 * _K, 768 * _K, 3 * _M, 8 * _M)
FLOATS = (torch.float32, torch.bfloat16, torch.float16, torch.float64)
INTS = (torch.int8, torch.uint8, torch.int32, torch.uint32, torch.int64, torch.uint64)
REDUCE_DTYPES = (*FLOATS, *INTS, torch.bool, torch.complex64)
MOVE_DTYPES = (torch.float32, torch.bfloat16, torch.uint8, torch.float64)
OPS = ("sum", "avg", "min", "max", "product", "premul_sum", "premul_tensor")
SUMS = frozenset({"sum", "avg", "premul_sum", "premul_tensor"})
SCALED = frozenset({"avg", "premul_sum", "premul_tensor"})
MULTIMEM: dict[torch.dtype, frozenset[str]] = {
    torch.float32: SUMS,
    torch.float64: SUMS,
    torch.complex64: SUMS,
    torch.bfloat16: SUMS | {"min", "max"},
    torch.float16: SUMS | {"min", "max"},
    **{t: frozenset({"sum", "avg", "min", "max"}) for t in INTS[2:]},
    torch.bool: frozenset({"sum", "min", "max", "product"}),
}
MODEL_KEY = {
    "all_reduce": Op.ALLREDUCE,
    "reduce_scatter_tensor": Op.REDUCE_SCATTER,
    "all_gather_into_tensor": Op.ALL_GATHER,
    "broadcast": Op.BROADCAST,
    "reduce": Op.REDUCE,
    "gather": Op.GATHER,
    "scatter": Op.SCATTER,
    "all_to_all_single": Op.ALL_TO_ALL,
    "all_to_all_single uneven": Op.ALL_TO_ALL,
    "all_to_all": Op.ALL_TO_ALL,
    "all_gather": Op.ALL_GATHER,
    "reduce_scatter": Op.REDUCE_SCATTER,
    "coalesced all_reduce": Op.ALLREDUCE,
    "coalesced all_gather_into_tensor": Op.ALL_GATHER,
    "coalesced reduce_scatter_tensor": Op.REDUCE_SCATTER,
}


@dataclass(frozen=True)
class Case:
    op_name: str
    dtype: torch.dtype
    nbytes: int
    symmetric: bool
    reduce_op: str | None = None

    def __str__(self) -> str:
        sym = " symmetric" if self.symmetric else ""
        red = f" {self.reduce_op}" if self.reduce_op else ""
        return f"{self.op_name}{red} {self.dtype} {self.nbytes} B{sym}"


@dataclass
class Ctx:
    rank: int
    ws: int
    ll_slot: int
    staging: int
    sym_in: torch.Tensor
    sym_out: torch.Tensor

    def numel(self, case: Case) -> int:
        return case.nbytes // case.dtype.itemsize

    def values(self, case: Case, numel: int, seed: int, rank: int = -1) -> torch.Tensor:
        rank = self.rank if rank < 0 else rank
        g = torch.Generator().manual_seed(seed * 1009 + rank)
        if case.dtype == torch.bool:
            t = torch.randint(0, 2, (numel,), generator=g)
        elif case.reduce_op == "product":
            t = torch.randint(1, 3, (numel,), generator=g)
        elif case.dtype == torch.uint8:
            t = torch.randint(0, 4, (numel,), generator=g)
        else:
            t = torch.randint(-3, 4, (numel,), generator=g)
        if case.reduce_op == "avg":
            t = t * self.ws
        return t.to(case.dtype).cuda()

    def buffer(
        self, case: Case, numel: int, out: bool = False, symmetric: bool = False
    ) -> torch.Tensor:
        if not symmetric:
            return torch.empty(numel, dtype=case.dtype, device="cuda")
        sym = self.sym_out if out else self.sym_in
        return sym[: numel * case.dtype.itemsize].view(case.dtype)


def _reduce_op(case: Case) -> dist.ReduceOp:
    if case.reduce_op == "premul_sum":
        return dist._make_nccl_premul_sum(0.5)
    if case.reduce_op == "premul_tensor":
        return dist._make_nccl_premul_sum(torch.tensor(0.5, device="cuda"))
    return getattr(dist.ReduceOp, (case.reduce_op or "sum").upper())


def _all_reduce(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    t = ctx.buffer(case, ctx.numel(case), symmetric=case.symmetric and pyccl)
    t.copy_(ctx.values(case, t.numel(), seed))
    dist.all_reduce(t, op=_reduce_op(case), group=g)
    return [t]


def _reduce_scatter_tensor(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    inp = ctx.buffer(case, ctx.ws * n, symmetric=case.symmetric and pyccl)
    inp.copy_(ctx.values(case, ctx.ws * n, seed))
    out = torch.empty(n, dtype=case.dtype, device="cuda")
    dist.reduce_scatter_tensor(out, inp, op=_reduce_op(case), group=g)
    return [out]


def _reduce_scatter(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    inp = ctx.values(case, ctx.ws * n, seed)
    out = torch.empty(n, dtype=case.dtype, device="cuda")
    dist.reduce_scatter(out, list(inp.chunk(ctx.ws)), op=_reduce_op(case), group=g)
    return [out]


def _all_gather_into_tensor(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    out = ctx.buffer(case, ctx.ws * n, out=True, symmetric=case.symmetric and pyccl)
    dist.all_gather_into_tensor(out, ctx.values(case, n, seed), group=g)
    return [out]


def _all_gather(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    outs = [torch.empty(n, dtype=case.dtype, device="cuda") for _ in range(ctx.ws)]
    dist.all_gather(outs, ctx.values(case, n, seed), group=g)
    return outs


def _broadcast(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    t = ctx.buffer(case, ctx.numel(case), symmetric=case.symmetric and pyccl)
    t.copy_(ctx.values(case, t.numel(), seed))
    dist.broadcast(t, src=ctx.ws - 1, group=g)
    return [t]


def _reduce(ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool) -> list:
    t = ctx.buffer(case, ctx.numel(case), symmetric=case.symmetric and pyccl)
    t.copy_(ctx.values(case, t.numel(), seed))
    dist.reduce(t, dst=0, op=_reduce_op(case), group=g)
    return [t] if ctx.rank == 0 else []


def _gather(ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool) -> list:
    n = ctx.numel(case)
    outs = [torch.empty(n, dtype=case.dtype, device="cuda") for _ in range(ctx.ws)]
    dist.gather(
        ctx.values(case, n, seed), outs if ctx.rank == 0 else None, dst=0, group=g
    )
    return outs if ctx.rank == 0 else []


def _scatter(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    out = torch.empty(n, dtype=case.dtype, device="cuda")
    ins = [ctx.values(case, n, seed, rank=r) for r in range(ctx.ws)]
    dist.scatter(out, ins if ctx.rank == 0 else None, src=0, group=g)
    return [out]


def _all_to_all_single(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    inp = ctx.values(case, ctx.ws * n, seed)
    out = torch.empty_like(inp)
    dist.all_to_all_single(out, inp, group=g)
    return [out]


def _all_to_all_uneven(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = max(1, ctx.numel(case) // 3)
    ins = [((ctx.rank + j) % 3 + 1) * n for j in range(ctx.ws)]
    outs = [((j + ctx.rank) % 3 + 1) * n for j in range(ctx.ws)]
    inp = ctx.values(case, sum(ins), seed)
    out = torch.empty(sum(outs), dtype=case.dtype, device="cuda")
    dist.all_to_all_single(out, inp, outs, ins, group=g)
    return [out]


def _all_to_all(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    ins = list(ctx.values(case, ctx.ws * n, seed).chunk(ctx.ws))
    outs = [torch.empty(n, dtype=case.dtype, device="cuda") for _ in range(ctx.ws)]
    dist.all_to_all(outs, ins, group=g)
    return outs


def _send_recv(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    nxt, prv = (ctx.rank + 1) % ctx.ws, (ctx.rank - 1) % ctx.ws
    t = ctx.values(case, n, seed)
    out = torch.empty(n, dtype=case.dtype, device="cuda")
    if ctx.rank % 2 == 0:
        dist.send(t, nxt, group=g)
        dist.recv(out, prv, group=g)
    else:
        dist.recv(out, prv, group=g)
        dist.send(t, nxt, group=g)
    return [out]


def _batch_isend_irecv(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    nxt, prv = (ctx.rank + 1) % ctx.ws, (ctx.rank - 1) % ctx.ws
    out = torch.empty(n, dtype=case.dtype, device="cuda")
    ops = [
        dist.P2POp(dist.isend, ctx.values(case, n, seed), nxt, group=g),
        dist.P2POp(dist.irecv, out, prv, group=g),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    return [out]


def _coalescing(g: dist.ProcessGroup) -> contextlib.AbstractContextManager[object]:
    return dist._coalescing_manager(group=g, device=torch.device("cuda"))


def _coalesced_all_reduce(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    ts = [ctx.values(case, ctx.numel(case), seed + i) for i in range(2)]
    with _coalescing(g):
        for t in ts:
            dist.all_reduce(t, op=_reduce_op(case), group=g)
    return ts


def _coalesced_all_gather(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    ins = [ctx.values(case, n, seed + i) for i in range(2)]
    outs = [torch.empty(ctx.ws * n, dtype=case.dtype, device="cuda") for _ in ins]
    with _coalescing(g):
        for out, inp in zip(outs, ins, strict=True):
            dist.all_gather_into_tensor(out, inp, group=g)
    return outs


def _coalesced_reduce_scatter(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    n = ctx.numel(case)
    ins = [ctx.values(case, ctx.ws * n, seed + i) for i in range(2)]
    outs = [torch.empty(n, dtype=case.dtype, device="cuda") for _ in ins]
    with _coalescing(g):
        for out, inp in zip(outs, ins, strict=True):
            dist.reduce_scatter_tensor(out, inp, op=_reduce_op(case), group=g)
    return outs


def _barrier(
    ctx: Ctx, case: Case, g: dist.ProcessGroup, seed: int, pyccl: bool
) -> list:
    dist.barrier(group=g)
    return []


@dataclass(frozen=True)
class Spec:
    name: str
    run: Callable[[Ctx, Case, dist.ProcessGroup, int, bool], list]
    reduces: bool = False
    symmetric: bool = False


FAMILIES: dict[str, tuple[Spec, ...]] = {
    "all_reduce": (Spec("all_reduce", _all_reduce, reduces=True, symmetric=True),),
    "reduce_scatter": (
        Spec("reduce_scatter_tensor", _reduce_scatter_tensor, True, True),
        Spec("reduce_scatter", _reduce_scatter, reduces=True),
    ),
    "all_gather": (
        Spec("all_gather_into_tensor", _all_gather_into_tensor, symmetric=True),
        Spec("all_gather", _all_gather),
    ),
    "rooted": (
        Spec("broadcast", _broadcast, symmetric=True),
        Spec("reduce", _reduce, reduces=True, symmetric=True),
        Spec("gather", _gather),
        Spec("scatter", _scatter),
    ),
    "all_to_all": (
        Spec("all_to_all_single", _all_to_all_single),
        Spec("all_to_all_single uneven", _all_to_all_uneven),
        Spec("all_to_all", _all_to_all),
    ),
    "p2p": (
        Spec("send_recv", _send_recv),
        Spec("batch_isend_irecv", _batch_isend_irecv),
    ),
    "coalesced": (
        Spec("coalesced all_reduce", _coalesced_all_reduce, reduces=True),
        Spec("coalesced all_gather_into_tensor", _coalesced_all_gather),
        Spec(
            "coalesced reduce_scatter_tensor", _coalesced_reduce_scatter, reduces=True
        ),
    ),
    "barrier": (Spec("barrier", _barrier),),
}


def _cases(spec: Spec) -> Iterator[Case]:
    if spec.name == "barrier":
        yield Case(spec.name, torch.float32, 0, False)
        return
    dtypes = REDUCE_DTYPES if spec.reduces else MOVE_DTYPES
    ops = OPS if spec.reduces else (None,)
    for op in ops:
        for dtype in dtypes:
            if not _valid(op, dtype):
                continue
            for nbytes in SIZES:
                if nbytes % dtype.itemsize:
                    continue
                for symmetric in (False, True) if spec.symmetric else (False,):
                    yield Case(spec.name, dtype, nbytes, symmetric, op)


def _valid(op: str | None, dtype: torch.dtype) -> bool:
    if op is None:
        return True
    if dtype.is_complex:
        return op in SUMS
    if dtype == torch.bool:
        return op not in SUMS - {"sum"}
    return dtype in FLOATS or not op.startswith("premul")


def covered(ctx: Ctx, case: Case) -> bool:
    n = case.nbytes
    if case.op_name == "barrier":
        return True
    if n == 0 or n % VEC_BYTES:
        return False
    if case.op_name in ("broadcast", "gather", "scatter"):
        return True
    if case.op_name == "reduce":
        return n <= ctx.ll_slot
    if case.op_name in ("all_to_all_single", "all_to_all"):
        return ctx.ws * n <= ctx.ll_slot
    multimem = case.reduce_op in MULTIMEM.get(case.dtype, frozenset())
    floating = case.dtype.is_floating_point or case.dtype.is_complex
    in_place = multimem and not (floating and case.reduce_op in SCALED)
    name = case.op_name.removeprefix("coalesced ")
    if name == "all_reduce":
        return n <= ctx.ll_slot or multimem
    if name in ("all_gather_into_tensor", "all_gather"):
        return True
    if name in ("reduce_scatter_tensor", "reduce_scatter"):
        total = ctx.ws * n
        fits = total <= ctx.staging or (case.symmetric and in_place)
        return total <= ctx.ll_slot or (multimem and fits)
    return False


@contextlib.contextmanager
def _forced(backend: PyCCLBackend, key: Op | None, algo: Algo | None) -> Iterator[None]:
    if key is None or algo is None:
        yield
        return
    forced = backend._model.forced
    earlier = forced.get(key)
    forced[key] = algo
    yield
    if earlier is None:
        forced.pop(key)
    else:
        forced[key] = earlier


def _same(a: list, b: list) -> bool:
    return len(a) == len(b) and all(
        x.dtype == y.dtype
        and torch.equal(x.cpu().view(torch.uint8), y.cpu().view(torch.uint8))
        for x, y in zip(a, b, strict=True)
    )


def _attempt(run: Callable[[], list[torch.Tensor]]) -> list[torch.Tensor] | None:
    try:
        return [t.cpu() for t in run()]
    except NotImplementedError:
        return None


@dist_worker(backend="pyccl")
def _parity(rank: int, ws: int, family: str) -> None:
    pg = dist.new_group(backend="pyccl")
    ref = dist.new_group(backend="pynccl")
    backend = dist.get_backend_impl(pg)
    workspace = backend.workspace()
    assert workspace is not None
    largest = ws * max(SIZES)
    sym_in = symm_mem.empty(largest, dtype=torch.uint8, device="cuda")
    sym_out = symm_mem.empty(largest, dtype=torch.uint8, device="cuda")
    symm_mem.rendezvous(sym_in, pg)
    symm_mem.rendezvous(sym_out, pg)
    ctx = Ctx(rank, ws, ll_slot_bytes(workspace, ws), workspace.nbytes, sym_in, sym_out)
    failures: list[str] = []
    seed = 0
    for spec in FAMILIES[family]:
        key = MODEL_KEY.get(spec.name)
        algos = list(ALGORITHMS[key]) if key else []
        for case in _cases(spec):
            seed += 1
            run = functools.partial(spec.run, ctx, case, pg, seed, True)
            if not covered(ctx, case):
                if _attempt(run) is not None:
                    failures.append(f"{case}: ran, but coverage says no kernel")
                continue
            want = [t.cpu() for t in spec.run(ctx, case, ref, seed, False)]
            for algo in [None, *algos]:
                with _forced(backend, key, algo):
                    got = _attempt(run)
                if got is None:
                    failures.append(f"{case} algo={algo}: no kernel, but covered")
                elif not _same(got, want):
                    failures.append(f"{case} algo={algo}: results differ")
    torch.cuda.synchronize()
    assert not failures, "\n".join(failures[:40]) + f"\n({len(failures)} failures)"
    for group in (ref, pg):
        dist.destroy_process_group(group)


TIMEOUTS = {"all_reduce": 300, "reduce_scatter": 600, "coalesced": 600}


@pytest.mark.parametrize(
    "family",
    [
        pytest.param(
            f, marks=[pytest.mark.timeout(TIMEOUTS[f])] if f in TIMEOUTS else []
        )
        for f in FAMILIES
    ],
)
def test_matches_pynccl(family: str) -> None:
    ws = world_size()
    mp.spawn(_parity, args=(ws, store_path(), family), nprocs=ws)
