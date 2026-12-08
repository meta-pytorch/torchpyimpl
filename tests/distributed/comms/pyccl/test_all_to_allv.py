# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import itertools
import random
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import pytest
import torch
import torch.distributed as dist

from tests.distributed.comms.pyccl import _cases, _world
from tests.distributed.comms.pyccl.test_multinode import needs_net

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import Communicator, overlaps
from torchpyimpl.distributed.comms.pyccl._multinode import MultiNodeCommunicator
from torchpyimpl.distributed.comms.pyccl.algorithms import all_to_allv
from torchpyimpl.distributed.comms.pyccl.algorithms._common import THREADS, VEC_BYTES
from torchpyimpl.distributed.comms.pyccl.device.sync import FLAG_BLOCKS
from torchpyimpl.distributed.comms.pyccl.testing.virtual import virtual_world


pytestmark = [pytest.mark.gpu]

SCRATCH = 256 << 10
TIMEOUT = timedelta(seconds=60)
P2P_CHUNK = 64 << 10
SLOW_NS = 2_000_000
CALLS = 6
PATTERNS = ("uniform", "skewed", "zeros", "own_only", "empty", "steps")
DTYPES = (
    torch.bfloat16,
    torch.uint8,
    torch.float32,
    torch.int64,
    torch.float8_e4m3fn,
)
FEW = (torch.bfloat16, torch.uint8)
KINDS = [
    "local",
    "one_node",
    pytest.param("network", marks=needs_net),
]


@dataclasses.dataclass(frozen=True)
class Case:
    pattern: str
    dtype: torch.dtype
    offset: int = 0
    form: str = "flat"
    seed: int = 0

    def __str__(self) -> str:
        return f"{self.pattern}/{self.dtype}/offset={self.offset}/{self.form}"


def cases(dtypes: tuple[torch.dtype, ...]) -> list[Case]:
    return [
        Case(pattern, dtype, offset, form, seed)
        for seed, (pattern, dtype, offset, form) in enumerate(
            itertools.product(PATTERNS, dtypes, (0, 1), ("flat", "list"))
        )
    ]


def split_matrix(case: Case, world_size: int, slot_bytes: int) -> list[list[int]]:
    w = world_size
    rng = random.Random(1000 * case.seed + w)
    n = 1000 + case.seed % 7
    if case.pattern == "uniform":
        return [[n] * w for _ in range(w)]
    if case.pattern == "skewed":
        rows = []
        for _ in range(w):
            weights = [rng.expovariate(1.0) ** 3 for _ in range(w)]
            rows.append([int(w * n * x / sum(weights)) for x in weights])
        return rows
    if case.pattern == "zeros":
        rows = [
            [rng.choice((0, 0, 1, rng.randrange(1, 3 * n))) for _ in range(w)]
            for _ in range(w)
        ]
        rows[0] = [0] * w
        for row in rows:
            row[w - 1] = 0
        return rows
    if case.pattern == "own_only":
        return [[w * n + 3 if s == d else 0 for d in range(w)] for s in range(w)]
    if case.pattern == "empty":
        return [[0] * w for _ in range(w)]
    half = slot_bytes // case.dtype.itemsize // 2 + 3
    return [[(s + 2 * d) % 5 * half + s + d for d in range(w)] for s in range(w)]


def make_inputs(
    matrix: list[list[int]], dtype: torch.dtype, seed: int
) -> list[torch.Tensor]:
    out = []
    for s, row in enumerate(matrix):
        gen = torch.Generator().manual_seed(7919 * seed + s)
        nbytes = sum(row) * dtype.itemsize
        raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen)
        out.append(raw.view(dtype))
    return out


def expected(
    matrix: list[list[int]], xs: list[torch.Tensor], rank: int
) -> torch.Tensor:
    parts = []
    for p, row in enumerate(matrix):
        start = sum(row[:rank])
        parts.append(xs[p][start : start + row[rank]])
    return torch.cat(parts)


@dataclasses.dataclass
class Buffers:
    input: torch.Tensor
    output: torch.Tensor
    ins: list[torch.Tensor]
    outs: list[torch.Tensor]


def prepare(
    case: Case,
    matrix: list[list[int]],
    xs: list[torch.Tensor],
    rank: int,
    device: Any,
) -> Buffers:
    w = len(matrix)
    shift = (case.offset + rank) % 4 if case.offset else 0
    recv = [matrix[p][rank] for p in range(w)]
    out = torch.zeros(sum(recv), dtype=case.dtype)
    x = _world.guarded(xs[rank], device, shift)
    o = _world.guarded(out, device, (shift + 1) % 4 if case.offset else 0)
    ins: list[torch.Tensor] = []
    outs: list[torch.Tensor] = []
    if case.form == "list":
        for q, piece in enumerate(x.split(matrix[rank])):
            ins.append(_world.guarded(piece.cpu(), device, (q + shift) % 4))
        for p, n in enumerate(recv):
            zero = torch.zeros(n, dtype=case.dtype)
            outs.append(_world.guarded(zero, device, (p + 2 * shift) % 4))
    return Buffers(x, o, ins, outs)


def run(comm: Any, case: Case, matrix: list[list[int]], b: Buffers) -> None:
    rank, w = comm.rank, comm.world_size
    if case.form == "list":
        comm.all_to_allv_list(b.outs, b.ins)
        return
    recv = [matrix[p][rank] for p in range(w)]
    comm.all_to_allv(b.output, b.input, recv, matrix[rank])


def check(
    case: Case,
    matrix: list[list[int]],
    xs: list[torch.Tensor],
    rank: int,
    b: Buffers,
) -> str | None:
    want = expected(matrix, xs, rank)
    tensors = [b.input, b.output]
    got = b.output
    if case.form == "list":
        tensors = b.ins + b.outs
        got = torch.cat([o.cpu() for o in b.outs])
    if not all(_world.guards_intact(t) for t in tensors):
        return f"{case}: guard band changed"
    mismatch = T.first_bitwise_mismatch(got.cpu(), want)
    return None if mismatch is None else f"{case}: {mismatch}"


def _comm(
    kind: str, store: dist.Store, rank: int, size: int, timeout: timedelta = TIMEOUT
) -> Any:
    if kind == "local":
        return Communicator(
            store, rank, size, rank, scratch_bytes=SCRATCH, timeout=timeout
        )
    node = f"node{rank}" if kind == "network" else "node"
    return MultiNodeCommunicator(
        store,
        rank,
        size,
        rank,
        node=node,
        scratch_bytes=SCRATCH,
        p2p_chunk_bytes=P2P_CHUNK,
        timeout=timeout,
    )


def _close(comm: Any, store: dist.Store) -> None:
    if isinstance(comm, MultiNodeCommunicator):
        comm.close()
    exits = dist.PrefixStore("exit", store)
    exits.set(str(comm.rank), "1")
    if comm.rank == 0:
        exits.wait([str(r) for r in range(comm.world_size)], TIMEOUT)


def _slot(size: int) -> int:
    return SCRATCH // 2 // size // VEC_BYTES * VEC_BYTES


def _contract_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> list[str | None]:
    comm = _comm(kind, store, rank, size)
    results = []
    for case in cases(DTYPES if kind == "local" else FEW):
        matrix = split_matrix(case, size, _slot(size))
        xs = make_inputs(matrix, case.dtype, case.seed)
        b = prepare(case, matrix, xs, rank, comm.device)
        run(comm, case, matrix, b)
        torch.cuda.synchronize()
        results.append(check(case, matrix, xs, rank, b))
    _close(comm, store)
    return results


@pytest.mark.parametrize("kind", KINDS)
def test_all_to_allv_matches_the_inputs(kind: str, tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_contract_worker, _world.world_size(), tmp_path, kind)
    for rank, results in enumerate(per_rank):
        bad = [r for r in results if r is not None]
        assert not bad, (rank, bad[:3])


def _run_virtual(
    comms: list[Communicator],
    streams: list[torch.cuda.Stream],
    case: Case,
    matrix: list[list[int]],
    bufs: list[Buffers],
) -> None:
    ready = torch.cuda.Event()
    ready.record()
    for comm, stream in zip(comms, streams):
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            run(comm, case, matrix, bufs[comm.rank])
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)


def _virtual_worker(
    rank: int, size: int, store: dist.Store, world_size: int, dtype_names: list[str]
) -> list[str | None]:
    comms = virtual_world(world_size, scratch_bytes=SCRATCH, timeout=TIMEOUT)
    streams = [torch.cuda.Stream() for _ in comms]
    dtypes = tuple(getattr(torch, d) for d in dtype_names)
    results = []
    for case in cases(dtypes):
        matrix = split_matrix(case, world_size, _slot(world_size))
        xs = make_inputs(matrix, case.dtype, case.seed)
        bufs = [prepare(case, matrix, xs, r, "cuda:0") for r in range(world_size)]
        _run_virtual(comms, streams, case, matrix, bufs)
        torch.cuda.synchronize()
        results += [check(case, matrix, xs, r, bufs[r]) for r in range(world_size)]
    return results


@pytest.mark.parametrize("world_size", [3, 5, 8])
def test_all_to_allv_on_virtual_ranks(world_size: int, tmp_path: pathlib.Path) -> None:
    dtypes = DTYPES if world_size == 3 else FEW
    names = [str(d).removeprefix("torch.") for d in dtypes]
    (results,) = _world.run(_virtual_worker, 1, tmp_path, world_size, names)
    bad = [r for r in results if r is not None]
    assert not bad, bad[:3]


def _slow_case(size: int) -> tuple[Case, list[list[int]]]:
    case = Case("steps", torch.int32)
    rows = 3 * _slot(size) // 4 + 5
    matrix = [[rows + 64 * (s + d) for d in range(size)] for s in range(size)]
    return case, matrix


def _slow_worker(
    rank: int, size: int, store: dist.Store, slow: str
) -> list[str | None]:
    comm = _comm("local", store, rank, size)
    case, matrix = _slow_case(size)
    plan = []
    for i in range(CALLS):
        xs = make_inputs(matrix, case.dtype, 50 + i)
        plan.append((xs, prepare(case, matrix, xs, rank, comm.device)))
    run(comm, case, matrix, plan[0][1])
    torch.cuda.synchronize()
    if rank == (0 if slow == "sender" else 1):
        comm._debug_delay = (0 if slow == "sender" else 1, SLOW_NS)
    for xs, b in plan:
        b.output.zero_()
        run(comm, case, matrix, b)
    torch.cuda.synchronize()
    return [check(case, matrix, xs, rank, b) for xs, b in plan]


@pytest.mark.parametrize("slow", ["sender", "receiver"])
def test_all_to_allv_flags_order_the_copies(slow: str, tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_slow_worker, _world.world_size(), tmp_path, slow)
    for rank, results in enumerate(per_rank):
        bad = [r for r in results if r is not None]
        assert not bad, (rank, bad[:3])


def _virtual_slow_worker(
    rank: int, size: int, store: dist.Store, world_size: int, slow: str
) -> list[str | None]:
    comms = virtual_world(world_size, scratch_bytes=SCRATCH, timeout=TIMEOUT)
    streams = [torch.cuda.Stream() for _ in comms]
    case, matrix = _slow_case(world_size)
    phase = 0 if slow == "sender" else 1
    for comm in comms:
        comm._debug_delay = (phase, SLOW_NS if comm.rank == 1 else 0)
    results = []
    for i in range(CALLS):
        xs = make_inputs(matrix, case.dtype, 70 + i)
        bufs = [prepare(case, matrix, xs, r, "cuda:0") for r in range(world_size)]
        _run_virtual(comms, streams, case, matrix, bufs)
        torch.cuda.synchronize()
        results += [check(case, matrix, xs, r, bufs[r]) for r in range(world_size)]
    return results


@pytest.mark.parametrize("slow", ["sender", "receiver"])
def test_all_to_allv_flags_order_the_copies_on_virtual_ranks(
    slow: str, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_virtual_slow_worker, 1, tmp_path, 3, slow)
    bad = [r for r in results if r is not None]
    assert not bad, bad[:3]


def _mixed_worker(
    rank: int, size: int, store: dist.Store, world_size: int, count: int
) -> list[str | None]:
    comms = virtual_world(world_size, scratch_bytes=SCRATCH, timeout=TIMEOUT)
    streams = [torch.cuda.Stream() for _ in comms]
    rng = random.Random(world_size)
    plan: list[tuple[Any, ...]] = []
    for i in range(count):
        if i % 3 == 2:
            other = _cases.Case("ring", torch.float32, rng.choice((5, 9000)), seed=i)
            xs = _cases.inputs(other, world_size)
            bufs = [
                _cases.prepare(other, r, world_size, xs, "cuda:0")
                for r in range(world_size)
            ]
            plan.append(("ring", other, xs, bufs))
            continue
        case = Case(
            rng.choice(PATTERNS),
            rng.choice(FEW),
            rng.randrange(2),
            rng.choice(("flat", "list")),
            seed=i,
        )
        matrix = split_matrix(case, world_size, _slot(world_size))
        xs = make_inputs(matrix, case.dtype, case.seed)
        bufs = [prepare(case, matrix, xs, r, "cuda:0") for r in range(world_size)]
        plan.append(("a2av", case, matrix, xs, bufs))
    torch.cuda.synchronize()
    for item in plan:
        for comm in comms:
            comm._debug_delay = (rng.choice((0, 1, 2)), rng.randrange(0, 200_000))
        ready = torch.cuda.Event()
        ready.record()
        for comm, stream in zip(comms, streams):
            stream.wait_event(ready)
            with torch.cuda.stream(stream):
                if item[0] == "ring":
                    _cases.run(comm, item[1], item[3][comm.rank])
                else:
                    run(comm, item[1], item[2], item[4][comm.rank])
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    results: list[str | None] = []
    for item in plan:
        for r in range(world_size):
            if item[0] == "ring":
                results.append(
                    _cases.check(item[1], r, world_size, item[2], item[3][r])[
                        "mismatch"
                    ]
                )
            else:
                results.append(check(item[1], item[2], item[3], r, item[4][r]))
    return results


@pytest.mark.parametrize("world_size", [3, 4])
def test_all_to_allv_mixed_with_p2p_and_injected_delays(
    world_size: int, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_mixed_worker, 1, tmp_path, world_size, 60)
    bad = [r for r in results if r is not None]
    assert not bad, bad[:3]


def _graph_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> list[str | None]:
    comm = _comm(kind, store, rank, size)
    plan = [
        Case("uniform", torch.bfloat16, seed=1),
        Case("steps", torch.uint8, offset=1, seed=2),
        Case("skewed", torch.float32, form="list", seed=3),
        Case("zeros", torch.int64, offset=1, seed=4),
    ]
    staged = []
    for case in plan:
        matrix = split_matrix(case, size, _slot(size))
        xs = make_inputs(matrix, case.dtype, case.seed)
        b = prepare(case, matrix, xs, rank, comm.device)
        run(comm, case, matrix, b)
        staged.append((case, matrix, b))
    total = torch.ones(17, device=comm.device)
    comm.all_reduce(total)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for i, (case, matrix, b) in enumerate(staged):
            run(comm, case, matrix, b)
            if i == 1:
                comm.all_reduce(total)
    results = []
    for step in range(4):
        inputs = []
        for case, matrix, b in staged:
            xs = make_inputs(matrix, case.dtype, 100 + 10 * step + case.seed)
            if case.form == "list":
                for t, piece in zip(b.ins, xs[rank].split(matrix[rank])):
                    t.copy_(piece)
            else:
                b.input.copy_(xs[rank])
            inputs.append(xs)
        graph.replay()
        if step % 2:
            case, matrix, b = staged[0]
            eager = make_inputs(matrix, case.dtype, 999)
            extra = prepare(case, matrix, eager, rank, comm.device)
            run(comm, case, matrix, extra)
            torch.cuda.synchronize()
            results.append(check(case, matrix, eager, rank, extra))
        torch.cuda.synchronize()
        for (case, matrix, b), xs in zip(staged, inputs):
            results.append(check(case, matrix, xs, rank, b))
    _close(comm, store)
    return results


@pytest.mark.parametrize("kind", KINDS)
def test_all_to_allv_in_a_cuda_graph(kind: str, tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_graph_worker, _world.world_size(), tmp_path, kind)
    for rank, results in enumerate(per_rank):
        bad = [r for r in results if r is not None]
        assert not bad, (rank, bad[:3])


def test_pair_blocks_come_from_the_pair_bytes() -> None:
    line = VEC_BYTES * THREADS
    assert all_to_allv.blocks(0) == 0
    assert all_to_allv.blocks(1) == 1
    assert all_to_allv.blocks(line + 1) == 2
    assert all_to_allv.blocks(1 << 30) == all_to_allv.MAX_PAIR_BLOCKS
    assert all_to_allv.MAX_PAIR_BLOCKS <= FLAG_BLOCKS


def test_overlap_check_sorts_the_intervals() -> None:
    w = 72
    buf = torch.zeros(2 * w * 4, dtype=torch.int32)
    views = list(buf.split(4))
    outs, ins = views[0::2], views[1::2]
    assert not overlaps(outs, ins)
    assert overlaps(outs, outs)
    alias = list(ins)
    alias[5] = buf[26:30]
    assert overlaps(outs, alias)
    empty = [buf[8 * q + 4 : 8 * q + 4] for q in range(w)]
    assert not overlaps(empty, ins)
    assert not overlaps(outs[:1] * 2, ins[:2])


def _errors_worker(rank: int, size: int, store: dist.Store) -> dict[str, str]:
    comm = Communicator(store, 0, 1, 0, scratch_bytes=SCRATCH)
    dev = comm.device
    x = torch.arange(10, dtype=torch.float32, device=dev)
    y = torch.zeros(10, dtype=torch.float32, device=dev)
    trio = virtual_world(3, scratch_bytes=SCRATCH, timeout=TIMEOUT)[0]
    z = torch.zeros(40, dtype=torch.float32, device=dev)
    parts = [z[0:5], z[5:10], z[10:15]]
    calls = {
        "count": lambda: comm.all_to_allv(y, x, [5, 5], [10]),
        "negative": lambda: comm.all_to_allv(y, x, [10], [-1]),
        "sum": lambda: comm.all_to_allv(y, x, [10], [9]),
        "own": lambda: comm.all_to_allv(y[:9], x, [9], [10]),
        "dtype": lambda: comm.all_to_allv(y.double(), x, [10], [10]),
        "overlap": lambda: comm.all_to_allv(x, x, [10], [10]),
        "list_count": lambda: comm.all_to_allv_list([y, y], [x]),
        "list_mixed": lambda: comm.all_to_allv_list([y.double()], [x]),
        "list_own": lambda: comm.all_to_allv_list([y[:9]], [x]),
        "list_same": lambda: comm.all_to_allv_list([x], [x]),
        "list_alias": lambda: trio.all_to_allv_list(
            parts, [z[20:25], z[25:30], z[8:13]]
        ),
    }
    errors = {}
    for name, call in calls.items():
        try:
            call()
            errors[name] = ""
        except (TypeError, ValueError) as e:
            errors[name] = type(e).__name__
    comm.all_to_allv(y, x, [10], [10])
    torch.cuda.synchronize()
    errors["works"] = "" if torch.equal(x, y) else "wrong"
    return errors


def test_invalid_all_to_allv_arguments_give_errors(tmp_path: pathlib.Path) -> None:
    (errors,) = _world.run(_errors_worker, 1, tmp_path)
    assert errors == {
        "count": "ValueError",
        "negative": "ValueError",
        "sum": "ValueError",
        "own": "ValueError",
        "dtype": "TypeError",
        "overlap": "ValueError",
        "list_count": "ValueError",
        "list_mixed": "TypeError",
        "list_own": "ValueError",
        "list_same": "ValueError",
        "list_alias": "ValueError",
        "works": "",
    }
