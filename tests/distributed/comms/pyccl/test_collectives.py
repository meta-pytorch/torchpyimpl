# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import random
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import _cases
import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import Communicator, testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import ALGORITHMS
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp
from torchpyimpl.distributed.comms.pyccl.algorithms import exchange, reduce_scatter
from torchpyimpl.distributed.comms.pyccl.algorithms._common import SMALL_LAUNCH_BLOCKS
from torchpyimpl.distributed.comms.pyccl.device.sync import FLAG_BLOCKS


pytestmark = [pytest.mark.gpu]

_SCRATCH = 256 << 10
_SAME_ON_ALL_RANKS = ("all_reduce", "all_gather", "broadcast")
_ENGINES = pytest.mark.parametrize(
    "copy_engine", [False, True], ids=["sm", "copy_engine"]
)


def _comm(
    rank: int, size: int, store: dist.Store, copy_engine: bool = False
) -> Communicator:
    comm = Communicator(
        store, rank, size, rank, scratch_bytes=_SCRATCH, timeout=timedelta(seconds=60)
    )
    if copy_engine:
        comm._copy_engine_bytes = 0
    return comm


def _family_worker(
    rank: int, size: int, store: dist.Store, family: str, copy_engine: bool = False
) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store, copy_engine)
    results = []
    for case in _cases.cases(family, size):
        xs = _cases.inputs(case, size)
        b = _cases.prepare(case, rank, size, xs, comm.device)
        _cases.run(comm, case, b)
        torch.cuda.synchronize()
        results.append(_cases.check(case, rank, size, xs, b))
    return results


@pytest.mark.parametrize(
    ("family", "copy_engine"),
    [*((f, False) for f in _cases.FAMILIES), ("exchange", True)],
    ids=[*_cases.FAMILIES, "exchange-copy_engine"],
)
def test_matches_the_contract_bit_for_bit(
    family: str, copy_engine: bool, tmp_path: pathlib.Path
) -> None:
    per_rank = _world.run(
        _family_worker, _world.world_size(), tmp_path, family, copy_engine
    )
    for results in zip(*per_rank):
        name = results[0]["case"]
        for rank, r in enumerate(results):
            assert r["mismatch"] is None, (name, rank, r["mismatch"])
        if name.split("/")[0] in _SAME_ON_ALL_RANKS:
            assert len({r["digest"] for r in results}) == 1, name


def _stress_worker(
    rank: int, size: int, store: dist.Store, count: int, copy_engine: bool
) -> list[Any]:
    comm = _comm(rank, size, store, copy_engine)
    rng = random.Random(rank)
    plan = []
    for case in _cases.random_cases(size, count, seed=size):
        xs = _cases.inputs(case, size)
        plan.append((case, xs, _cases.prepare(case, rank, size, xs, comm.device)))
    torch.cuda.synchronize()
    for i, (case, _, b) in enumerate(plan):
        comm._debug_delay = (rng.choice([-1, 0, 1, 2]), rng.randrange(0, 200_000))
        comm._algorithm = (*ALGORITHMS, None)[i % (len(ALGORITHMS) + 1)]
        _cases.run(comm, case, b)
    torch.cuda.synchronize()
    return [_cases.check(case, rank, size, xs, b)["mismatch"] for case, xs, b in plan]


@_ENGINES
def test_mixed_collectives_back_to_back_with_injected_delays(
    tmp_path: pathlib.Path, copy_engine: bool
) -> None:
    per_rank = _world.run(
        _stress_worker, _world.world_size(), tmp_path, 300, copy_engine
    )
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _steps_worker(rank: int, size: int, store: dist.Store) -> list[Any]:
    comm = _comm(rank, size, store)
    comm._exchange_blocks = 1
    comm._exchange_steps = 3
    dtypes = (torch.bfloat16, torch.int32)
    plan = []
    for case in _cases.cases("exchange", size, dtypes, (4096, 70_001)):
        xs = _cases.inputs(case, size)
        plan.append((case, xs, _cases.prepare(case, rank, size, xs, comm.device)))
    torch.cuda.synchronize()
    for i, (case, _, b) in enumerate(plan):
        late = (rank == case.root) == (i % 2 == 0)
        comm._debug_delay = (0, 50_000) if late else (2, 0)
        _cases.run(comm, case, b)
    torch.cuda.synchronize()
    return [_cases.check(case, rank, size, xs, b)["mismatch"] for case, xs, b in plan]


def test_exchange_steps_with_injected_delays(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_steps_worker, _world.world_size(), tmp_path)
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _graph_worker(
    rank: int, size: int, store: dist.Store, replays: int, copy_engine: bool
) -> list[Any]:
    comm = _comm(rank, size, store, copy_engine)
    root = size - 1
    plan = [
        _cases.Case("all_reduce", torch.bfloat16, 70_001, ReduceOp.MAX),
        _cases.Case("all_reduce", torch.int32, 4096, ReduceOp.AVG),
        _cases.Case("reduce", torch.float32, 3000, ReduceOp.PREMUL_SUM, root=root),
        _cases.Case("reduce_scatter", torch.float16, 9000, ReduceOp.AVG, offset=1),
        _cases.Case("all_gather", torch.bfloat16, 37),
        _cases.Case("all_gather", torch.float32, 200_003),
        _cases.Case("all_gather", torch.bfloat16, 150_001, offset=1),
        _cases.Case("all_to_all", torch.int8, 40_000),
        _cases.Case("broadcast", torch.float32, 5000, root=root),
        _cases.Case("gather", torch.int64, 300, root=root),
        _cases.Case("scatter", torch.bfloat16, 3000, root=root),
        _cases.Case("ring", torch.float32, 9000),
        _cases.Case("all_pairs", torch.uint8, 333),
    ]
    staged = []
    for case in plan:
        xs = _cases.inputs(case, size)
        b = _cases.prepare(case, rank, size, xs, comm.device)
        _cases.run(comm, case, b)
        staged.append((case, b))
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for case, b in staged:
            _cases.run(comm, case, b)

    results = []
    for i in range(replays):
        inputs = []
        for case, b in staged:
            xs = _cases.inputs(dataclasses.replace(case, seed=i + 1), size)
            b.input.copy_(xs[rank])
            inputs.append(xs)
        graph.replay()
        if i % 3 == 0:
            comm.barrier()
            comm.all_reduce(torch.ones(17, device=comm.device), ReduceOp.MIN)
        torch.cuda.synchronize()
        for (case, b), xs in zip(staged, inputs):
            results.append(_cases.check(case, rank, size, xs, b)["mismatch"])
    return results


@_ENGINES
def test_cuda_graph_capture_and_replay(
    tmp_path: pathlib.Path, copy_engine: bool
) -> None:
    per_rank = _world.run(_graph_worker, _world.world_size(), tmp_path, 12, copy_engine)
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _first_call_in_capture_worker(rank: int, size: int, store: dist.Store) -> str:
    comm = _comm(rank, size, store)
    x = torch.ones(64, dtype=torch.float64, device=comm.device)
    graph = torch.cuda.CUDAGraph()
    error = ""
    try:
        with torch.cuda.graph(graph):
            comm.all_reduce(x, ReduceOp.PRODUCT)
    except RuntimeError as e:
        error = str(e)
    comm.all_reduce(x, ReduceOp.PRODUCT)
    torch.cuda.synchronize()
    return error


def test_the_first_call_in_a_capture_gives_a_clear_error(
    tmp_path: pathlib.Path,
) -> None:
    per_rank = _world.run(_first_call_in_capture_worker, _world.world_size(), tmp_path)
    for error in per_rank:
        assert "before the capture" in error, error


def _errors_worker(rank: int, size: int, store: dist.Store) -> dict[str, str]:
    comm = Communicator(store, 0, 1, 0, scratch_bytes=_SCRATCH)
    dev = comm.device
    x = torch.arange(10, dtype=torch.float32, device=dev)
    calls = {
        "bool": lambda: comm.all_reduce(torch.zeros(4, dtype=torch.bool, device=dev)),
        "premul_int": lambda: comm.all_reduce(
            torch.zeros(4, dtype=torch.int32, device=dev),
            ReduceOp.PREMUL_SUM,
            factor=2.0,
        ),
        "premul_no_factor": lambda: comm.all_reduce(x, ReduceOp.PREMUL_SUM),
        "factor_with_sum": lambda: comm.all_reduce(x, factor=2.0),
        "root": lambda: comm.broadcast(x, 1),
        "peer_self": lambda: comm.send(x, 0),
        "rs_sizes": lambda: comm.reduce_scatter(x[:3], x),
        "ag_dtype": lambda: comm.all_gather(x.double(), x),
        "a2a_sizes": lambda: comm.all_to_all(x[:7], x[:6]),
        "gather_none": lambda: comm.gather(None, x, 0),
        "device": lambda: comm.all_gather(x.cpu(), x),
        "layout": lambda: comm.broadcast(torch.zeros(4, 4, device=dev).t(), 0),
    }
    errors = {}
    for name, call in calls.items():
        try:
            call()
            errors[name] = ""
        except (TypeError, ValueError) as e:
            errors[name] = type(e).__name__
    return errors


def test_invalid_arguments_give_errors(tmp_path: pathlib.Path) -> None:
    (errors,) = _world.run(_errors_worker, 1, tmp_path)
    assert errors == {
        "bool": "TypeError",
        "premul_int": "TypeError",
        "premul_no_factor": "ValueError",
        "factor_with_sum": "ValueError",
        "root": "ValueError",
        "peer_self": "ValueError",
        "rs_sizes": "ValueError",
        "ag_dtype": "TypeError",
        "a2a_sizes": "ValueError",
        "gather_none": "ValueError",
        "device": "ValueError",
        "layout": "ValueError",
    }


def _large_worker(rank: int, size: int, store: dist.Store) -> list[str]:
    comm = Communicator(store, rank, size, rank, timeout=timedelta(seconds=60))
    n = (64 << 20) // 2 // size
    bad = []
    for op in (ReduceOp.SUM, ReduceOp.AVG):
        xs = T.make_inputs(
            T.Pattern.NORMAL, size, size * n, torch.bfloat16, seed=int(op)
        )
        parts = [x[rank * n : (rank + 1) * n] for x in xs]
        for out_dtype in (torch.bfloat16, torch.float32):
            out = torch.empty(n, dtype=out_dtype, device=comm.device)
            comm.reduce_scatter(out, xs[rank].to(comm.device), op)
            want = T.contract(parts, op, None, out_dtype)
            if T.first_bitwise_mismatch(out.cpu(), want) is not None:
                bad.append(f"reduce_scatter {op.name} {out_dtype}")
        x = xs[rank].to(comm.device)
        comm.reduce(x, 0, op)
        want = T.contract(xs, op) if rank == 0 else xs[rank]
        if T.first_bitwise_mismatch(x.cpu(), want) is not None:
            bad.append(f"reduce {op.name}")
    xs = T.make_inputs(T.Pattern.NORMAL, size, size * n, torch.bfloat16, seed=5)
    out = torch.empty(size * n, dtype=torch.bfloat16, device=comm.device)
    comm.all_to_all(out, xs[rank].to(comm.device))
    want = torch.cat([x[rank * n : (rank + 1) * n] for x in xs])
    if T.first_bitwise_mismatch(out.cpu(), want) is not None:
        bad.append("all_to_all")
    comm.all_gather(out, xs[rank][:n].to(comm.device))
    if T.first_bitwise_mismatch(out.cpu(), torch.cat([x[:n] for x in xs])) is not None:
        bad.append("all_gather")
    return bad


def test_large_launches_use_all_flag_blocks(tmp_path: pathlib.Path) -> None:
    size = _world.world_size()
    n_vec = (64 << 20) // size // 16
    for module in (reduce_scatter, exchange):
        assert module.blocks(n_vec, size) == FLAG_BLOCKS
        assert module.blocks(n_vec // 4, size) == SMALL_LAUNCH_BLOCKS
    per_rank = _world.run(_large_worker, size, tmp_path)
    assert all(not bad for bad in per_rank), per_rank
