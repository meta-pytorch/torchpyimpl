# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

    from torchpyimpl.distributed.comms.pyccl import Communicator

import _cases
import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl._communicator import ALGORITHMS
from torchpyimpl.distributed.comms.pyccl.testing.virtual import virtual_world


pytestmark = [pytest.mark.gpu]

_SCRATCH = 256 << 10
_TIMEOUT = timedelta(seconds=30)
_FEW = (torch.bfloat16, torch.float32, torch.int32)


def _run_all(
    comms: list[Communicator],
    streams: list[torch.cuda.Stream],
    case: _cases.Case,
    bufs: list[_cases.Buffers],
) -> None:
    ready = torch.cuda.Event()
    ready.record()
    for comm, stream in zip(comms, streams):
        stream.wait_event(ready)
        with torch.cuda.stream(stream):
            _cases.run(comm, case, bufs[comm.rank])
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)


def _contract_worker(
    rank: int,
    size: int,
    store: dist.Store,
    world_size: int,
    family: str,
    dtype_names: list[str],
    algorithm: str | None,
) -> list[list[dict[str, Any]]]:
    comms = virtual_world(world_size, scratch_bytes=_SCRATCH, timeout=_TIMEOUT)
    streams = [torch.cuda.Stream() for _ in comms]
    for comm in comms:
        comm._algorithm = algorithm
    dtypes = tuple(getattr(torch, d) for d in dtype_names)
    results = []
    for case in _cases.cases(family, world_size, dtypes):
        xs = _cases.inputs(case, world_size)
        bufs = [
            _cases.prepare(case, r, world_size, xs, "cuda:0") for r in range(world_size)
        ]
        _run_all(comms, streams, case, bufs)
        torch.cuda.synchronize()
        results.append(
            [_cases.check(case, r, world_size, xs, bufs[r]) for r in range(world_size)]
        )
    return results


def _assert_all_match(results: list[list[dict[str, Any]]]) -> None:
    for per_rank in results:
        for rank, r in enumerate(per_rank):
            assert r["mismatch"] is None, (r["case"], rank, r["mismatch"])
        if per_rank[0]["case"].split("/")[0] in (
            "all_reduce",
            "all_gather",
            "broadcast",
        ):
            assert len({r["digest"] for r in per_rank}) == 1, per_rank[0]["case"]


@pytest.mark.parametrize("family", list(_cases.FAMILIES))
@pytest.mark.parametrize("world_size", [3, 8])
def test_virtual_ranks_match_the_contract(
    world_size: int, family: str, tmp_path: pathlib.Path
) -> None:
    dtypes = _cases.DTYPES if world_size == 3 else _FEW
    names = [str(d).removeprefix("torch.") for d in dtypes]
    (results,) = _world.run(
        _contract_worker, 1, tmp_path, world_size, family, names, None
    )
    _assert_all_match(results)


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("world_size", [2, 4, 5])
def test_each_all_reduce_algorithm_on_virtual_ranks(
    world_size: int, algorithm: str, tmp_path: pathlib.Path
) -> None:
    names = ["bfloat16", "float16", "float32"]
    (results,) = _world.run(
        _contract_worker, 1, tmp_path, world_size, "all_reduce", names, algorithm
    )
    _assert_all_match(results)


def _stress_worker(
    rank: int, size: int, store: dist.Store, world_size: int, count: int
) -> list[Any]:
    comms = virtual_world(world_size, scratch_bytes=_SCRATCH, timeout=_TIMEOUT)
    streams = [torch.cuda.Stream() for _ in comms]
    rng = random.Random(world_size)
    plan = []
    for case in _cases.random_cases(world_size, count, seed=world_size):
        xs = _cases.inputs(case, world_size)
        bufs = [
            _cases.prepare(case, r, world_size, xs, "cuda:0") for r in range(world_size)
        ]
        plan.append((case, xs, bufs))
    torch.cuda.synchronize()
    for i, (case, _, bufs) in enumerate(plan):
        for comm in comms:
            comm._debug_delay = (rng.choice([0, 1, 2]), rng.randrange(0, 200_000))
            comm._algorithm = (*ALGORITHMS, None)[i % (len(ALGORITHMS) + 1)]
            comm._exchange_blocks, comm._exchange_steps = ((None, None), (1, 3))[i % 2]
        _run_all(comms, streams, case, bufs)
    torch.cuda.synchronize()
    return [
        [
            _cases.check(case, r, world_size, xs, bufs[r])["mismatch"]
            for r in range(world_size)
        ]
        for case, xs, bufs in plan
    ]


@pytest.mark.parametrize("world_size", [3, 4])
def test_virtual_ranks_with_mixed_collectives_and_injected_delays(
    world_size: int, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_stress_worker, 1, tmp_path, world_size, 150)
    bad = [(i, m) for i, ms in enumerate(results) for m in ms if m is not None]
    assert not bad, bad[:3]
