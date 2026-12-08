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

import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import Communicator, testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import ALGORITHMS


pytestmark = [pytest.mark.gpu]

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_SIZES = [1, 3, 8, 1000, 4097, 65_539, 300_001]
_SCRATCH = 256 << 10


def _comm(rank: int, size: int, store: dist.Store, **kwargs: Any) -> Communicator:
    kwargs.setdefault("timeout", timedelta(seconds=60))
    return Communicator(store, rank, size, rank, scratch_bytes=_SCRATCH, **kwargs)


def _on_device(
    x: torch.Tensor, rank: int, offset: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    view = _world.guarded(x, f"cuda:{rank}", offset)
    return view, view


def _check_case(
    comm: Communicator, rank: int, inputs: list[torch.Tensor], offset: int
) -> dict[str, Any]:
    _buf, x = _on_device(inputs[rank], rank, offset)
    comm.all_reduce(x)
    out = x.cpu()
    stats = T.error_stats(out, T.reference(inputs), T.error_bound(inputs))
    result = _world.compare(out, T.contract(inputs))
    result["equal"] = result["equal"] and _world.guards_intact(x)
    result["violations"] = stats.bound_violations
    result["nonfinite"] = stats.nonfinite_mismatches
    return result


def _patterns_worker(
    rank: int, size: int, store: dist.Store, dtype_name: str, algorithm: str
) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store)
    comm._algorithm = None if algorithm == "auto" else algorithm
    dtype = _DTYPES[dtype_name]
    results = []
    for pattern in T.Pattern:
        for numel in _SIZES:
            for offset in (0, 1):
                inputs = T.make_inputs(pattern, size, numel, dtype, seed=numel)
                r = _check_case(comm, rank, inputs, offset)
                r["case"] = f"{pattern.value}/{dtype_name}/n={numel}/offset={offset}"
                results.append(r)
    return results


@pytest.mark.parametrize("algorithm", ["auto", *ALGORITHMS])
@pytest.mark.parametrize("dtype_name", list(_DTYPES))
def test_matches_the_numerics_contract_bit_for_bit(
    dtype_name: str, algorithm: str, tmp_path: pathlib.Path
) -> None:
    per_rank = _world.run(
        _patterns_worker, _world.world_size(), tmp_path, dtype_name, algorithm
    )
    for cases in zip(*per_rank):
        name = cases[0]["case"]
        for rank, r in enumerate(cases):
            assert r["equal"], (name, rank, r["mismatch"])
            assert r["violations"] == 0, (name, rank, r)
            assert r["nonfinite"] == 0, (name, rank, r)
        assert len({r["digest"] for r in cases}) == 1, name


def _repeat_worker(rank: int, size: int, store: dist.Store) -> list[str]:
    comm = _comm(rank, size, store)
    inputs = T.make_inputs(T.Pattern.CANCEL, size, 100_003, torch.bfloat16)
    digests = []
    for _ in range(5):
        _buf, x = _on_device(inputs[rank], rank)
        comm.all_reduce(x)
        digests.append(_world.digest(x))
    return digests


def test_is_deterministic_across_calls(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_repeat_worker, _world.world_size(), tmp_path)
    assert len({d for digests in per_rank for d in digests}) == 1


def _stress_worker(rank: int, size: int, store: dist.Store, iters: int) -> list[Any]:
    comm = _comm(rank, size, store)
    rng = random.Random(rank)
    sizes = [4096, 65_539, 1000, 140_000]
    patterns = [T.Pattern.EXACT, T.Pattern.NORMAL]
    cases = []
    outs = []
    for i in range(iters):
        numel = sizes[i % len(sizes)]
        inputs = T.make_inputs(patterns[i % 2], size, numel, torch.bfloat16, seed=i)
        _buf, x = _on_device(inputs[rank], rank)
        comm._algorithm = (*ALGORITHMS, None)[i % (len(ALGORITHMS) + 1)]
        comm._debug_delay = (rng.choice([-1, 0, 1, 2]), rng.randrange(0, 300_000))
        comm.all_reduce(x)
        cases.append(inputs)
        outs.append(x)
    torch.cuda.synchronize()
    return [
        _world.compare(out, T.contract(inputs))["mismatch"]
        if _world.guards_intact(out)
        else "guard band changed"
        for out, inputs in zip(outs, cases)
    ]


def test_back_to_back_calls_with_injected_delays(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_stress_worker, _world.world_size(), tmp_path, 200)
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _follow(comm: Communicator, algorithm: str, x: torch.Tensor) -> None:
    if algorithm == "barrier":
        comm.barrier()
    else:
        comm._algorithm = algorithm
        comm.all_reduce(x)


def _run_ahead_worker(
    rank: int, size: int, store: dist.Store, phase: int, follow: str
) -> list[Any]:
    comm = _comm(rank, size, store)
    comm._debug_delay = (phase, 2_000_000 if rank == 0 else 0)
    order = ["two_shot_ws", follow, "two_shot_ws", follow, "two_shot_ws"]
    cases = [
        T.make_inputs(T.Pattern.EXACT, size, 140_000, torch.bfloat16, seed=i)
        for i in range(len(order))
    ]
    xs = [_on_device(inputs[rank], rank)[1] for inputs in cases]
    for algorithm in ("two_shot_ws", follow):
        _follow(comm, algorithm, _on_device(cases[0][rank], rank)[1])
    torch.cuda.synchronize()
    for x, algorithm in zip(xs, order):
        _follow(comm, algorithm, x)
    torch.cuda.synchronize()
    return [
        _world.compare(x, T.contract(inputs))["mismatch"]
        for x, inputs, algorithm in zip(xs, cases, order)
        if algorithm != "barrier"
    ]


@pytest.mark.parametrize("follow", [*ALGORITHMS, "barrier"])
@pytest.mark.parametrize("phase", [3, 4])
def test_two_shot_ws_resets_the_counts_before_a_peer_runs_ahead(
    tmp_path: pathlib.Path, phase: int, follow: str
) -> None:
    per_rank = _world.run(
        _run_ahead_worker, _world.world_size(), tmp_path, phase, follow
    )
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _graph_worker(
    rank: int, size: int, store: dist.Store, replays: int, algorithm: str | None
) -> list[Any]:
    comm = _comm(rank, size, store)
    comm._algorithm = algorithm
    shapes = [(4096, torch.bfloat16), (65_539, torch.float32), (17, torch.float16)]
    static = [torch.zeros(n, dtype=d, device=f"cuda:{rank}") for n, d in shapes]
    eager = torch.zeros(9000, dtype=torch.bfloat16, device=f"cuda:{rank}")
    for t in [*static, eager]:
        comm.all_reduce(t)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for t in static:
            comm.all_reduce(t)

    results = []
    for i in range(replays):
        inputs = [
            T.make_inputs(T.Pattern.NORMAL, size, n, d, seed=100 * i + j)
            for j, (n, d) in enumerate(shapes)
        ]
        for t, inp in zip(static, inputs):
            t.copy_(inp[rank])
        graph.replay()
        outs = [t.clone() for t in static]
        if i % 3 == 0:
            eager_in = T.make_inputs(T.Pattern.EXACT, size, eager.numel(), eager.dtype)
            eager.copy_(eager_in[rank])
            comm.all_reduce(eager)
            outs.append(eager.clone())
            inputs.append(eager_in)
        torch.cuda.synchronize()
        for out, inp in zip(outs, inputs):
            results.append(_world.compare(out, T.contract(inp))["mismatch"])
    return results


@pytest.mark.parametrize("algorithm", [None, "two_shot_ws"])
def test_cuda_graph_capture_and_replay(
    tmp_path: pathlib.Path, algorithm: str | None
) -> None:
    per_rank = _world.run(_graph_worker, _world.world_size(), tmp_path, 20, algorithm)
    for rank, mismatches in enumerate(per_rank):
        bad = [(i, m) for i, m in enumerate(mismatches) if m is not None]
        assert not bad, (rank, bad[:3])


def _streams_worker(rank: int, size: int, store: dist.Store, iters: int) -> list[Any]:
    comm = _comm(rank, size, store)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    cases = []
    for i in range(iters):
        inputs = T.make_inputs(T.Pattern.EXACT, size, 70_000, torch.float16, seed=i)
        with torch.cuda.stream(streams[i % 2]):
            _buf, x = _on_device(inputs[rank], rank)
            comm.all_reduce(x)
        cases.append((x, inputs))
    torch.cuda.synchronize()
    return [_world.compare(x, T.contract(inputs))["mismatch"] for x, inputs in cases]


def test_calls_on_two_streams_are_ordered(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_streams_worker, _world.world_size(), tmp_path, 40)
    for rank, mismatches in enumerate(per_rank):
        assert all(m is None for m in mismatches), (rank, mismatches)


def _two_comms_worker(rank: int, size: int, store: dist.Store) -> list[Any]:
    a = _comm(rank, size, store, name="a")
    b = _comm(rank, size, store, name="b")
    results = []
    for i in range(10):
        for comm in (a, b):
            inputs = T.make_inputs(T.Pattern.NORMAL, size, 5000, torch.bfloat16, seed=i)
            _buf, x = _on_device(inputs[rank], rank)
            comm.all_reduce(x)
            results.append(_world.compare(x, T.contract(inputs))["mismatch"])
    return results


def test_two_communicators_on_one_store(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_two_comms_worker, _world.world_size(), tmp_path)
    for rank, mismatches in enumerate(per_rank):
        assert all(m is None for m in mismatches), (rank, mismatches)


def _errors_worker(rank: int, size: int, store: dist.Store) -> dict[str, str]:
    comm = Communicator(store, 0, 1, 0, scratch_bytes=_SCRATCH)
    x = torch.arange(10, dtype=torch.float32, device="cuda:0")
    comm.all_reduce(x)
    errors = {"copy": str(x.tolist() == list(range(10)))}
    bad = {
        "device": torch.zeros(4, device="cpu"),
        "dtype": torch.zeros(4, dtype=torch.bool, device="cuda:0"),
        "layout": torch.zeros(4, 4, device="cuda:0").t(),
    }
    for name, t in bad.items():
        try:
            comm.all_reduce(t)
            errors[name] = ""
        except (TypeError, ValueError) as e:
            errors[name] = type(e).__name__
    return errors


def test_single_rank_and_invalid_inputs(tmp_path: pathlib.Path) -> None:
    (errors,) = _world.run(_errors_worker, 1, tmp_path)
    assert errors == {
        "copy": "True",
        "device": "ValueError",
        "dtype": "TypeError",
        "layout": "ValueError",
    }
