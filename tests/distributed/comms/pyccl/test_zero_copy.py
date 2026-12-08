# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import itertools
from datetime import timedelta
from typing import Any, TYPE_CHECKING

import _cases
import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import PycclError, testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import (
    _segment,
    Communicator,
    WINDOW_NUMEL_LIMIT,
)
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp
from torchpyimpl.distributed.comms.pyccl.algorithms import window_reduce
from torchpyimpl.distributed.comms.pyccl.algorithms._common import VEC_BYTES


if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

LONG = timedelta(seconds=60)
SHORT = timedelta(seconds=2)
SLEEP_CYCLES = 200_000_000
LATE_NS = 2_000_000
CASES = (
    (torch.float32, 1),
    (torch.bfloat16, 37),
    (torch.float32, 4099),
    (torch.bfloat16, 3 << 20),
)
GUARD = 256
WINDOW_BYTES = 2 << 20
SCATTERED = ("reduce_scatter", "all_to_all", "scatter")
REDUCTIONS = ("all_reduce", "reduce_scatter", "reduce")


def _counted(fn: Callable[..., None], calls: list[int]) -> Callable[..., None]:
    def counted(*args: Any) -> None:
        calls[0] += 1
        fn(*args)

    return counted


def _comm(rank: int, size: int, store: dist.Store, timeout: timedelta) -> Communicator:
    comm = Communicator(store, rank, size, rank, timeout=timeout)
    comm._window_bytes = dict.fromkeys(comm._window_bytes, 0)
    calls = [0]
    comm._pull_window = _counted(comm._pull_window, calls)
    comm._reduce_window = _counted(comm._reduce_window, calls)
    comm.calls = calls
    return comm


def _same(out: torch.Tensor, want: torch.Tensor) -> bool:
    torch.cuda.synchronize()
    return T.first_bitwise_mismatch(out.cpu(), want) is None


def _call(
    comm: Communicator,
    kind: str,
    x: torch.Tensor,
    out: torch.Tensor,
    root: int = 0,
    op: ReduceOp = ReduceOp.SUM,
) -> None:
    if kind == "all_reduce":
        comm.all_reduce(x, op)
    elif kind == "reduce":
        comm.reduce(x, root, op)
    elif kind == "reduce_scatter":
        comm.reduce_scatter(out, x, op)
    elif kind == "broadcast":
        comm.broadcast(x, root)
    elif kind == "scatter":
        comm.scatter(out, x, root)
    elif kind == "gather":
        comm.gather(out if comm.rank == root else None, x, root)
    elif kind == "all_to_all":
        comm.all_to_all(out, x)
    else:
        comm.all_gather(out, x)


def _want(
    kind: str,
    rank: int,
    xs: list[torch.Tensor],
    root: int = 0,
    op: ReduceOp = ReduceOp.SUM,
) -> torch.Tensor:
    w = len(xs)
    n = xs[0].numel() // (w if kind in SCATTERED else 1)
    if kind == "all_reduce":
        return T.contract(xs, op)
    if kind == "reduce":
        return T.contract(xs, op) if rank == root else xs[rank]
    if kind == "reduce_scatter":
        return T.contract([x[rank * n : (rank + 1) * n] for x in xs], op)
    if kind == "broadcast":
        return xs[root]
    if kind == "scatter":
        return xs[root][rank * n : (rank + 1) * n]
    if kind == "all_to_all":
        return torch.cat([x[rank * n : (rank + 1) * n] for x in xs])
    return torch.cat(xs)


def _result(kind: str, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    return x if kind in ("all_reduce", "reduce", "broadcast") else out


def _contract_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    failures = []
    count = 0
    for dtype, n in CASES:
        for offset in (0, 2):
            inputs = [
                T.make_input(T.Pattern.NORMAL, r, size, size * n, dtype)
                for r in range(size)
            ]
            win = comm.window_empty(offset + size * n + 8, dtype)
            whole = win.tensor[offset : offset + size * n]
            part = win.tensor[offset : offset + n]
            whole.copy_(inputs[rank])
            out = torch.empty(size * n, dtype=dtype, device=comm.device)
            comm.all_gather(out, part)
            if not _same(out, torch.cat([x[:n] for x in inputs])):
                failures.append(f"all_gather {dtype} {n} {offset}")
            comm.all_to_all(out, whole)
            want = torch.cat([x[rank * n : (rank + 1) * n] for x in inputs])
            if not _same(out, want):
                failures.append(f"all_to_all {dtype} {n} {offset}")
            for root in range(size):
                out.zero_()
                comm.gather(out if rank == root else None, part, root)
                if rank == root and not _same(out, torch.cat([x[:n] for x in inputs])):
                    failures.append(f"gather {dtype} {n} {offset} root {root}")
                comm.scatter(out[:n], whole, root)
                if not _same(out[:n], inputs[root][rank * n : (rank + 1) * n]):
                    failures.append(f"scatter {dtype} {n} {offset} root {root}")
                comm.broadcast(whole, root)
                if not _same(whole, inputs[root]):
                    failures.append(f"broadcast {dtype} {n} {offset} root {root}")
                whole.copy_(inputs[rank])
            count += 2 + 3 * size
            comm.deregister_window(win)
    if rank == 1:
        with pytest.raises(ValueError, match="ratio"):
            comm.scatter(out[:2], out[:3], 0)
    return {"failures": failures, "calls": comm.calls[0], "expected": count}


def test_window_inputs_match_the_contract(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_contract_worker, 2, tmp_path):
        assert result["failures"] == []
        assert result["calls"] == result["expected"]


def _placed(raw: torch.Tensor, x: torch.Tensor, offset: int) -> torch.Tensor:
    raw.fill_(_world.CANARY)
    start = GUARD + offset * x.element_size()
    view = raw[start : start + x.numel() * x.element_size()].view(x.dtype)
    view.copy_(x.to(raw.device))
    return view


def _outside_intact(raw: torch.Tensor, view: torch.Tensor) -> bool:
    start = view.data_ptr() - raw.data_ptr()
    end = start + view.numel() * view.element_size()
    return bool((torch.cat([raw[:start], raw[end:]]) == _world.CANARY).all())


def _check_case(
    case: _cases.Case,
    rank: int,
    size: int,
    xs: list[torch.Tensor],
    raw: torch.Tensor,
    b: _cases.Buffers,
) -> str | None:
    torch.cuda.synchronize()
    want = _cases.expected(case, rank, size, xs)
    got = _cases.result(case, b)
    if want is None or got is None:
        return None
    mismatch = _world.compare(got.cpu(), want)["mismatch"]
    if mismatch is not None:
        return f"{case}: {mismatch}"
    if not _outside_intact(raw, b.input):
        return f"{case}: the window changed outside the tensor"
    if b.output is not None and not _world.guards_intact(b.output):
        return f"{case}: the output guard band changed"
    return None


def _reduction_worker(
    rank: int, size: int, store: dist.Store, family: str
) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    raw = comm.window_empty(WINDOW_BYTES, torch.uint8).tensor
    failures = []
    count = 0
    for case in _cases.cases(family, size):
        xs = _cases.inputs(case, size)
        b = _cases.prepare(case, rank, size, xs, comm.device)
        b = _cases.Buffers(_placed(raw, xs[rank], case.offset), b.output)
        _cases.run(comm, case, b)
        count += 1
        problem = _check_case(case, rank, size, xs, raw, b)
        if problem is not None:
            failures.append(problem)
    return {"failures": failures[:5], "calls": comm.calls[0], "expected": count}


@pytest.mark.parametrize("family", ["all_reduce", "reduce"])
def test_window_reductions_match_the_contract(
    family: str, tmp_path: pathlib.Path
) -> None:
    for result in _world.run(_reduction_worker, 2, tmp_path, family):
        assert result["failures"] == []
        assert result["calls"] == result["expected"]


def _alignment_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    raw = comm.window_empty(WINDOW_BYTES, torch.uint8).tensor
    failures = []
    count = 0
    for dtype in (torch.float8_e5m2, torch.bfloat16, torch.float32, torch.float64):
        vec = VEC_BYTES // dtype.itemsize
        sizes = sorted({1, vec - 1, vec + 1, 2 * size * vec - 1, 3 * size * vec + 5})
        for offset, numel, collective in itertools.product(
            range(vec), sizes, ("all_reduce", "reduce_scatter", "reduce")
        ):
            case = _cases.Case(
                collective, dtype, numel, root=1, offset=offset, seed=numel
            )
            xs = _cases.inputs(case, size)
            out = _world.guarded(torch.zeros(numel, dtype=dtype), comm.device)
            b = _cases.Buffers(_placed(raw, xs[rank], offset), out)
            _cases.run(comm, case, b)
            count += 1
            problem = _check_case(case, rank, size, xs, raw, b)
            if problem is not None:
                failures.append(problem)
    return {"failures": failures[:5], "calls": comm.calls[0], "expected": count}


def test_window_reductions_at_each_alignment(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_alignment_worker, 2, tmp_path):
        assert result["failures"] == []
        assert result["calls"] == result["expected"]


@pytest.mark.parametrize("itemsize", [1, 2, 4, 8])
def test_segments_cover_the_tensor_and_start_aligned(itemsize: int) -> None:
    for n, offset, w in itertools.product(
        (1, 7, 16, 33, 1000, 4097), range(0, VEC_BYTES, itemsize), (2, 3, 8)
    ):
        cuts = [_segment(n, itemsize, offset, q, w) for q in range(w)]
        assert cuts[0][0] == 0 and cuts[-1][1] == n
        assert all(lo <= hi for lo, hi in cuts)
        assert all(a[1] == b[0] for a, b in itertools.pairwise(cuts))
        for lo, hi in cuts[1:]:
            assert lo == hi or (offset + lo * itemsize) % VEC_BYTES == 0
        for lo, hi in cuts[:-1]:
            assert hi == n or (offset + hi * itemsize) % VEC_BYTES == 0


@pytest.mark.parametrize("kind", REDUCTIONS)
def test_window_path_needs_fewer_than_2_31_elements(kind: str) -> None:
    comm = Communicator.__new__(Communicator)
    calls: list[tuple[Any, ...]] = []
    comm._window = lambda *args: (None, 0)
    comm._run = lambda *args: calls.append(args)
    for numel, taken in ((WINDOW_NUMEL_LIMIT - 1, True), (WINDOW_NUMEL_LIMIT, False)):
        x = torch.empty(numel, dtype=torch.uint8, device="meta")
        assert comm._zero_copy(kind, x, None, 0, ReduceOp.SUM, None) is taken
    assert len(calls) == 1


def _graph_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    n = 1 << 20
    kinds = ("all_gather", *REDUCTIONS, "broadcast", "scatter")
    win = comm.window_empty(len(kinds) * size * n, torch.float32)
    slices = {
        kind: win.tensor[k * size * n :][: n * (size if kind in SCATTERED else 1)]
        for k, kind in enumerate(kinds)
    }
    outs = {kind: torch.empty(size * n, device=comm.device) for kind in slices}
    outs["reduce_scatter"] = outs["reduce_scatter"][:n]
    outs["scatter"] = outs["scatter"][:n]

    def calls() -> None:
        for kind, x in slices.items():
            _call(comm, kind, x, outs[kind], root=1, op=ReduceOp.AVG)

    for x in slices.values():
        x.fill_(1.0)
    calls()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        calls()
    good = []
    for step in range(3):
        xs = {}
        for kind, x in slices.items():
            xs[kind] = [
                T.make_input(T.Pattern.NORMAL, r, size, x.numel(), x.dtype, seed=step)
                for r in range(size)
            ]
            x.copy_(xs[kind][rank])
        graph.replay()
        good.append(
            all(
                _same(
                    _result(kind, x, outs[kind]),
                    _want(kind, rank, xs[kind], root=1, op=ReduceOp.AVG),
                )
                for kind, x in slices.items()
            )
        )
    return {"good": good}


def test_window_calls_in_a_cuda_graph(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_graph_worker, 2, tmp_path):
        assert result["good"] == [True, True, True]


def _race_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    n = 4 << 20
    win = comm.window_empty(n, torch.float32)
    out = torch.empty(size * n, device=comm.device)
    win.tensor.fill_(-1.0)
    comm.all_gather(out, win.tensor)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    late_writer = []
    early_overwrite = []
    for step in range(4):
        dist.PrefixStore(f"race{step}", store).set(f"go/{rank}", "1")
        dist.PrefixStore(f"race{step}", store).wait([f"go/{r}" for r in range(size)])
        if rank == 1:
            torch.cuda._sleep(SLEEP_CYCLES)
        win.tensor.fill_(float(step * 10 + rank))
        comm.all_gather(out, win.tensor)
        want = torch.cat([torch.full((n,), float(step * 10 + r)) for r in range(size)])
        late_writer.append(_same(out, want))
        dist.PrefixStore(f"race{step}b", store).set(f"go/{rank}", "1")
        dist.PrefixStore(f"race{step}b", store).wait([f"go/{r}" for r in range(size)])
        if rank == 0:
            with torch.cuda.stream(
                comm._side if step % 2 else torch.cuda.current_stream()
            ):
                torch.cuda._sleep(SLEEP_CYCLES)
        comm.all_gather(out, win.tensor)
        win.tensor.fill_(-2.0)
        early_overwrite.append(_same(out, want))
    return {"late_writer": late_writer, "early_overwrite": early_overwrite}


def test_window_barriers_order_the_pulls(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_race_worker, 2, tmp_path):
        assert result["late_writer"] == [True] * 4
        assert result["early_overwrite"] == [True] * 4


def _go(store: dist.Store, key: str, rank: int, size: int) -> None:
    dist.PrefixStore(key, store).set(f"go/{rank}", "1")
    dist.PrefixStore(key, store).wait([f"go/{r}" for r in range(size)])


def _root_race_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    n = 4 << 20
    win = comm.window_empty(size * n, torch.float32)
    x = win.tensor if kind == "scatter" else win.tensor[:n]
    out = torch.empty(n, device=comm.device)
    x.fill_(-1.0)
    _call(comm, kind, x, out)
    torch.cuda._sleep(1000)
    torch.cuda.synchronize()
    late_writer = []
    early_overwrite = []
    for step in range(4):
        _go(store, f"root{step}", rank, size)
        if rank == 0:
            torch.cuda._sleep(SLEEP_CYCLES)
        x.fill_(float(step * 10 + rank))
        _call(comm, kind, x, out)
        want = torch.full((n,), float(step * 10))
        late_writer.append(_same(_result(kind, x, out), want))
        _go(store, f"root{step}b", rank, size)
        x.fill_(float(step * 10 + rank))
        if rank == 1:
            with torch.cuda.stream(comm._side):
                torch.cuda._sleep(SLEEP_CYCLES)
        _call(comm, kind, x, out)
        got = _result(kind, x, out).clone()
        x.fill_(-2.0)
        early_overwrite.append(_same(got, want))
    return {"late_writer": late_writer, "early_overwrite": early_overwrite}


@pytest.mark.parametrize("kind", ["broadcast", "scatter"])
def test_window_barriers_order_the_root_pulls(
    kind: str, tmp_path: pathlib.Path
) -> None:
    for result in _world.run(_root_race_worker, 2, tmp_path, kind):
        assert result["late_writer"] == [True] * 4
        assert result["early_overwrite"] == [True] * 4


def _reduce_race_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    n = 4 << 20
    win = comm.window_empty(size * n, torch.float32)
    out = torch.empty(n, device=comm.device)
    results: dict[str, list[bool]] = {}
    for kind in REDUCTIONS:
        x = win.tensor if kind == "reduce_scatter" else win.tensor[:n]
        comm._debug_delay = (window_reduce.PULL, 0)
        x.fill_(1.0)
        _call(comm, kind, x, out, root=1)
        torch.cuda.synchronize()
        late_writer = []
        early_overwrite = []
        for step in range(3):
            xs = [
                T.make_input(T.Pattern.EXACT, r, size, x.numel(), x.dtype, seed=step)
                for r in range(size)
            ]
            want = _want(kind, rank, xs, root=1)
            _go(store, f"{kind}{step}", rank, size)
            if rank == 1:
                torch.cuda._sleep(SLEEP_CYCLES)
            x.copy_(xs[rank])
            _call(comm, kind, x, out, root=1)
            late_writer.append(_same(_result(kind, x, out), want))
            _go(store, f"{kind}{step}b", rank, size)
            x.copy_(xs[rank])
            torch.cuda.synchronize()
            comm._debug_delay = (window_reduce.PULL, LATE_NS if rank == 1 else 0)
            _call(comm, kind, x, out, root=1)
            got = _result(kind, x, out).clone()
            x.fill_(-7.0)
            early_overwrite.append(_same(got, want))
            comm._debug_delay = (window_reduce.PULL, 0)
        results[kind] = late_writer + early_overwrite
    return results


def test_window_barriers_order_the_reductions(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_reduce_race_worker, 2, tmp_path):
        assert result == {kind: [True] * 6 for kind in REDUCTIONS}


def _mismatch_worker(
    rank: int, size: int, store: dist.Store, kind: str, wrong: str
) -> dict[str, Any]:
    comm = _comm(rank, size, store, SHORT)
    n = 1 << 18
    numel = n * (size if kind in SCATTERED else 1)
    win = comm.window_empty(size * n + 64, torch.float32)
    out = torch.empty(size * n, device=comm.device)
    out = out if kind in ("all_gather", "all_to_all", "gather") else out[:n]
    _call(comm, kind, win.tensor[:numel], out)
    torch.cuda.synchronize()
    if wrong == "outside" and rank == 1:
        x = torch.zeros(numel, device=comm.device)
    elif wrong == "offset" and rank == 1:
        x = win.tensor[16 : 16 + numel]
    else:
        x = win.tensor[:numel]
    win.tensor.copy_(torch.arange(win.tensor.numel(), dtype=torch.float32))
    before = win.tensor.clone()
    _call(comm, kind, x, out)
    torch.cuda.synchronize()
    error = comm.error()
    changed = win.tensor != before
    window_changed = bool(changed.any())
    start = (x.data_ptr() - win.tensor.data_ptr()) // 4
    if 0 <= start <= win.tensor.numel() - numel:
        changed[start : start + numel] = False
    with pytest.raises(PycclError):
        _call(comm, kind, x, out)
    store.set(f"done/{rank}", "1")
    store.wait([f"done/{r}" for r in range(size)])
    return {
        "error": "" if error is None else str(error),
        "window_changed": window_changed,
        "outside_changed": bool(changed.any()),
    }


@pytest.mark.parametrize(
    ("kind", "wrong"),
    [
        ("all_gather", "outside"),
        ("all_gather", "offset"),
        ("broadcast", "offset"),
        ("scatter", "outside"),
        ("all_reduce", "outside"),
        ("all_reduce", "offset"),
        ("reduce_scatter", "offset"),
        ("reduce", "offset"),
    ],
)
def test_ranks_that_disagree_get_an_error(
    kind: str, wrong: str, tmp_path: pathlib.Path
) -> None:
    first, second = _world.run(_mismatch_worker, 2, tmp_path, kind, wrong)
    assert first["error"] and second["error"]
    if wrong == "outside":
        assert "zero-copy" in first["error"]
    else:
        assert "byte offset 0" in first["error"] and "byte offset 64" in first["error"]
    for result in (first, second):
        assert not result["outside_changed"]
        if kind in REDUCTIONS:
            assert not result["window_changed"]
