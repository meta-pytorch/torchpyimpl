# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta
from typing import Any, TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist

from tests.distributed.comms.pyccl import _world

from torchpyimpl.distributed.comms.pyccl import PycclError, testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import Communicator


if TYPE_CHECKING:
    import pathlib


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

LONG = timedelta(seconds=60)
SHORT = timedelta(seconds=2)
SLEEP_CYCLES = 200_000_000
CASES = (
    (torch.float32, 1),
    (torch.bfloat16, 37),
    (torch.float32, 4099),
    (torch.bfloat16, 3 << 20),
)


def _comm(rank: int, size: int, store: dist.Store, timeout: timedelta) -> Communicator:
    comm = Communicator(store, rank, size, rank, timeout=timeout)
    comm._window_bytes = 0
    calls = [0]
    pull = comm._pull_window

    def counted(*args: Any) -> None:
        calls[0] += 1
        pull(*args)

    comm._pull_window = counted
    comm.calls = calls
    return comm


def _same(out: torch.Tensor, want: torch.Tensor) -> bool:
    torch.cuda.synchronize()
    return T.first_bitwise_mismatch(out.cpu(), want) is None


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
            count += 2 + size
            comm.deregister_window(win)
    return {"failures": failures, "calls": comm.calls[0], "expected": count}


def test_window_inputs_match_the_contract(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_contract_worker, 2, tmp_path):
        assert result["failures"] == []
        assert result["calls"] == result["expected"]


def _graph_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = _comm(rank, size, store, LONG)
    n = 1 << 20
    win = comm.window_empty(n, torch.float32)
    out = torch.empty(size * n, device=comm.device)
    win.tensor.fill_(1.0)
    comm.all_gather(out, win.tensor)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        comm.all_gather(out, win.tensor)
    good = []
    for step in range(3):
        win.tensor.fill_(float(10 * step + rank))
        graph.replay()
        want = torch.cat([torch.full((n,), float(10 * step + r)) for r in range(size)])
        good.append(_same(out, want))
    return {"good": good}


def test_window_all_gather_in_a_cuda_graph(tmp_path: pathlib.Path) -> None:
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


def _mismatch_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> dict[str, Any]:
    comm = _comm(rank, size, store, SHORT)
    n = 1 << 18
    win = comm.window_empty(n + 64, torch.float32)
    out = torch.empty(size * n, device=comm.device)
    comm.all_gather(out, win.tensor[:n])
    torch.cuda.synchronize()
    if kind == "outside" and rank == 1:
        part = torch.zeros(n, device=comm.device)
    elif kind == "offset" and rank == 1:
        part = win.tensor[16 : 16 + n]
    else:
        part = win.tensor[:n]
    comm.all_gather(out, part)
    torch.cuda.synchronize()
    error = comm.error()
    with pytest.raises(PycclError):
        comm.all_gather(out, part)
    store.set(f"done/{rank}", "1")
    store.wait([f"done/{r}" for r in range(size)])
    return {"error": "" if error is None else str(error)}


@pytest.mark.parametrize("kind", ["outside", "offset"])
def test_ranks_that_disagree_get_an_error(kind: str, tmp_path: pathlib.Path) -> None:
    first, second = _world.run(_mismatch_worker, 2, tmp_path, kind)
    assert first["error"] and second["error"]
    if kind == "outside":
        assert "zero-copy" in first["error"]
    else:
        assert "byte offset 0" in first["error"] and "byte offset 64" in first["error"]
