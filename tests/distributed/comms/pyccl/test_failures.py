# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import threading
import time
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import pytest
import torch
import torch.distributed as dist

from tests.distributed.comms.pyccl import _world
from tests.distributed.comms.pyccl.test_multinode import needs_net

from torchpyimpl.distributed.comms.pyccl import PycclError
from torchpyimpl.distributed.comms.pyccl._communicator import Communicator
from torchpyimpl.distributed.comms.pyccl._multinode import MultiNodeCommunicator
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.testing.virtual import virtual_world


SHORT = timedelta(seconds=2)
LONG = timedelta(seconds=60)
SCRATCH = 1 << 20
MANY_LAUNCHES = 1 << 19
ABORT_AFTER_S = 0.5


def _healthy(device: torch.device) -> float:
    return torch.full((8,), 2.0, device=device).sum().item()


def _fault(comm: Any, kind: str, n: int) -> None:
    x = torch.ones(n, device=comm.device)
    if kind == "all_reduce":
        comm.all_reduce(x)
    elif kind == "all_reduce_ws":
        comm._algorithm = "two_shot_ws"
        comm.all_reduce(x)
    elif kind == "reduce_scatter":
        comm.reduce_scatter(torch.empty(n // 2, device=comm.device), x)
    elif kind == "all_gather_copy_engine":
        comm._copy_engine_bytes = 0
        comm.all_gather(torch.empty(2 * n, device=comm.device), x)
    else:
        comm.recv(x, 1)


def _report(comm: Any, n: int) -> dict[str, Any]:
    torch.cuda.synchronize()
    error = comm.error()
    assert error is not None
    with pytest.raises(PycclError) as info:
        comm.all_reduce(torch.ones(n, device=comm.device))
    raised = str(info.value)
    return {
        "error": str(error),
        "code": error.code,
        "peer": error.peer,
        "same": raised == str(error),
        "healthy": _healthy(comm.device),
    }


@pytest.mark.parametrize("algorithm", [None, "two_shot_ws"])
def test_virtual_rank_reports_a_missing_peer(algorithm: str | None) -> None:
    comms = virtual_world(2, scratch_bytes=SCRATCH, timeout=timedelta(seconds=1))
    comms[0]._algorithm = algorithm
    comms[0].all_reduce(torch.ones(1024, device="cuda"))
    result = _report(comms[0], 1024)
    assert result["code"] == S.FLAG_TIMEOUT
    assert result["peer"] == 1
    assert "rank 0: waited 1 s for a signal from rank 1" in result["error"]
    assert result["same"]
    assert result["healthy"] == 16.0
    assert comms[1].error() is None


@pytest.mark.parametrize("algorithm", [None, "two_shot_ws"])
def test_abort_stops_a_waiting_virtual_rank(algorithm: str | None) -> None:
    comms = virtual_world(2, scratch_bytes=SCRATCH, timeout=LONG)
    comms[0]._algorithm = algorithm
    timer = threading.Timer(ABORT_AFTER_S, comms[0].abort)
    start = time.monotonic()
    timer.start()
    comms[0].all_reduce(torch.ones(1 << 16, device="cuda"))
    torch.cuda.synchronize()
    timer.join()
    assert time.monotonic() - start < LONG.total_seconds() / 2
    result = _report(comms[0], 1024)
    assert result["code"] == 0
    assert "the communicator was aborted" in result["error"]
    assert result["healthy"] == 16.0


def _missing_peer_worker(
    rank: int, size: int, store: dist.Store, kind: str, n: int
) -> dict[str, Any]:
    signals = dist.PrefixStore("failures", store)
    comm = Communicator(
        store, rank, size, rank, name="first", scratch_bytes=SCRATCH, timeout=SHORT
    )
    result: dict[str, Any] = {}
    if rank == 0:
        _fault(comm, kind, n)
        result = _report(comm, n)
        signals.set("failed", "1")
    else:
        signals.wait(["failed"], LONG)
    again = Communicator(
        store, rank, size, rank, name="again", scratch_bytes=SCRATCH, timeout=LONG
    )
    y = torch.full((1000,), float(rank + 1), device=again.device)
    again.all_reduce(y)
    torch.cuda.synchronize()
    result["again"] = y[0].item()
    return result


@pytest.mark.multi_gpu
@pytest.mark.parametrize(
    ("kind", "n"),
    [
        ("all_reduce", 1024),
        ("all_reduce", 1 << 21),
        ("all_reduce_ws", 1 << 16),
        ("reduce_scatter", 1 << 16),
        ("all_gather_copy_engine", 1 << 19),
        ("recv", 4096),
    ],
)
def test_a_missing_peer_stops_the_kernel(
    tmp_path: pathlib.Path, kind: str, n: int
) -> None:
    first, second = _world.run(_missing_peer_worker, 2, tmp_path, kind, n)
    assert first["peer"] == 1, first["error"]
    assert first["code"] == S.FLAG_TIMEOUT, first["error"]
    assert "rank 0: " in first["error"]
    assert "rank 1" in first["error"]
    assert first["same"]
    assert first["healthy"] == 16.0
    assert first["again"] == second["again"] == 3.0


def _abort_worker(rank: int, size: int, store: dist.Store, kind: str) -> dict[str, Any]:
    signals = dist.PrefixStore("abort", store)
    comm = Communicator(
        store, rank, size, rank, name="abort", scratch_bytes=SCRATCH, timeout=LONG
    )
    if rank != 0:
        signals.wait(["aborted"], LONG)
        return {}
    timer = threading.Timer(ABORT_AFTER_S, comm.abort)
    start = time.monotonic()
    timer.start()
    _fault(comm, kind, 1 << 21)
    result = _report(comm, 1024)
    timer.join()
    result["seconds"] = time.monotonic() - start
    signals.set("aborted", "1")
    return result


@pytest.mark.multi_gpu
@pytest.mark.parametrize("kind", ["all_reduce", "all_reduce_ws"])
def test_abort_stops_a_waiting_kernel(tmp_path: pathlib.Path, kind: str) -> None:
    first, _ = _world.run(_abort_worker, 2, tmp_path, kind)
    assert first["code"] == 0
    assert "the communicator was aborted" in first["error"]
    assert first["seconds"] < LONG.total_seconds() / 2
    assert first["healthy"] == 16.0


def _net_missing_peer_worker(
    rank: int, size: int, store: dist.Store, kind: str, n: int
) -> dict[str, Any]:
    signals = dist.PrefixStore("net-failures", store)
    comm = MultiNodeCommunicator(
        store, rank, size, rank, node=f"node{rank}", timeout=SHORT
    )
    if kind == "recv":
        x = torch.ones(n, device=comm.device)
        comm.batch_p2p([(x, 1 - rank)], [(torch.empty_like(x), 1 - rank)])
        torch.cuda.synchronize()
    result: dict[str, Any] = {}
    if rank == 0:
        _fault(comm, kind, n)
        result = _report(comm, n)
        start = time.monotonic()
        comm.close()
        result["close_seconds"] = time.monotonic() - start
        signals.set("failed", "1")
        signals.wait(["closed"], LONG)
    else:
        signals.wait(["failed"], LONG)
        comm.close()
        signals.set("closed", "1")
    return result


@needs_net
@pytest.mark.parametrize(
    ("kind", "n", "text"),
    [
        ("all_reduce", 1024, "waited 2 s for small-message data from rank 1"),
        ("all_reduce", 1 << 22, "waited 2 s for network data from rank 1"),
        ("recv", 1 << 20, "waited 2 s for network data from rank 1"),
    ],
)
def test_a_missing_network_peer_stops_the_kernel(
    tmp_path: pathlib.Path, kind: str, n: int, text: str
) -> None:
    first, _ = _world.run(_net_missing_peer_worker, 2, tmp_path, kind, n)
    assert text in first["error"], first["error"]
    assert first["peer"] == 1
    assert first["code"] in (S.CQ_TIMEOUT, S.LL_TIMEOUT)
    assert first["same"]
    assert first["healthy"] == 16.0
    assert first["close_seconds"] < SHORT.total_seconds()


def _net_abort_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    signals = dist.PrefixStore("net-abort", store)
    comm = MultiNodeCommunicator(
        store, rank, size, rank, node=f"node{rank}", timeout=LONG
    )
    if rank != 0:
        signals.wait(["aborted"], LONG)
        comm.close()
        signals.set("closed", "1")
        return {}
    timer = threading.Timer(ABORT_AFTER_S, comm.abort)
    start = time.monotonic()
    timer.start()
    _fault(comm, "all_reduce", 1 << 22)
    result = _report(comm, 1024)
    timer.join()
    result["seconds"] = time.monotonic() - start
    comm.close()
    signals.set("aborted", "1")
    signals.wait(["closed"], LONG)
    return result


@needs_net
def test_abort_stops_a_waiting_network_kernel(tmp_path: pathlib.Path) -> None:
    first, _ = _world.run(_net_abort_worker, 2, tmp_path)
    assert first["code"] == 0
    assert "the communicator was aborted" in first["error"]
    assert first["seconds"] < LONG.total_seconds() / 2
    assert first["healthy"] == 16.0


def _collective(comm: Communicator, x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind in ("all_reduce", "all_reduce_ws"):
        comm._algorithm = "two_shot_ws" if kind == "all_reduce_ws" else None
        comm.all_reduce(x)
        return x
    comm._copy_engine_bytes = 0
    if kind == "all_gather_chunks":
        comm._copy_engine_split_bytes = 0
    out = torch.empty(2 * x.numel(), device=comm.device)
    comm.all_gather(out, x)
    return out


def _late_peer_worker(
    rank: int, size: int, store: dist.Store, n: int, delay: int, kind: str
) -> dict[str, Any]:
    signals = dist.PrefixStore("late", store)
    timeout = SHORT if rank == 0 else timedelta(seconds=8)
    comm = Communicator(
        store, rank, size, rank, name="late", scratch_bytes=SCRATCH, timeout=timeout
    )
    x = torch.full((n,), float(rank + 1), device=comm.device)
    if rank == 0:
        if not delay:
            signals.wait(["ready"], LONG)
        _collective(comm, x, kind)
        _collective(comm, torch.full_like(x, 100.0), kind)
        torch.cuda.synchronize()
        failed = comm.error() is not None
        signals.set("failed", "1")
        signals.wait(["done"], LONG)
        return {"failed": failed}
    if delay:
        comm._debug_delay = (delay, int(3e9))
    else:
        signals.set("ready", "1")
        signals.wait(["failed"], LONG)
    result = _collective(comm, x, kind)
    torch.cuda.synchronize()
    error = comm.error()
    signals.set("done", "1")
    return {"error": "" if error is None else str(error), "value": result.tolist()}


@pytest.mark.multi_gpu
@pytest.mark.parametrize("n", [1024, 1 << 16, MANY_LAUNCHES])
@pytest.mark.parametrize(
    ("kind", "delay"),
    [
        ("all_reduce", 0),
        ("all_reduce", 1),
        ("all_reduce_ws", 0),
        ("all_reduce_ws", 1),
        ("all_reduce_ws", 2),
        ("all_gather_copy_engine", 0),
        ("all_gather_copy_engine", 1),
        ("all_gather_copy_engine", 2),
        ("all_gather_chunks", 0),
        ("all_gather_chunks", 1),
        ("all_gather_chunks", 2),
    ],
)
def test_a_healthy_peer_never_gets_wrong_data_after_an_abort(
    tmp_path: pathlib.Path, n: int, delay: int, kind: str
) -> None:
    first, second = _world.run(_late_peer_worker, 2, tmp_path, n, delay, kind)
    want = [3.0] * n if kind.startswith("all_reduce") else [1.0] * n + [2.0] * n
    assert first["failed"]
    if kind == "all_gather_chunks":
        assert "for a signal from rank 0" in second["error"], second["error"]
    elif delay and n < MANY_LAUNCHES:
        assert second["error"] == "", second["error"]
    assert second["error"] or second["value"] == want, second["value"][:8]


def _net_late_peer_worker(
    rank: int, size: int, store: dist.Store, n: int
) -> dict[str, Any]:
    signals = dist.PrefixStore("net-late", store)
    timeout = SHORT if rank == 0 else timedelta(seconds=8)
    comm = MultiNodeCommunicator(
        store, rank, size, rank, node=f"node{rank}", timeout=timeout
    )
    x = torch.full((n,), float(rank + 1), device=comm.device)
    if rank == 0:
        comm.all_reduce(x)
        comm.all_reduce(torch.full_like(x, 100.0))
        torch.cuda.synchronize()
        failed = comm.error() is not None
        comm.close()
        signals.set("failed", "1")
        signals.wait(["done"], LONG)
        return {"failed": failed}
    signals.wait(["failed"], LONG)
    comm.all_reduce(x)
    torch.cuda.synchronize()
    error = comm.error()
    signals.set("done", "1")
    return {
        "error": "" if error is None else str(error),
        "value": x[:: max(1, n // 64)].tolist(),
    }


@needs_net
@pytest.mark.parametrize("n", [1024, 1 << 22])
def test_a_healthy_network_peer_never_gets_wrong_data_after_an_abort(
    tmp_path: pathlib.Path, n: int
) -> None:
    first, second = _world.run(_net_late_peer_worker, 2, tmp_path, n)
    assert first["failed"]
    assert second["error"] or all(v == 3.0 for v in second["value"]), second["value"][
        :8
    ]
