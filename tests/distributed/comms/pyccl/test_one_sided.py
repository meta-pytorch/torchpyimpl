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

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl._communicator import Communicator
from torchpyimpl.distributed.comms.pyccl._multinode import MultiNodeCommunicator
from torchpyimpl.distributed.comms.pyccl._one_sided import MAX_COUNT
from torchpyimpl.distributed.comms.pyccl.algorithms import one_sided
from torchpyimpl.distributed.comms.pyccl.device import status as S


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

SCRATCH = 1 << 20
SHORT = timedelta(seconds=2)
LONG = timedelta(seconds=60)
SIZES = (1, 7, 4096, 65537, 1 << 20, 9 << 20)
SLOT = 9 << 20
IN_FLIGHT = 64
SIGNALS_IN_FLIGHT = 8
CHUNK = 4096
REPLAYS = 5
ABORT_AFTER_S = 0.5
SLOW_NS = 1_000_000
SLOW_LANE = 1
BUSY_CYCLES = 2_000_000_000
REUSE_BYTES = 16 << 20
KINDS = [
    "local",
    "one_node",
    pytest.param("network", marks=needs_net),
]


def _comm(
    kind: str, store: dist.Store, rank: int, size: int, timeout: timedelta
) -> Any:
    if kind == "local":
        return Communicator(
            store, rank, size, rank, scratch_bytes=SCRATCH, timeout=timeout
        )
    node = f"node{rank}" if kind == "network" else "node"
    return MultiNodeCommunicator(
        store, rank, size, rank, node=node, scratch_bytes=SCRATCH, timeout=timeout
    )


def _close(comm: Any, store: dist.Store) -> None:
    if isinstance(comm, MultiNodeCommunicator):
        comm.close()
    exits = dist.PrefixStore("exit", store)
    exits.set(str(comm.rank), "1")
    if comm.rank == 0:
        exits.wait([str(r) for r in range(comm.world_size)], LONG)


def _pattern(src: int, n: int, salt: int) -> torch.Tensor:
    return ((torch.arange(n, dtype=torch.int64) * 31 + src * 7 + salt) % 251).to(
        torch.uint8
    )


def _bytes(window: Any) -> torch.Tensor:
    return window.tensor.view(torch.uint8)


def _puts_worker(rank: int, size: int, store: dist.Store, kind: str) -> list[str]:
    comm = _comm(kind, store, rank, size, LONG)
    src = comm.window_empty(SLOT, torch.uint8)
    dst = comm.window_empty(size * (SLOT + 8), torch.uint8)
    others = [p for p in range(size) if p != rank]
    bad = []
    salt = 0
    for n in SIZES:
        for offset in (0, 3):
            for peers, sources in (
                ([(rank + 1) % size], [(rank - 1) % size]),
                (others, others),
            ):
                salt += 1
                _bytes(src)[:n].copy_(_pattern(rank, n, salt))
                for p in peers:
                    comm.put_signal(_bytes(src)[:n], p, dst, rank * (SLOT + 8) + offset)
                comm.wait_signal([(q, 0, 1) for q in sources])
                snaps = {
                    q: _bytes(dst)[q * (SLOT + 8) + offset :][:n].clone()
                    for q in sources
                }
                for q, snap in snaps.items():
                    if not torch.equal(snap.cpu(), _pattern(q, n, salt)):
                        bad.append(f"n={n} offset={offset} from {q}")
                comm.barrier()
    if kind != "network":
        plain = _pattern(rank, 1000, 99).to(comm.device)
        comm.put_signal(plain, (rank + 1) % size, dst, 0, signal=1)
        comm.wait_signal([((rank - 1) % size, 1, 1)])
        if not torch.equal(
            _bytes(dst)[:1000].cpu(), _pattern((rank - 1) % size, 1000, 99)
        ):
            bad.append("plain source")
        comm.barrier()
    torch.cuda.synchronize()
    _close(comm, store)
    return bad


@pytest.mark.parametrize("kind", KINDS)
def test_put_signal_moves_the_bytes(tmp_path: pathlib.Path, kind: str) -> None:
    for bad in _world.run(_puts_worker, _world.world_size(), tmp_path, kind):
        assert bad == []


def _slow_worker(rank: int, size: int, store: dist.Store, kind: str) -> list[bool]:
    comm = _comm(kind, store, rank, size, LONG)
    n = 1 << 20
    src = comm.window_empty(n, torch.uint8)
    dst = comm.window_empty(n, torch.uint8)
    comm.put_signal(_bytes(src), (rank + 1) % size, dst, 0, signal=0)
    comm.wait_signal([((rank - 1) % size, 0, 1)])
    comm.barrier()
    comm._one_sided._debug_delay_ns = SLOW_NS
    comm._one_sided._debug_lane_delay = (SLOW_LANE, SLOW_NS)
    same = []
    for salt in range(3):
        sender = salt % size
        receiver = (sender + 1) % size
        if rank == sender:
            _bytes(src).copy_(_pattern(rank, n, salt))
            comm.put_signal(_bytes(src), receiver, dst, 0, signal=1)
        elif rank == receiver:
            comm.wait_signal([(sender, 1, 1)])
            snap = _bytes(dst).clone()
            same.append(torch.equal(snap.cpu(), _pattern(sender, n, salt)))
        comm.barrier()
    torch.cuda.synchronize()
    _close(comm, store)
    return same


@pytest.mark.parametrize("kind", KINDS)
def test_put_signal_with_a_slow_writer(tmp_path: pathlib.Path, kind: str) -> None:
    results = _world.run(_slow_worker, _world.world_size(), tmp_path, kind)
    assert [same for result in results for same in result] == [True] * 3


def _busy_worker(rank: int, size: int, store: dist.Store, kind: str) -> list[bool]:
    comm = _comm(kind, store, rank, size, LONG)
    n = 1 << 20
    src = comm.window_empty(n, torch.uint8)
    _bytes(src).copy_(_pattern(rank, n, 11))
    side = torch.cuda.Stream(comm.device)
    warm = torch.empty(n, dtype=torch.uint8, device=comm.device)
    with torch.cuda.stream(side):
        torch.cuda._sleep(1)
        warm.fill_(0)
    side.synchronize()
    same = []
    for case in ("window_empty", "pending_write"):
        if case == "window_empty":
            if rank == 0:
                torch.cuda._sleep(BUSY_CYCLES)
            win = comm.window_empty(n, torch.uint8)
        else:
            plain = symm_mem.empty(n, dtype=torch.uint8, device=comm.device)
            if rank == 0:
                with torch.cuda.stream(side):
                    torch.cuda._sleep(BUSY_CYCLES)
                    plain.fill_(0)
            win = comm.register_window(plain)
        if rank == 1:
            comm.put_signal(_bytes(src), 0, win, 0, signal=1)
        elif rank == 0:
            comm.wait_signal([(1, 1, 1)])
            torch.cuda.synchronize()
            same.append(torch.equal(_bytes(win).cpu(), _pattern(1, n, 11)))
        comm.barrier()
    torch.cuda.synchronize()
    _close(comm, store)
    return same


@pytest.mark.parametrize("kind", KINDS)
def test_register_waits_for_pending_writes(tmp_path: pathlib.Path, kind: str) -> None:
    first, second = _world.run(_busy_worker, 2, tmp_path, kind)
    assert first == [True, True]
    assert second == []


def _reuse_worker(rank: int, size: int, store: dist.Store, kind: str) -> list[bool]:
    comm = _comm(kind, store, rank, size, LONG)
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    src = comm.window_empty(REUSE_BYTES, torch.uint8)
    dst = comm.window_empty(REUSE_BYTES, torch.uint8)
    comm._one_sided._debug_lane_delay = (SLOW_LANE, SLOW_NS)
    _bytes(src).fill_(255)
    torch.cuda.synchronize()
    same = []
    for salt in range(3):
        _bytes(src).copy_(_pattern(rank, REUSE_BYTES, salt).to(comm.device))
        comm.put_signal(_bytes(src), nxt, dst, 0, signal=1)
        _bytes(src).fill_(255)
        comm.wait_signal([(prev, 1, 1)])
        same.append(torch.equal(_bytes(dst).cpu(), _pattern(prev, REUSE_BYTES, salt)))
        comm.barrier()
    torch.cuda.synchronize()
    _close(comm, store)
    if isinstance(comm, MultiNodeCommunicator):
        with pytest.raises(ValueError, match="not an open window"):
            comm.put_signal(_bytes(src), nxt, dst, 0)
    return same


@pytest.mark.parametrize("kind", KINDS)
def test_reuse_the_source_after_a_put(tmp_path: pathlib.Path, kind: str) -> None:
    for same in _world.run(_reuse_worker, 2, tmp_path, kind):
        assert same == [True] * 3


def _repeat_worker(rank: int, size: int, store: dist.Store) -> dict[str, Any]:
    comm = Communicator(store, rank, size, rank, scratch_bytes=SCRATCH, signals=4)
    comm.window_empty(64, torch.uint8)
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    counts = []
    describe = one_sided.describe

    def record(index: int, lanes: int, count: int) -> int:
        counts.append(count)
        return describe(index, lanes, count)

    one_sided.describe = record
    for _ in range(3):
        comm.signal(nxt, 2)
    comm.wait_signal([(prev, 2, 1), (prev, 2, 1), (prev, 1, 0), (prev, 2, 1)])
    torch.cuda.synchronize()
    one_sided.describe = describe
    expected = int(comm._one_sided._expected[prev * 4 + 2].item())
    with pytest.raises(ValueError, match="count must be in the range"):
        comm.wait_signal([(prev, 2, MAX_COUNT), (prev, 2, 1)])
    comm.barrier()
    torch.cuda.synchronize()
    return {"expected": expected, "counts": sorted(counts)}


def test_wait_signal_merges_repeated_pairs(tmp_path: pathlib.Path) -> None:
    for result in _world.run(_repeat_worker, 2, tmp_path):
        assert result == {"expected": 3, "counts": [0, 3]}


def _match_worker(rank: int, size: int, store: dist.Store) -> bool:
    comm = Communicator(store, rank, size, rank, scratch_bytes=SCRATCH)
    peer = 1 - rank
    with pytest.raises(ValueError, match="the windows are not symmetric"):
        comm.window_empty(64 if rank == 0 else 128, torch.uint8)
    a = symm_mem.empty(4096, dtype=torch.uint8, device=comm.device)
    b = symm_mem.empty(4096, dtype=torch.uint8, device=comm.device)
    symm_mem.rendezvous(a, comm._group)
    symm_mem.rendezvous(b, comm._group)
    with pytest.raises(ValueError, match="segments of the ranks do not correspond"):
        comm.register_window(a if rank == 0 else b)
    first = comm.register_window(a)
    second = comm.register_window(b)
    with pytest.raises(ValueError, match="in the same order on all ranks"):
        comm.deregister_window(first if rank == 0 else second)
    src = torch.full((16,), rank + 1, dtype=torch.uint8, device=comm.device)
    comm.put_signal(src, peer, second, 8)
    comm.wait_signal([(peer, 0, 1)])
    torch.cuda.synchronize()
    moved = torch.equal(b[8:24].cpu(), torch.full((16,), peer + 1, dtype=torch.uint8))
    comm.deregister_window(first)
    comm.deregister_window(second)
    torch.cuda.synchronize()
    return moved


def test_register_checks_that_the_windows_match(tmp_path: pathlib.Path) -> None:
    assert _world.run(_match_worker, 2, tmp_path) == [True, True]


def _in_flight_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> dict[str, Any]:
    comm = _comm(kind, store, rank, size, LONG)
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    src = comm.window_empty(IN_FLIGHT * CHUNK, torch.uint8)
    dst = comm.window_empty(IN_FLIGHT * CHUNK, torch.uint8)
    _bytes(src).copy_(_pattern(rank, IN_FLIGHT * CHUNK, 5))
    for i in range(IN_FLIGHT):
        comm.put_signal(
            _bytes(src)[i * CHUNK : (i + 1) * CHUNK],
            nxt,
            dst,
            i * CHUNK,
            signal=i % SIGNALS_IN_FLIGHT,
        )
    per = IN_FLIGHT // SIGNALS_IN_FLIGHT
    comm.wait_signal([(prev, s, per) for s in range(SIGNALS_IN_FLIGHT)])
    data = torch.equal(_bytes(dst).cpu(), _pattern(prev, IN_FLIGHT * CHUNK, 5))
    comm.barrier()
    extra = list(range(SIGNALS_IN_FLIGHT, SIGNALS_IN_FLIGHT + 12))
    for p in range(size):
        if p != rank:
            for s in extra:
                comm.signal(p, s)
                comm.signal(p, s)
    comm.wait_signal([(p, s, 2) for p in range(size) if p != rank for s in extra])
    comm.wait_signal([(prev, 0, 0)])
    torch.cuda.synchronize()
    error = comm.error()
    _close(comm, store)
    return {"data": data, "error": None if error is None else str(error)}


@pytest.mark.parametrize("kind", KINDS)
def test_many_puts_and_signals_in_flight(tmp_path: pathlib.Path, kind: str) -> None:
    for result in _world.run(_in_flight_worker, _world.world_size(), tmp_path, kind):
        assert result == {"data": True, "error": None}


def _graph_worker(rank: int, size: int, store: dist.Store, kind: str) -> list[bool]:
    comm = _comm(kind, store, rank, size, LONG)
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    n = 65537
    src = comm.window_empty(n, torch.uint8)
    dst = comm.window_empty(n, torch.uint8)

    def body() -> None:
        comm.put_signal(_bytes(src), nxt, dst, 0, signal=2)
        comm.wait_signal([(prev, 2, 1)])

    _bytes(src).copy_(_pattern(rank, n, 0))
    body()
    comm.barrier()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    same = []
    for it in range(REPLAYS):
        _bytes(src).copy_(_pattern(rank, n, it + 1))
        graph.replay()
        same.append(torch.equal(_bytes(dst).cpu(), _pattern(prev, n, it + 1)))
        comm.barrier()
    torch.cuda.synchronize()
    _close(comm, store)
    return same


@pytest.mark.parametrize("kind", KINDS)
def test_put_signal_in_a_cuda_graph(tmp_path: pathlib.Path, kind: str) -> None:
    for same in _world.run(_graph_worker, _world.world_size(), tmp_path, kind):
        assert same == [True] * REPLAYS


def _stuck_worker(
    rank: int, size: int, store: dist.Store, kind: str, abort: bool
) -> dict[str, Any]:
    signals = dist.PrefixStore("stuck", store)
    comm = _comm(kind, store, rank, size, LONG if abort else SHORT)
    comm.window_empty(64, torch.uint8)
    result: dict[str, Any] = {}
    if rank == 0:
        timer = threading.Timer(ABORT_AFTER_S, comm.abort)
        start = time.monotonic()
        if abort:
            timer.start()
        comm.wait_signal([(1, 0, 1)])
        torch.cuda.synchronize()
        result["seconds"] = time.monotonic() - start
        timer.cancel()
        error = comm.error()
        assert error is not None
        result.update(error=str(error), code=error.code, peer=error.peer)
        result["healthy"] = torch.full((8,), 2.0, device=comm.device).sum().item()
        signals.set("done", "1")
    else:
        signals.wait(["done"], LONG)
    _close(comm, store)
    return result


@pytest.mark.parametrize("kind", KINDS)
def test_abort_stops_a_waiting_wait_signal(tmp_path: pathlib.Path, kind: str) -> None:
    first, _ = _world.run(_stuck_worker, 2, tmp_path, kind, True)
    assert first["code"] == 0
    assert "the communicator was aborted" in first["error"]
    assert first["seconds"] < LONG.total_seconds() / 2
    assert first["healthy"] == 16.0


@pytest.mark.parametrize("kind", KINDS)
def test_a_missing_signal_stops_wait_signal(tmp_path: pathlib.Path, kind: str) -> None:
    first, _ = _world.run(_stuck_worker, 2, tmp_path, kind, False)
    assert first["code"] == S.FLAG_TIMEOUT, first["error"]
    assert first["peer"] == 1
    assert (
        "rank 0: waited 2 s for signal 0 from rank 1. Rank 1 did not send it"
        in first["error"]
    )
    assert first["healthy"] == 16.0


def _errors_worker(rank: int, size: int, store: dist.Store) -> None:
    comm = Communicator(store, rank, size, rank, scratch_bytes=SCRATCH, signals=4)
    other = Communicator(
        dist.PrefixStore("other", store), rank, size, rank, scratch_bytes=SCRATCH
    )
    peer = 1 - rank
    with pytest.raises(ValueError, match="register a window first"):
        comm.wait_signal([(peer, 0, 1)])
    with pytest.raises(ValueError, match="not in symmetric memory"):
        comm.register_window(torch.empty(64, device=comm.device))
    win = comm.window_empty(64, torch.uint8)
    foreign = other.window_empty(64, torch.uint8)
    src = torch.zeros(16, dtype=torch.uint8, device=comm.device)
    with pytest.raises(ValueError, match="not an open window of this communicator"):
        comm.put_signal(src, peer, foreign, 0)
    with pytest.raises(ValueError, match="do not fit in the window of rank"):
        comm.put_signal(src, peer, win, 56)
    with pytest.raises(ValueError, match="do not fit in the window of rank"):
        comm.put_signal(src, peer, win, -1)
    with pytest.raises(ValueError, match=r"signal 4 is not in the range \[0, 4\)"):
        comm.signal(peer, 4)
    with pytest.raises(ValueError, match="is not a valid peer"):
        comm.put_signal(src, rank, win, 0)
    with pytest.raises(ValueError, match="count must be in the range"):
        comm.wait_signal([(peer, 0, -1)])
    comm.deregister_window(win)
    with pytest.raises(ValueError, match="not an open window of this communicator"):
        comm.put_signal(src, peer, win, 0)
    plain = symm_mem.empty(64, dtype=torch.uint8, device=comm.device)
    again = comm.register_window(plain)
    comm.put_signal(src, peer, again, 48, signal=3)
    comm.wait_signal([(peer, 3, 1)])
    torch.cuda.synchronize()


def test_window_errors(tmp_path: pathlib.Path) -> None:
    _world.run(_errors_worker, 2, tmp_path)
