# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import threading
import time
from datetime import timedelta
from typing import TYPE_CHECKING

import _backend_world as _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import PycclError
from torchpyimpl.distributed.comms.pyccl.testing.virtual import virtual_world


if TYPE_CHECKING:
    from torchpyimpl.distributed.comms.pyccl._communicator import Communicator


pytestmark = [pytest.mark.gpu]

SCRATCH = 1 << 20
N = 4096
TIMEOUT = timedelta(seconds=10)
SLEEP_CYCLES = 1 << 30
ABORT_AFTER_S = 0.5
SAFETY_S = 10.0


def _message(source: int, index: int) -> torch.Tensor:
    base = (1000 * source + index) * N
    return torch.arange(base, base + N, dtype=torch.int32, device="cuda")


def _world_of(
    size: int, timeout: timedelta
) -> tuple[list[Communicator], list[torch.cuda.Stream]]:
    comms = virtual_world(size, scratch_bytes=SCRATCH, timeout=timeout)
    streams = [torch.cuda.Stream() for _ in comms]
    outs = []
    for comm, stream in zip(comms, streams):
        with torch.cuda.stream(stream):
            out = torch.empty(N, dtype=torch.int32, device="cuda")
            peer, source = (comm.rank + 1) % size, (comm.rank - 1) % size
            comm.batch_p2p([(_message(comm.rank, 99), peer)], [(out, source)])
            outs.append(out)
    torch.cuda.synchronize()
    for rank, out in enumerate(outs):
        assert torch.equal(out, _message((rank - 1) % size, 99))
    return comms, streams


def _wait_pending(comm: Communicator, want: set[int]) -> None:
    deadline = time.monotonic() + SAFETY_S
    while comm._pending_senders() != want:
        assert time.monotonic() < deadline, (comm._pending_senders(), want)
        time.sleep(1e-3)


def test_recv_any_takes_the_senders_in_turn() -> None:
    comms, streams = _world_of(4, TIMEOUT)
    sent = []
    for rank in (1, 2, 3):
        with torch.cuda.stream(streams[rank]):
            for index in range(2):
                sent.append(_message(rank, index))
                comms[rank].send(sent[-1], 0)
    left = {1: 2, 2: 2, 3: 2}
    got = []
    with torch.cuda.stream(streams[0]):
        for _ in range(6):
            streams[0].synchronize()
            _wait_pending(comms[0], {r for r, n in left.items() if n})
            out = torch.empty(N, dtype=torch.int32, device="cuda")
            source = comms[0].recv_any(out)
            left[source] -= 1
            got.append((source, out))
    torch.cuda.synchronize()
    assert [source for source, _ in got] == [1, 2, 3, 1, 2, 3]
    index = {1: 0, 2: 0, 3: 0}
    for source, out in got:
        assert torch.equal(out, _message(source, index[source])), source
        index[source] += 1


def test_recv_any_waits_for_the_earlier_receives() -> None:
    comms, streams = _world_of(3, TIMEOUT)
    early, late = _message(1, 0), _message(2, 0)
    with torch.cuda.stream(streams[1]):
        comms[1].send(early, 0)
    with torch.cuda.stream(streams[2]):
        comms[2].send(late, 0)
    first = torch.empty(N, dtype=torch.int32, device="cuda")
    out = torch.empty(N, dtype=torch.int32, device="cuda")
    with torch.cuda.stream(streams[0]):
        torch.cuda._sleep(SLEEP_CYCLES)
        comms[0].recv(first, 1)
        _wait_pending(comms[0], {1, 2})
        source = comms[0].recv_any(out)
    assert source == 2
    torch.cuda.synchronize()
    assert torch.equal(first, early)
    assert torch.equal(out, late)


def test_recv_any_stops_at_the_deadline() -> None:
    comms, streams = _world_of(2, timedelta(seconds=1))
    out = torch.empty(N, dtype=torch.int32, device="cuda")
    timer = threading.Timer(SAFETY_S, comms[0].abort)
    start = time.monotonic()
    timer.start()
    with pytest.raises(PycclError, match="rank 0: waited 1 s for a send from any rank"):
        comms[0].recv_any(out)
    timer.cancel()
    assert 1.0 <= time.monotonic() - start < SAFETY_S
    assert comms[0].error() is None
    message = _message(1, 5)
    with torch.cuda.stream(streams[1]):
        comms[1].send(message, 0)
    with torch.cuda.stream(streams[0]):
        assert comms[0].recv_any(out) == 1
    torch.cuda.synchronize()
    assert torch.equal(out, message)


def test_abort_stops_a_waiting_recv_any() -> None:
    comms, _ = _world_of(2, timedelta(seconds=4 * SAFETY_S))
    out = torch.empty(N, dtype=torch.int32, device="cuda")
    timer = threading.Timer(ABORT_AFTER_S, comms[0].abort)
    start = time.monotonic()
    timer.start()
    with pytest.raises(PycclError, match="the communicator was aborted"):
        comms[0].recv_any(out)
    timer.join()
    assert time.monotonic() - start < SAFETY_S
    with pytest.raises(PycclError, match="the communicator was aborted"):
        comms[0].recv_any(out)


def test_recv_any_rejects_bad_calls() -> None:
    comms, _ = _world_of(2, TIMEOUT)
    with pytest.raises(ValueError, match="one byte or more"):
        comms[0].recv_any(torch.empty(0, device="cuda"))
    out = torch.empty(N, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.zero_()
        with pytest.raises(RuntimeError, match="Do not use it in a CUDA graph capture"):
            comms[0].recv_any(out)


@_world.pyccl_worker
def _recv_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    x = torch.arange(1000, dtype=torch.float32, device=dev) + 1000 * rank
    if dist.group.WORLD._get_backend(dev).communicator.nodes > 1:
        if rank == 0:
            with pytest.raises(
                NotImplementedError, match="needs all ranks on one node"
            ):
                dist.recv(torch.empty_like(x))
        return
    reverse = dist.split_group(
        split_ranks=[list(reversed(range(size)))], timeout=_world.SHORT
    )
    assert reverse is not None
    if rank != 0:
        dist.send(x, dst=0)
        dist.send(x, dst=0)
        dist.send(x, dst=0, group=reverse)
        return
    sources = []
    for _ in range(size - 1):
        out = torch.empty_like(x)
        source = dist.recv(out)
        sources.append(source)
        assert torch.equal(out.cpu(), torch.arange(1000.0) + 1000 * source)
    assert sorted(sources) == list(range(1, size))
    for _ in range(size - 1):
        out = torch.empty_like(x)
        work = dist.irecv(out)
        assert work is not None
        work.wait()
        source = work._source_rank()
        assert torch.equal(out.cpu(), torch.arange(1000.0) + 1000 * source)
    for _ in range(size - 1):
        out = torch.empty_like(x)
        source = dist.recv(out, group=reverse)
        assert 0 < source < size
        assert torch.equal(out.cpu(), torch.arange(1000.0) + 1000 * source)
    backend = dist.group.WORLD._get_backend(dev)
    backend.start_coalescing()
    with pytest.raises(RuntimeError, match="cannot be in a coalescing window"):
        backend.recv_anysource([out], 0)
    backend.end_coalescing().wait()


@pytest.mark.multi_gpu
@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_c10d_recv_from_any_source(nodes: int) -> None:
    _world.spawn(_recv_worker, nodes=nodes, timeout=_world.SHORT)
