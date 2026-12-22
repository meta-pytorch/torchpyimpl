# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl._modes import MODES, replay, REPLAYS, run
from tests.distributed.backends.pyccl.test_allreduce import _kernel_calls, _ll_bytes

from torchpyimpl.distributed.backends.pyccl._buffers import CHANNELS, SLOT_BYTES, SLOTS
from torchpyimpl.distributed.backends.pyccl.kernels import p2p


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]

_M = 1 << 20
_SIZES = [24, 4096, _M + 3, 20 * _M]


def _bytes(rank: int, nbytes: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed * 1009 + rank)
    return torch.randint(0, 256, (nbytes,), generator=g, dtype=torch.uint8).cuda()


def _ring(rank: int, ws: int) -> tuple[int, int]:
    return (rank + 1) % ws, (rank - 1) % ws


@dist_worker(backend="pyccl")
def _send_recv(rank: int, ws: int, mode: str) -> None:
    nxt, prv = _ring(rank, ws)
    srcs = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in _SIZES]
    outs = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in _SIZES]

    def inputs(base: int) -> list[torch.Tensor]:
        return [_bytes(rank, n, s) for s, n in enumerate(_SIZES, base)]

    def ops(async_op: bool) -> list[dist.Work | None]:
        works = []
        for src, out in zip(srcs, outs, strict=True):
            pair = [(dist.isend, src, nxt), (dist.irecv, out, prv)]
            for start, tensor, peer in pair if rank % 2 == 0 else pair[::-1]:
                work = start(tensor, peer)
                if async_op:
                    works.append(work)
                else:
                    work.wait()
        return works

    def check(base: int, results: list[torch.Tensor]) -> None:
        for s, (n, out) in enumerate(zip(_SIZES, results, strict=True), base):
            assert torch.equal(out, _bytes(prv, n, s))

    for src, source in zip(srcs, inputs(0), strict=True):
        src.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs)
    assert calls == ["p2p_messages"] * 2 * len(_SIZES)
    if graph is not None:
        bases = [len(_SIZES) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], srcs, outs)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


@dist_worker(backend="pyccl")
def _send_before_recv(rank: int, ws: int) -> None:
    host = dist.new_group(backend="gloo")
    sizes = [100, (SLOTS - 1) * CHANNELS * SLOT_BYTES]
    if rank == 0:
        for seed, nbytes in enumerate(sizes):
            dist.send(_bytes(0, nbytes, seed), 1)
        torch.cuda.synchronize()
    dist.barrier(group=host)
    t = torch.full((4 * _M,), float(rank), device="cuda")
    dist.all_reduce(t)
    assert torch.equal(t, torch.full_like(t, sum(range(ws))))
    if rank == 1:
        for seed, nbytes in enumerate(sizes):
            out = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
            dist.recv(out, 0)
            assert torch.equal(out, _bytes(0, nbytes, seed))


@dist_worker(backend="pyccl")
def _batch(rank: int, ws: int, mode: str) -> None:
    nxt, prv = _ring(rank, ws)
    sizes = [20 * _M, 3 * SLOT_BYTES + 7]
    srcs = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]
    outs = [torch.empty(n, dtype=torch.uint8, device="cuda") for n in sizes]

    def inputs(base: int) -> list[torch.Tensor]:
        return [_bytes(rank, n, s) for s, n in enumerate(sizes, base)]

    def ops(async_op: bool) -> list[dist.Work | None]:
        p2p_ops = []
        for src, out in zip(srcs, outs, strict=True):
            p2p_ops.append(dist.P2POp(dist.isend, src, nxt))
            p2p_ops.append(dist.P2POp(dist.irecv, out, prv))
        works = dist.batch_isend_irecv(p2p_ops)
        if async_op:
            return works
        for work in works:
            work.wait()
        return []

    def check(base: int, results: list[torch.Tensor]) -> None:
        for s, (n, out) in enumerate(zip(sizes, results, strict=True), base):
            assert torch.equal(out, _bytes(prv, n, s))

    for src, source in zip(srcs, inputs(0), strict=True):
        src.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs)
    assert calls == ["p2p_messages"]
    if graph is not None:
        bases = [len(sizes) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], srcs, outs)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


@dist_worker(backend="pyccl")
def _misaligned(rank: int, ws: int) -> None:
    nxt, prv = _ring(rank, ws)
    nbytes = _M + 5
    src = torch.empty(nbytes + 1, dtype=torch.uint8, device="cuda")[1:]
    src.copy_(_bytes(rank, nbytes, 0))
    out = torch.zeros(nbytes + 3, dtype=torch.uint8, device="cuda")
    ops = [dist.P2POp(dist.isend, src, nxt), dist.P2POp(dist.irecv, out[3:], prv)]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    assert torch.equal(out[3:], _bytes(prv, nbytes, 0))
    assert not out[:3].any()


@dist_worker(backend="pyccl")
def _abort_releases_recv(rank: int, ws: int) -> None:
    if rank == 1:
        backend = dist.get_backend_impl()
        out = torch.empty(4096, dtype=torch.uint8, device="cuda")
        dist.irecv(out, 0)
        time.sleep(0.5)
        done = torch.cuda.Event()
        done.record(backend._stream)
        assert not done.query()
        backend.workspace().abort()
        done.synchronize()
    torch.cuda.synchronize()


@pytest.mark.parametrize("mode", MODES)
def test_send_recv(mode: str) -> None:
    ws = world_size()
    mp.spawn(_send_recv, args=(ws, store_path(), mode), nprocs=ws)


def test_send_completes_before_recv() -> None:
    ws = world_size()
    mp.spawn(_send_before_recv, args=(ws, store_path()), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
def test_batch_isend_irecv(mode: str) -> None:
    ws = world_size()
    mp.spawn(_batch, args=(ws, store_path(), mode), nprocs=ws)


def test_misaligned_tensors() -> None:
    ws = world_size()
    mp.spawn(_misaligned, args=(ws, store_path()), nprocs=ws)


def test_abort_releases_recv() -> None:
    ws = world_size()
    mp.spawn(_abort_releases_recv, args=(ws, store_path()), nprocs=ws)


def _expected_all_to_all(
    rank: int, ws: int, splits: list[list[int]], seed: int
) -> torch.Tensor:
    parts = []
    for src in range(ws):
        data = _bytes(src, sum(splits[src]), seed)
        start = sum(splits[src][:rank])
        parts.append(data[start : start + splits[src][rank]])
    return torch.cat(parts)


@dist_worker(backend="pyccl")
def _all_to_all_even(rank: int, ws: int, mode: str) -> None:
    splits = [20, _ll_bytes() // ws + 16, 2 * _M]
    ins = [torch.empty(ws * n, dtype=torch.uint8, device="cuda") for n in splits]
    outs = [torch.empty_like(t) for t in ins]

    def inputs(base: int) -> list[torch.Tensor]:
        return [_bytes(rank, ws * n, s) for s, n in enumerate(splits, base)]

    def ops(async_op: bool) -> list[dist.Work | None]:
        return [
            dist.all_to_all_single(out, inp, async_op=async_op)
            for inp, out in zip(ins, outs, strict=True)
        ]

    def check(base: int, results: list[torch.Tensor]) -> None:
        for s, (n, out) in enumerate(zip(splits, results, strict=True), base):
            assert torch.equal(out, _expected_all_to_all(rank, ws, [[n] * ws] * ws, s))

    for inp, source in zip(ins, inputs(0), strict=True):
        inp.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs)
    assert calls == ["p2p_all_to_all"] * len(splits)
    if graph is not None:
        bases = [len(splits) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], ins, outs)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


def _uneven_splits(ws: int, seed: int, top: int = 5 * SLOT_BYTES) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    sizes = torch.randint(0, top, (ws, ws), generator=g)
    sizes[0, 1 % ws] = 0
    return sizes.tolist()


@dist_worker(backend="pyccl")
def _all_to_all_uneven(rank: int, ws: int, mode: str) -> None:
    splits = [_uneven_splits(ws, seed) for seed in range(3)]
    recv = [[s[src][rank] for src in range(ws)] for s in splits]
    ins = [torch.empty(sum(s[rank]), dtype=torch.uint8, device="cuda") for s in splits]
    outs = [torch.empty(sum(r), dtype=torch.uint8, device="cuda") for r in recv]

    def inputs(base: int) -> list[torch.Tensor]:
        return [_bytes(rank, sum(s[rank]), i) for i, s in enumerate(splits, base)]

    def ops(async_op: bool) -> list[dist.Work | None]:
        return [
            dist.all_to_all_single(out, inp, r, s[rank], async_op=async_op)
            for s, r, inp, out in zip(splits, recv, ins, outs, strict=True)
        ]

    def check(base: int, results: list[torch.Tensor]) -> None:
        for i, (s, out) in enumerate(zip(splits, results, strict=True), base):
            assert torch.equal(out, _expected_all_to_all(rank, ws, s, i))

    for inp, source in zip(ins, inputs(0), strict=True):
        inp.copy_(source)
    with _kernel_calls() as calls:
        graph = run(mode, ops)
    check(0, outs)
    assert calls == ["p2p_messages"] * len(splits)
    if graph is not None:
        bases = [len(splits) * r for r in range(1, REPLAYS + 1)]
        results = replay(graph, [inputs(b) for b in bases], ins, outs)
        for base, result in zip(bases, results, strict=True):
            check(base, result)


@dist_worker(backend="pyccl")
def _all_to_all_list(rank: int, ws: int) -> None:
    splits = _uneven_splits(ws, 7)
    data = _bytes(rank, sum(splits[rank]), 7)
    inputs = list(data.split(splits[rank]))
    outputs = [
        torch.empty(splits[src][rank] + 1, dtype=torch.uint8, device="cuda")[1:]
        for src in range(ws)
    ]
    dist.all_to_all(outputs, inputs)
    assert torch.equal(torch.cat(outputs), _expected_all_to_all(rank, ws, splits, 7))


@pytest.mark.parametrize("mode", MODES)
def test_all_to_all_even(mode: str) -> None:
    ws = world_size()
    mp.spawn(_all_to_all_even, args=(ws, store_path(), mode), nprocs=ws)


@pytest.mark.parametrize("mode", MODES)
def test_all_to_all_uneven(mode: str) -> None:
    ws = world_size()
    mp.spawn(_all_to_all_uneven, args=(ws, store_path(), mode), nprocs=ws)


def test_all_to_all_list() -> None:
    ws = world_size()
    mp.spawn(_all_to_all_list, args=(ws, store_path()), nprocs=ws)


@dist_worker(backend="pyccl")
def _batch_few_blocks(rank: int, ws: int) -> None:
    p2p._sm_count = lambda device: 2
    nxt, prv = _ring(rank, ws)
    nbytes = 20 * _M + 3
    out = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    ops = [
        dist.P2POp(dist.isend, _bytes(rank, nbytes, 5), nxt),
        dist.P2POp(dist.irecv, out, prv),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    assert torch.equal(out, _bytes(prv, nbytes, 5))


def test_batch_with_few_blocks() -> None:
    ws = world_size()
    mp.spawn(_batch_few_blocks, args=(ws, store_path()), nprocs=ws)


@dist_worker(backend="pyccl")
def _batch_to_separate_ops(rank: int, ws: int, batched: int) -> None:
    if rank > 1:
        return
    if rank == batched:
        p2p._sm_count = lambda device: 2
    sizes = [5 * _M + 1, 20 * _M + 3]
    start, peer = (dist.isend, 1) if rank == 0 else (dist.irecv, 0)
    tensors = [_bytes(0, n, s) for s, n in enumerate(sizes)]
    if rank == 1:
        tensors = [torch.empty_like(t) for t in tensors]
    if rank == batched:
        works = dist.batch_isend_irecv([dist.P2POp(start, t, peer) for t in tensors])
    else:
        works = [start(t, peer) for t in tensors]
    for work in works:
        work.wait()
    torch.cuda.synchronize()
    if rank == 1:
        for s, (n, t) in enumerate(zip(sizes, tensors, strict=True)):
            assert torch.equal(t, _bytes(0, n, s))


@pytest.mark.parametrize("batched", [0, 1])
def test_batch_with_few_blocks_to_separate_ops(batched: int) -> None:
    ws = world_size()
    mp.spawn(_batch_to_separate_ops, args=(ws, store_path(), batched), nprocs=ws)


@dist_worker(backend="pyccl")
def _all_to_all_few_blocks(rank: int, ws: int) -> None:
    p2p._sm_count = lambda device: 2
    splits = _uneven_splits(ws, 13, 40 * SLOT_BYTES)
    recv = [splits[src][rank] for src in range(ws)]
    inp = _bytes(rank, sum(splits[rank]), 13)
    out = torch.empty(sum(recv), dtype=torch.uint8, device="cuda")
    dist.all_to_all_single(out, inp, recv, splits[rank])
    assert torch.equal(out, _expected_all_to_all(rank, ws, splits, 13))
    split = 3 * _M + 16
    even_in = _bytes(rank, ws * split, 14)
    even_out = torch.empty_like(even_in)
    dist.all_to_all_single(even_out, even_in)
    assert torch.equal(
        even_out, _expected_all_to_all(rank, ws, [[split] * ws] * ws, 14)
    )


def test_all_to_all_with_few_blocks() -> None:
    ws = world_size()
    mp.spawn(_all_to_all_few_blocks, args=(ws, store_path()), nprocs=ws)
