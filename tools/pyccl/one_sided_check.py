# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import os
import sys
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

    from torchpyimpl.distributed.comms.pyccl._one_sided import Window

import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_LINK_BYTES,
    DEFAULT_LINK_QPS,
    MultiNodeCommunicator,
)


SIZES: tuple[int, ...] = (1, 7, 4096, 65537, 1 << 20, 9 << 20, 64 << 20)
BENCH_SIZES: tuple[int, ...] = (8, 4096, 1 << 20, 16 << 20, 256 << 20)
IN_FLIGHT: int = 32
SIGNALS_IN_FLIGHT: int = 4
CHUNK: int = 4096
GRAPH_REPLAYS: int = 5


def pattern(src: int, n: int, salt: int) -> torch.Tensor:
    return ((torch.arange(n, dtype=torch.int64) * 31 + src * 7 + salt) % 251).to(
        torch.uint8
    )


class Check:
    def __init__(self, comm: MultiNodeCommunicator, src: Window, dst: Window) -> None:
        self.comm = comm
        self.src = src
        self.dst = dst
        self.slot = dst.nbytes // comm.world_size
        self.cases = 0
        self.failures = 0

    def expect(self, name: str, source: int, n: int, salt: int, at: int) -> None:
        torch.cuda.synchronize()
        got = self.dst.tensor.view(torch.uint8)[at : at + n].cpu()
        self.cases += 1
        if not torch.equal(got, pattern(source, n, salt)):
            self.failures += 1
            print(
                f"rank {self.comm.rank}: {name}: wrong data from {source}", flush=True
            )

    def round(
        self, name: str, n: int, salt: int, peers: list[int], sources: list[int]
    ) -> None:
        c = self.comm
        src = self.src.tensor.view(torch.uint8)[:n]
        src.copy_(pattern(c.rank, n, salt))
        for p in peers:
            c.put_signal(src, p, self.dst, c.rank * self.slot, signal=0)
        c.wait_signal([(q, 0, 1) for q in sources])
        for q in sources:
            self.expect(f"{name}/{n}", q, n, salt, q * self.slot)
        c.barrier()


def puts(k: Check, sizes: list[int]) -> None:
    c = k.comm
    w, r = c.world_size, c.rank
    others = [p for p in range(w) if p != r]
    for salt, n in enumerate(sizes):
        k.round("ring", n, salt, [(r + 1) % w], [(r - 1) % w])
        k.round("all pairs", n, salt + 100, others, others)


def in_flight(k: Check) -> None:
    c = k.comm
    w, r = c.world_size, c.rank
    nxt, prev = (r + 1) % w, (r - 1) % w
    src = k.src.tensor.view(torch.uint8)
    src[: IN_FLIGHT * CHUNK].copy_(pattern(r, IN_FLIGHT * CHUNK, 7))
    for i in range(IN_FLIGHT):
        c.put_signal(
            src[i * CHUNK : (i + 1) * CHUNK],
            nxt,
            k.dst,
            r * k.slot + i * CHUNK,
            signal=i % SIGNALS_IN_FLIGHT,
        )
    per = IN_FLIGHT // SIGNALS_IN_FLIGHT
    c.wait_signal([(prev, s, per) for s in range(SIGNALS_IN_FLIGHT)])
    k.expect("in flight", prev, IN_FLIGHT * CHUNK, 7, prev * k.slot)
    for p in range(w):
        if p != r:
            c.signal(p, SIGNALS_IN_FLIGHT + 1)
    c.wait_signal([(p, SIGNALS_IN_FLIGHT + 1, 1) for p in range(w) if p != r])
    k.cases += 1
    c.barrier()


def graph(k: Check) -> None:
    c = k.comm
    w, r = c.world_size, c.rank
    n = 1 << 20
    nxt, prev = (r + 1) % w, (r - 1) % w
    src = k.src.tensor.view(torch.uint8)[:n]

    def body() -> None:
        c.put_signal(src, nxt, k.dst, r * k.slot, signal=2)
        c.wait_signal([(prev, 2, 1)])

    src.copy_(pattern(r, n, 50))
    body()
    k.expect("graph warmup", prev, n, 50, prev * k.slot)
    c.barrier()
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        body()
    torch.cuda.current_stream().wait_stream(stream)
    for it in range(GRAPH_REPLAYS):
        src.copy_(pattern(r, n, 60 + it))
        g.replay()
        k.expect(f"graph replay {it}", prev, n, 60 + it, prev * k.slot)
        c.barrier()


def _timed(fn: Callable[[], None], iters: int) -> float:
    g = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(g, stream=stream):
        for _ in range(iters):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    g.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _pair(k: Check, peer: int, n: int) -> tuple[Callable[[], None], ...]:
    c = k.comm
    src = k.src.tensor.view(torch.uint8)[:n]
    ack = k.src.tensor.view(torch.uint8)[:8]
    if c.rank == 0:

        def ping() -> None:
            c.put_signal(src, peer, k.dst, 0, signal=3)
            c.wait_signal([(peer, 3, 1)])

        def send() -> None:
            c.send(src, peer)
            c.recv(ack, peer)

        return ping, send

    def pong() -> None:
        c.wait_signal([(0, 3, 1)])
        c.put_signal(ack, 0, k.dst, 0, signal=3)

    def reply() -> None:
        c.recv(src, 0)
        c.send(ack, 0)

    return pong, reply


def bench(k: Check, peer: int, kind: str) -> None:
    c = k.comm
    rows = []
    for n in BENCH_SIZES:
        iters = 50 if n <= 1 << 20 else 10
        if c.rank in (0, peer):
            put, send = _pair(k, peer, n)
            put()
            send()
            torch.cuda.synchronize()
            rows.append((n, _timed(put, iters), _timed(send, iters)))
        c.barrier()
        torch.cuda.synchronize()
    if c.rank == 0:
        print(f"{kind} peer {peer}: bytes, put_signal+ack us, send+ack us, put GB/s")
        for n, put_us, send_us in rows:
            print(f"  {n:>10} {put_us:>9.1f} {send_us:>9.1f} {n / put_us / 1e3:>8.2f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--link-qps", type=int, default=DEFAULT_LINK_QPS)
    parser.add_argument("--link-bytes", type=int, default=DEFAULT_LINK_BYTES)
    parser.add_argument(
        "--share", action="store_true", help="check a shared child of the world"
    )
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]) + 1,
        world_size,
        is_master=rank == 0,
        timeout=timedelta(seconds=300),
    )
    world = MultiNodeCommunicator(
        store,
        rank,
        world_size,
        local_rank,
        timeout=timedelta(seconds=60),
        link_qps=args.link_qps,
        link_bytes=args.link_bytes,
    )
    comm = world.split(0, key=rank, share=True) if args.share else world
    if comm is None:
        raise RuntimeError("split with a color must give a communicator")
    if rank == 0:
        plan = comm.link_plan() if comm.nodes > 1 else None
        print(f"{comm}; nodes {comm.topology.nodes}; {plan}", flush=True)
    slot = max(*args.sizes, BENCH_SIZES[-1] if args.bench else 0)
    src = comm.window_empty(slot, torch.uint8)
    dst = comm.window_empty(world_size * slot, torch.uint8)
    k = Check(comm, src, dst)
    puts(k, args.sizes)
    in_flight(k)
    graph(k)
    if args.bench:
        home = next(n for n in comm.topology.nodes if 0 in n)
        if len(home) > 1:
            bench(k, home[1], "local")
        remote = [p for p in range(world_size) if p not in home]
        if remote:
            bench(k, remote[0], "network")
    comm.barrier()
    torch.cuda.synchronize()
    store.set(f"failures/{rank}", str(k.failures))
    total = sum(int(store.get(f"failures/{r}")) for r in range(world_size))
    if rank == 0:
        print(f"{k.cases} cases per rank, {total} failures on all ranks", flush=True)
    comm.close()
    world.close()
    store.set(f"exit/{rank}", "1")
    if rank == 0:
        store.wait([f"exit/{r}" for r in range(world_size)])
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
