# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import socket
from contextlib import closing
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.comms.pyccl import Communicator
from torchpyimpl.distributed.comms.pyccl._communicator import DEFAULT_SCRATCH_BYTES


OPS: tuple[str, ...] = ("all_reduce", "all_gather", "reduce_scatter", "sendrecv")


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _graph_us(op: Callable[[], None], iters: int) -> float:
    op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            op()
    graph.replay()
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _op(name: str, comm: Communicator, nbytes: int) -> Callable[[], None]:
    w, peer = comm.world_size, (comm.rank + 1) % comm.world_size
    n = nbytes // 2
    x = torch.zeros(n, dtype=torch.bfloat16, device=comm.device)
    out = torch.empty_like(x)
    if name == "all_reduce":
        return lambda: comm.all_reduce(x)
    if name == "all_gather":
        return lambda: comm.all_gather(out, x[: n // w])
    if name == "reduce_scatter":
        return lambda: comm.reduce_scatter(out[: n // w], x)
    return lambda: comm.batch_p2p([(x, peer)], [(out, peer)])


def _worker(rank: int, size: int, port: int, args: argparse.Namespace) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    store = dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=120)
    )
    dist.init_process_group(
        "gloo", store=dist.PrefixStore("gloo", store), rank=rank, world_size=size
    )
    root = Communicator(
        dist.PrefixStore("pyccl", store),
        rank,
        size,
        device,
        scratch_bytes=args.scratch_bytes,
    )
    own = root.split(0)
    shared = root.split(0, share=True)
    if own is None or shared is None:
        raise RuntimeError("split with a color must give a communicator")
    rows = []
    for name in args.ops:
        nbytes = args.min_bytes
        while nbytes <= args.max_bytes:
            best = [float("inf"), float("inf")]
            ops = (_op(name, own, nbytes), _op(name, shared, nbytes))
            for _ in range(args.rounds):
                for i, op in enumerate(ops):
                    best[i] = min(best[i], _graph_us(op, args.iters))
            rows.append((name, nbytes, *best))
            nbytes *= 4
    if rank == 0:
        print(
            f"buffer bytes: own child {own._buffer.numel()}, "
            f"shared child {shared._buffer.numel()}"
        )
        print(f"{'op':>15} {'bytes':>11} {'own us':>9} {'shared us':>9} {'diff us':>8}")
        for name, nbytes, a, b in rows:
            print(f"{name:>15} {nbytes:>11} {a:>9.1f} {b:>9.1f} {b - a:>8.1f}")
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="pyccl: time a shared child against a child with its own buffers"
    )
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--ops", nargs="*", choices=OPS, default=list(OPS))
    parser.add_argument("--min-bytes", type=int, default=4 << 10)
    parser.add_argument("--max-bytes", type=int, default=256 << 20)
    parser.add_argument("--scratch-bytes", type=int, default=DEFAULT_SCRATCH_BYTES)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    mp.spawn(
        _worker, args=(args.world_size, _free_port(), args), nprocs=args.world_size
    )


if __name__ == "__main__":
    main()
