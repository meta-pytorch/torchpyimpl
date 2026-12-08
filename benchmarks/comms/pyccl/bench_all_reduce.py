# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import functools
import socket
import statistics
from contextlib import closing
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.comms.pyccl import Communicator, testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import (
    ALGORITHMS,
    DEFAULT_SCRATCH_BYTES,
)


_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _eager_us(op: Callable[[], None], iters: int, warmup: int) -> float:
    for _ in range(warmup):
        op()
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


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


def _check(
    comm: Communicator, rank: int, size: int, n: int, dtype: torch.dtype
) -> None:
    inputs = T.make_inputs(T.Pattern.NORMAL, size, n, dtype, seed=n)
    x = inputs[rank].cuda()
    comm.all_reduce(x)
    mismatch = T.first_bitwise_mismatch(x, T.contract(inputs))
    if mismatch is not None:
        raise RuntimeError(f"pyccl result differs from the contract at {mismatch}")


def _worker(rank: int, size: int, port: int, args: argparse.Namespace) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    store = dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=120)
    )
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("nccl", store),
        rank=rank,
        world_size=size,
        device_id=device,
    )
    comm = Communicator(
        dist.PrefixStore("pyccl", store),
        rank,
        size,
        device,
        scratch_bytes=args.scratch_bytes,
    )
    comm._algorithm = None if args.algorithm == "auto" else args.algorithm
    if args.two_shot_blocks:
        comm._two_shot_blocks = args.two_shot_blocks
    dtype = _DTYPES[args.dtype]
    if args.ab:
        _ab(comm, rank, size, args, dtype)
        dist.destroy_process_group()
        return
    rows = []
    nbytes = args.min_bytes
    while nbytes <= args.max_bytes:
        n = nbytes // dtype.itemsize
        _check(comm, rank, size, n, dtype)
        x = torch.zeros(n, dtype=dtype, device=device)
        ours = lambda: comm.all_reduce(x)  # noqa: E731
        nccl = lambda: dist.all_reduce(x)  # noqa: E731
        row = [
            _eager_us(ours, args.iters, args.warmup),
            _eager_us(nccl, args.iters, args.warmup),
        ]
        if args.graph:
            row += [_graph_us(ours, args.iters), _graph_us(nccl, args.iters)]
        rows.append((nbytes, row))
        nbytes *= 2
    if rank == 0:
        _print(rows, size, args.graph)
    dist.destroy_process_group()


def _ab(
    comm: Communicator,
    rank: int,
    size: int,
    args: argparse.Namespace,
    dtype: torch.dtype,
) -> None:
    algorithms = [None if a == "auto" else a for a in args.ab.split(",")]
    if rank == 0:
        print(f"{'bytes':>10} " + " ".join(f"{a or 'auto':>12}" for a in algorithms))
    for mib in args.sizes:
        nbytes = int(mib * (1 << 20))
        n = nbytes // dtype.itemsize
        for algorithm in algorithms:
            comm._algorithm = algorithm
            _check(comm, rank, size, n, dtype)
        op = functools.partial(
            comm.all_reduce, torch.zeros(n, dtype=dtype, device=comm.device)
        )
        times: list[list[float]] = [[] for _ in algorithms]
        for _ in range(args.rounds):
            for i, algorithm in enumerate(algorithms):
                comm._algorithm = algorithm
                times[i].append(_graph_us(op, args.iters))
        if rank == 0:
            print(
                f"{nbytes:>10} "
                + " ".join(f"{statistics.median(t):>12.2f}" for t in times)
            )


def _busbw(nbytes: int, us: float, size: int) -> float:
    return nbytes / us / 1e3 * 2 * (size - 1) / size


def _print(rows: list[tuple[int, list[float]]], size: int, graph: bool) -> None:
    head = f"{'bytes':>10} {'pyccl us':>9} {'nccl us':>9}"
    if graph:
        head += f" {'pyccl graph':>11} {'nccl graph':>10}"
    head += f" {'pyccl GB/s':>10} {'nccl GB/s':>9}"
    print(head)
    for nbytes, row in rows:
        best_ours = min(row[0::2])
        best_nccl = min(row[1::2])
        line = f"{nbytes:>10} {row[0]:>9.2f} {row[1]:>9.2f}"
        if graph:
            line += f" {row[2]:>11.2f} {row[3]:>10.2f}"
        line += (
            f" {_busbw(nbytes, best_ours, size):>10.1f}"
            f" {_busbw(nbytes, best_nccl, size):>9.1f}"
        )
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="pyccl all_reduce against NCCL")
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--dtype", choices=list(_DTYPES), default="bf16")
    parser.add_argument("--min-bytes", type=int, default=1 << 10)
    parser.add_argument("--max-bytes", type=int, default=64 << 20)
    parser.add_argument("--scratch-bytes", type=int, default=DEFAULT_SCRATCH_BYTES)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--two-shot-blocks", type=int, default=0)
    parser.add_argument("--algorithm", choices=["auto", *ALGORITHMS], default="auto")
    parser.add_argument("--ab", default="")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--sizes", type=float, nargs="+", default=[8, 16, 32, 64, 128, 256]
    )
    args = parser.parse_args()
    mp.spawn(
        _worker, args=(args.world_size, _free_port(), args), nprocs=args.world_size
    )


if __name__ == "__main__":
    main()
