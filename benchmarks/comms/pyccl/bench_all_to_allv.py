# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import gc
import os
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

from torchpyimpl.distributed.comms.pyccl import Communicator
from torchpyimpl.distributed.comms.pyccl._communicator import DEFAULT_SCRATCH_BYTES
from torchpyimpl.distributed.comms.pyccl.algorithms import all_to_allv


_HIDDEN = 2048
_HOT = 0.75


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def splits(pattern: str, rows: int, size: int) -> list[list[int]]:
    if pattern == "uniform":
        weights = [1.0 / size] * size
    else:
        rest = (1.0 - _HOT) / max(1, size - 1)
        weights = [_HOT] + [rest] * (size - 1)
    matrix = []
    for _ in range(size):
        row = [int(rows * w) for w in weights]
        row[-1] += rows - sum(row)
        matrix.append(row)
    return matrix


def _graph(op: Callable[[], None], iters: int) -> torch.cuda.CUDAGraph:
    op()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            op()
    graph.replay()
    torch.cuda.synchronize()
    return graph


def _replay_us(graph: torch.cuda.CUDAGraph, iters: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _eager_us(op: Callable[[], None], iters: int) -> float:
    for _ in range(3):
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


def _worker(rank: int, size: int, port: int, args: argparse.Namespace) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    all_to_allv.MAX_PAIR_BLOCKS = args.max_pair_blocks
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
    rows_out = []
    nbytes = args.min_bytes
    while nbytes <= args.max_bytes:
        rows = nbytes // (_HIDDEN * 2)
        for pattern in args.patterns:
            matrix = splits(pattern, rows, size)
            send = matrix[rank]
            recv = [matrix[p][rank] for p in range(size)]
            gen = torch.Generator().manual_seed(rank)
            x = torch.randn(rows, _HIDDEN, generator=gen).to(device, torch.bfloat16)
            out = torch.zeros(sum(recv), _HIDDEN, dtype=torch.bfloat16, device=device)
            want = torch.empty_like(out)
            dist.all_to_all_single(want, x, recv, send)
            comm.all_to_allv(out.view(-1), x.view(-1), _elems(recv), _elems(send))
            torch.cuda.synchronize()
            if not torch.equal(out.view(torch.int16), want.view(torch.int16)):
                raise RuntimeError(f"pyccl all_to_allv differs from NCCL at {nbytes}")
            ins = list(x.split(send))
            outs = list(out.split(recv))
            peers = [p for p in range(size) if p != rank]

            def ours() -> None:
                comm.all_to_allv(out.view(-1), x.view(-1), _elems(recv), _elems(send))

            def rounds() -> None:
                comm.batch_p2p(
                    [(ins[p].view(-1), p) for p in peers if send[p]],
                    [(outs[p].view(-1), p) for p in peers if recv[p]],
                )
                outs[rank].copy_(ins[rank])

            def nccl() -> None:
                dist.all_to_all_single(out, x, recv, send)

            ops = {"pyccl": ours, "batch_p2p": rounds, "nccl": nccl}
            times: dict[str, list[float]] = {name: [] for name in ops}
            if args.graph:
                graphs = {name: _graph(op, args.iters) for name, op in ops.items()}
                for _ in range(args.rounds):
                    for name in ops:
                        times[name].append(_replay_us(graphs[name], args.iters))
                graphs.clear()
            else:
                for _ in range(args.rounds):
                    for name, op in ops.items():
                        times[name].append(_eager_us(op, args.iters))
            rows_out.append(
                (nbytes, pattern, [statistics.median(times[n]) for n in ops])
            )
        nbytes *= args.step
    torch.cuda.synchronize()
    gc.collect()
    if rank == 0:
        mode = "graph" if args.graph else "eager"
        print(f"{'bytes':>10} {'pattern':>8} {'pyccl':>9} {'batch_p2p':>9} {'nccl':>9}")
        for nbytes, pattern, (a, b, c) in rows_out:
            print(f"{nbytes:>10} {pattern:>8} {a:>9.1f} {b:>9.1f} {c:>9.1f}")
        print(f"median of {args.rounds} rounds, {mode}, time in us", flush=True)
    os._exit(0)


def _elems(rows: list[int]) -> list[int]:
    return [r * _HIDDEN for r in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description="pyccl all_to_allv against NCCL")
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--min-bytes", type=int, default=1 << 20)
    parser.add_argument("--max-bytes", type=int, default=256 << 20)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--scratch-bytes", type=int, default=DEFAULT_SCRATCH_BYTES)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument(
        "--max-pair-blocks", type=int, default=all_to_allv.MAX_PAIR_BLOCKS
    )
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=["uniform", "skewed"],
        choices=["uniform", "skewed"],
    )
    args = parser.parse_args()
    mp.spawn(
        _worker, args=(args.world_size, _free_port(), args), nprocs=args.world_size
    )


if __name__ == "__main__":
    main()
