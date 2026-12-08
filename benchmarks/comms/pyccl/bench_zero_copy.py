# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import socket
import statistics
import sys
from contextlib import closing
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.comms.pyccl import Communicator


OPS = (
    "all_reduce",
    "reduce_scatter",
    "reduce",
    "all_gather",
    "all_to_all",
    "gather",
    "broadcast",
    "scatter",
)
SIZES_MIB = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)
_OFF = 1 << 62


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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


def _time_us(graph: torch.cuda.CUDAGraph, iters: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


class _Case:
    def __init__(self, comm: Communicator, name: str, nbytes: int) -> None:
        rank, w, dev = comm.rank, comm.world_size, comm.device
        dtype = torch.bfloat16
        big = nbytes // dtype.itemsize // w * w
        small = big // w
        self.name = name
        self.comm = comm
        inp_numel = small if name in ("all_gather", "gather") else big
        self.win = comm.window_empty(inp_numel, dtype)
        self.inp = self.win.tensor
        gen = torch.Generator(device=dev).manual_seed(rank)
        self.inp.copy_(torch.randn(inp_numel, device=dev, generator=gen))
        self.plain = self.inp.clone()
        out_numel = {
            "all_reduce": 0,
            "reduce": 0,
            "broadcast": 0,
            "reduce_scatter": small,
            "scatter": small,
            "all_gather": big,
            "gather": big,
            "all_to_all": big,
        }[name]
        self.out = torch.zeros(max(out_numel, 1), dtype=dtype, device=dev)[:out_numel]
        self.nccl_out = torch.zeros_like(self.out)

    def pyccl(self) -> None:
        c, name, x, out = self.comm, self.name, self.inp, self.out
        if name == "all_reduce":
            c.all_reduce(x)
        elif name == "reduce":
            c.reduce(x, 0)
        elif name == "broadcast":
            c.broadcast(x, 0)
        elif name == "reduce_scatter":
            c.reduce_scatter(out, x)
        elif name == "scatter":
            c.scatter(out, x, 0)
        elif name == "all_gather":
            c.all_gather(out, x)
        elif name == "gather":
            c.gather(out if c.rank == 0 else None, x, 0)
        else:
            c.all_to_all(out, x)

    def nccl(self) -> None:
        name, x, out, w = self.name, self.plain, self.nccl_out, self.comm.world_size
        root = self.comm.rank == 0
        if name == "all_reduce":
            dist.all_reduce(x)
        elif name == "reduce":
            dist.reduce(x, 0)
        elif name == "broadcast":
            dist.broadcast(x, 0)
        elif name == "reduce_scatter":
            dist.reduce_scatter_tensor(out, x)
        elif name == "scatter":
            dist.scatter(out, list(x.chunk(w)) if root else None, src=0)
        elif name == "all_gather":
            dist.all_gather_into_tensor(out, x)
        elif name == "gather":
            dist.gather(x, list(out.chunk(w)) if root else None, dst=0)
        else:
            dist.all_to_all_single(out, x)

    def result(self) -> torch.Tensor:
        return self.inp if self.out.numel() == 0 else self.out

    def check(self) -> None:
        start = self.inp.clone()
        self.comm._window_bytes[self.name] = 0
        self.pyccl()
        window = self.result().clone()
        self.inp.copy_(start)
        self.comm._window_bytes[self.name] = _OFF
        self.pyccl()
        same = torch.equal(window.view(torch.int16), self.result().view(torch.int16))
        self.inp.copy_(start)
        if not same:
            raise RuntimeError(
                f"{self.name}: the window path differs from the staged path"
            )


def _worker(rank: int, size: int, port: int, args: argparse.Namespace) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    store = dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=300)
    )
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("nccl", store),
        rank=rank,
        world_size=size,
        device_id=device,
    )
    comm = Communicator(dist.PrefixStore("pyccl", store), rank, size, device)
    if args.blocks:
        comm._window_blocks = args.blocks
    rows = []
    for name in args.ops:
        for mib in args.sizes:
            case = _Case(comm, name, mib << 20)
            case.check()
            graphs = []
            for threshold in (0, _OFF):
                comm._window_bytes[name] = threshold
                graphs.append(_graph(case.pyccl, args.iters))
            graphs.append(_graph(case.nccl, args.iters))
            times: list[list[float]] = [[], [], []]
            for _ in range(args.rounds):
                for k, graph in enumerate(graphs):
                    times[k].append(_time_us(graph, args.iters))
            rows.append((name, mib, [statistics.median(t) for t in times]))
            del graphs
            comm.deregister_window(case.win)
            del case
            torch.cuda.synchronize()
    if rank == 0:
        print(f"{'op':>15} {'MiB':>5} {'window':>8} {'staged':>8} {'nccl':>8}")
        for name, mib, (win, staged, nccl) in rows:
            print(f"{name:>15} {mib:>5} {win:>8.1f} {staged:>8.1f} {nccl:>8.1f}")
        sys.stdout.flush()
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="pyccl collectives with window inputs against the staged path "
        "and NCCL (CUDA graphs, bf16)"
    )
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS))
    parser.add_argument("--sizes", nargs="+", type=int, default=list(SIZES_MIB))
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--blocks", type=int, default=0)
    args = parser.parse_args()
    mp.spawn(
        _worker, args=(args.world_size, _free_port(), args), nprocs=args.world_size
    )


if __name__ == "__main__":
    main()
