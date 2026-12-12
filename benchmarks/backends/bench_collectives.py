# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import os
import tempfile
import time
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


if TYPE_CHECKING:
    from collections.abc import Callable


_BUS_FACTOR = {
    "all_reduce": lambda n: 2 * (n - 1) / n,
    "all_gather_into_tensor": lambda n: (n - 1) / n,
    "reduce_scatter_tensor": lambda n: (n - 1) / n,
}


_GRAPH_OPS = 20


def _sizes(lo: int, hi: int) -> list[int]:
    sizes, s = [], lo
    while s <= hi:
        sizes.append(s)
        s *= 4
    return sizes


def _op(name: str, nbytes: int, ws: int, symmetric: bool) -> Callable[[], object]:
    numel = max(nbytes // 4, ws)
    if symmetric:
        from torchpyimpl.distributed import symmetric_memory as symm_mem

        full = symm_mem.empty(numel, device="cuda").fill_(1)
        symm_mem.rendezvous(full, dist.group.WORLD)
    else:
        full = torch.ones(numel, device="cuda")
    shard = full[: full.numel() // ws].clone()
    if name == "all_reduce":
        return lambda: dist.all_reduce(full)
    if name == "all_gather_into_tensor":
        return lambda: dist.all_gather_into_tensor(full[: shard.numel() * ws], shard)
    return lambda: dist.reduce_scatter_tensor(shard, full[: shard.numel() * ws])


def _worker(
    rank: int, ws: int, store: str, backend: str, args: argparse.Namespace, out: dict
) -> None:
    os.environ["LOCAL_RANK"] = str(rank)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if backend in ("pynccl", "nvls"):
        from torchpyimpl.distributed.backends import register_backends

        register_backends()
    dist.init_process_group(
        backend,
        store=dist.FileStore(store, ws),
        rank=rank,
        world_size=ws,
        device_id=device,
    )
    if args.calibrate and backend == "nvls":
        from torchpyimpl.distributed.backends.nvls import calibrate

        if calibrate() is None and rank == 0:
            print("nvls: no multicast workspace, so no calibration")
    results = {}
    for name in args.ops:
        for nbytes in _sizes(args.min_bytes, args.max_bytes):
            run = _op(name, nbytes, ws, args.symmetric)
            iters = max(
                5, min(args.iters, int(args.iters * (1 << 20) / max(nbytes, 1 << 20)))
            )
            for _ in range(5):
                run()
            torch.cuda.synchronize()
            step, steps, graph = run, iters, None
            if args.graph:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(_GRAPH_OPS):
                        run()
                step, steps = graph.replay, max(1, iters // _GRAPH_OPS)
                iters = steps * _GRAPH_OPS
                step()
                torch.cuda.synchronize()
            dist.barrier()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t0 = time.perf_counter()
            start.record()
            for _ in range(steps):
                step()
            end.record()
            host = (time.perf_counter() - t0) / iters
            end.synchronize()
            gpu = start.elapsed_time(end) / 1e3 / iters
            results[(name, nbytes)] = (gpu, host)
            step = graph = None
    if rank == 0:
        out[backend] = results
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", nargs="+", default=["nccl", "pynccl"])
    parser.add_argument(
        "--ops", nargs="+", default=list(_BUS_FACTOR), choices=list(_BUS_FACTOR)
    )
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--min-bytes", type=int, default=1 << 10)
    parser.add_argument("--max-bytes", type=int, default=1 << 28)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--graph", action="store_true", help="time CUDA-graph replays")
    parser.add_argument(
        "--symmetric", action="store_true", help="buffers in symmetric memory"
    )
    parser.add_argument("--calibrate", action="store_true", help="calibrate nvls first")
    args = parser.parse_args()
    ws = args.world_size

    with mp.Manager() as manager:
        out = manager.dict()
        for backend in args.backends:
            with tempfile.TemporaryDirectory() as d:
                mp.spawn(
                    _worker,
                    args=(ws, os.path.join(d, "store"), backend, args, out),
                    nprocs=ws,
                )
        results = dict(out)

    for name in args.ops:
        factor = _BUS_FACTOR[name](ws)
        print(f"\n{name}, {ws} ranks: time/op us (host/op us) busbw GB/s")
        print(f"{'bytes':>12}" + "".join(f"{b:>34}" for b in args.backends))
        for nbytes in _sizes(args.min_bytes, args.max_bytes):
            row = f"{nbytes:>12}"
            for b in args.backends:
                gpu, host = results[b][(name, nbytes)]
                row += f"{gpu * 1e6:>12.1f} ({host * 1e6:>7.1f}) {nbytes * factor / gpu / 1e9:>9.1f}"
            print(row)


if __name__ == "__main__":
    main()
