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


def _sizes(lo: int, hi: int) -> list[int]:
    sizes, s = [], lo
    while s <= hi:
        sizes.append(s)
        s *= 4
    return sizes


def _op(name: str, nbytes: int, ws: int) -> Callable[[], object]:
    full = torch.ones(max(nbytes // 4, ws), device="cuda")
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
    if backend == "pynccl":
        from torchpyimpl.distributed.backends import register_backends

        register_backends()
    dist.init_process_group(
        backend,
        store=dist.FileStore(store, ws),
        rank=rank,
        world_size=ws,
        device_id=device,
    )
    results = {}
    for name in args.ops:
        for nbytes in _sizes(args.min_bytes, args.max_bytes):
            run = _op(name, nbytes, ws)
            iters = max(
                5, min(args.iters, int(args.iters * (1 << 20) / max(nbytes, 1 << 20)))
            )
            for _ in range(5):
                run()
            torch.cuda.synchronize()
            dist.barrier()
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            t0 = time.perf_counter()
            start.record()
            for _ in range(iters):
                run()
            end.record()
            host = (time.perf_counter() - t0) / iters
            end.synchronize()
            gpu = start.elapsed_time(end) / 1e3 / iters
            results[(name, nbytes)] = (gpu, host)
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
