# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist

from torchpyimpl.distributed.backends.pyccl import PyCCLOptions
from torchpyimpl.distributed.symmetric_memory import NetSpec


_GRAPH_OPS = 10


def _time(group: dist.ProcessGroup, t: torch.Tensor, iters: int) -> float:
    for _ in range(3):
        dist.all_reduce(t, group=group)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(_GRAPH_OPS):
            dist.all_reduce(t, group=group)
    graph.replay()
    torch.cuda.synchronize()
    steps = max(1, iters // _GRAPH_OPS)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(steps):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / 1e3 / (steps * _GRAPH_OPS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    parser.add_argument("--min-bytes", type=int, default=64 << 10)
    parser.add_argument("--max-bytes", type=int, default=256 << 20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--queues", type=int, default=1)
    args = parser.parse_args()
    os.environ.setdefault("NCCL_GRAPH_MIXING_SUPPORT", "0")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "1")
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    ws = dist.get_world_size()
    nccl = dist.group.WORLD
    net = NetSpec(
        queues=args.queues, traffic_class=args.traffic_class, gid_index=args.gid_index
    )
    pyccl = dist.new_group(
        list(range(ws)), backend="pyccl", pg_options=PyCCLOptions(net=net)
    )
    if nccl is None or pyccl is None:
        raise RuntimeError("the benchmark needs the default group and a pyccl group")
    dtype = getattr(torch, args.dtype)
    factor = 2 * (ws - 1) / ws
    if dist.get_rank() == 0:
        print(f"all_reduce {args.dtype}, {ws} ranks, graph replays: us, busbw GB/s")
        print(
            "NCCL_GRAPH_MIXING_SUPPORT="
            f"{os.environ['NCCL_GRAPH_MIXING_SUPPORT']}, "
            f"NCCL_NVLS_ENABLE={os.environ['NCCL_NVLS_ENABLE']}"
        )
        print(f"{'bytes':>12}{'nccl':>22}{'pyccl':>22}")
    nbytes = args.min_bytes
    while nbytes <= args.max_bytes:
        t = torch.ones(nbytes // dtype.itemsize, dtype=dtype, device=device)
        iters = max(10, min(args.iters, args.iters * (8 << 20) // nbytes))
        row = f"{nbytes:>12}"
        for group in (nccl, pyccl):
            sec = _time(group, t, iters)
            row += f"{sec * 1e6:>12.1f} {nbytes * factor / sec / 1e9:>9.1f}"
        if dist.get_rank() == 0:
            print(row, flush=True)
        nbytes *= 4
    dist.destroy_process_group(pyccl)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
