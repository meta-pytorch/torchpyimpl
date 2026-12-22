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

from torchpyimpl.distributed.backends.pyccl import _hybrid
from torchpyimpl.distributed.backends.pyccl._options import PyCCLOptions
from torchpyimpl.distributed.symmetric_memory._net import NetSpec


def _input(
    rank: int, numel: int, dtype: torch.dtype, seed: int, exact: bool = False
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1000 * seed + rank)
    if exact or not dtype.is_floating_point:
        values = torch.randint(-8, 9, (numel,), generator=gen)
        return (values if not dtype.is_floating_point else values * 0.25).to(dtype)
    return torch.randn(numel, generator=gen).to(dtype)


def _oracle(
    ws: int, local: int, numel: int, dtype: torch.dtype, seed: int, exact: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    acc_type = torch.float32 if dtype in (torch.bfloat16, torch.float16) else dtype
    total = None
    magnitude = torch.zeros(numel, dtype=torch.float64)
    for node in range(ws // local):
        part = None
        for r in range(node * local, (node + 1) * local):
            x = _input(r, numel, dtype, seed, exact)
            magnitude += x.double().abs()
            part = x.to(acc_type) if part is None else part + x.to(acc_type)
        assert part is not None
        part = part.to(dtype).to(acc_type)
        total = part if total is None else total + part
    assert total is not None
    return total.to(dtype), magnitude


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    net = NetSpec(traffic_class=args.traffic_class, gid_index=args.gid_index)
    dist.init_process_group("pyccl", device_id=device, pg_options=PyCCLOptions(net=net))
    rank, ws = dist.get_rank(), dist.get_world_size()
    side = dist.new_group(backend="gloo")
    backend = dist.group.WORLD._get_backend(device)  # type: ignore[union-attr]
    ll_bytes = backend._hybrid.node_ll_bytes()
    chunk = backend._hybrid.chunks()
    cases, bad, sums = 0, [], []
    for dtype, exact in [
        (torch.float32, False),
        (torch.bfloat16, True),
        (torch.float16, True),
        (torch.bfloat16, False),
        (torch.float16, False),
        (torch.int32, False),
    ]:
        unit = 16 * local // dtype.itemsize
        shard = _hybrid.SHARD_BYTES // dtype.itemsize
        sizes = [
            unit,
            64 * unit,
            (1 << 20) // dtype.itemsize,
            local * shard,
            5 * local * shard // 2 + unit,
            9 * local * shard + unit,
        ]
        for mode in ("eager", "graph"):
            ts = [torch.empty(n, dtype=dtype, device=device) for n in sizes]
            for seed, t in enumerate(ts):
                t.copy_(_input(rank, t.numel(), dtype, seed, exact))
            if mode == "graph":
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for t in ts:
                        dist.all_reduce(t)
                for seed, t in enumerate(ts):
                    t.copy_(_input(rank, t.numel(), dtype, seed, exact))
                graph.replay()
            else:
                for t in ts:
                    dist.all_reduce(t)
            torch.cuda.synchronize()
            for seed, t in enumerate(ts):
                want, magnitude = _oracle(ws, local, t.numel(), dtype, seed, exact)
                got = t.cpu()
                sums.append(int(got.view(torch.uint8).sum()))
                cases += 1
                switch = min(t.nbytes, chunk) > ll_bytes
                if not exact and switch and dtype in (torch.bfloat16, torch.float16):
                    bound = 2 * torch.finfo(dtype).eps * magnitude
                    err = (got.double() - want.double()).abs()
                    if bool((err > bound).any()):
                        wrong = int((err > bound).sum())
                        bad.append(f"{dtype} {mode} {t.numel()}: {wrong} out of bound")
                elif not torch.equal(got, want):
                    wrong = int((got != want).sum())
                    bad.append(
                        f"{dtype} {mode} {t.numel()} exact={exact}: {wrong} wrong"
                    )
    everyone: list[object] = [None] * ws
    dist.all_gather_object(everyone, sums, group=side)
    same = all(s == everyone[0] for s in everyone)
    dist.barrier()
    print(
        f"rank {rank}: {cases - len(bad)} of {cases} cases pass {bad}, "
        f"same bits on all ranks: {same}, part {chunk} B, LL slot {ll_bytes} B"
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
