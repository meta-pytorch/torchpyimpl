# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import hashlib
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from torchpyimpl.distributed.backends.pyccl import register


STEPS: int = 8


def model(device: torch.device) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(256, 1024),
        nn.GELU(),
        nn.Linear(1024, 1024),
        nn.GELU(),
        nn.Linear(1024, 64),
    ).to(device)


def train(models: list[nn.Module], rank: int, device: torch.device) -> None:
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3) for m in models]
    for step in range(STEPS):
        gen = torch.Generator(device=device).manual_seed(1000 * step + rank)
        x = torch.randn(64, 256, device=device, generator=gen)
        y = torch.randn(64, 64, device=device, generator=gen)
        for m, opt in zip(models, opts):
            opt.zero_grad()
            F.mse_loss(m(x), y).backward()
            opt.step()


def full(p: torch.Tensor) -> torch.Tensor:
    return p.full_tensor() if isinstance(p, DTensor) else p


def compare(name: str, ours: nn.Module, ref: nn.Module, base: nn.Module) -> bool:
    rank = dist.get_rank()
    worst = 0.0
    digest = hashlib.sha256()
    ok = True
    for a, b, start in zip(ours.parameters(), ref.parameters(), base.parameters()):
        a, b = full(a).detach(), full(b).detach()
        ok &= not torch.equal(a, start)
        worst = max(worst, (a.float() - b.float()).abs().max().item())
        digest.update(a.cpu().numpy().tobytes())
    digests = [None] * dist.get_world_size()
    dist.all_gather_object(digests, digest.hexdigest())
    same = len(set(digests)) == 1
    if rank == 0:
        print(
            f"{name}: max |pyccl - nccl| = {worst:.3g}, "
            f"parameters equal on all ranks: {same}, trained: {ok}",
            flush=True,
        )
    return ok and same


def main() -> int:
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    register()
    dist.init_process_group("pyccl", device_id=device)
    rank = dist.get_rank()
    nccl = dist.new_group(backend="nccl")
    base = model(device)

    ours = DistributedDataParallel(copy.deepcopy(base), device_ids=[local_rank])
    ref = DistributedDataParallel(
        copy.deepcopy(base), device_ids=[local_rank], process_group=nccl
    )
    train([ours, ref], rank, device)
    good = compare("DDP", ours.module, ref.module, base)

    ours, ref = copy.deepcopy(base), copy.deepcopy(base)
    meshes = (
        DeviceMesh.from_group(dist.group.WORLD, "cuda"),
        DeviceMesh.from_group(nccl, "cuda"),
    )
    for m, mesh in zip((ours, ref), meshes):
        for layer in m:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh)
        fully_shard(m, mesh=mesh)
    train([ours, ref], rank, device)
    good &= compare("FSDP2", ours, ref, base)
    dist.destroy_process_group()
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
