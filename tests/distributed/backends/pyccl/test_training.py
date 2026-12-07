# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import _backend_world as _world
import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]


def _model(device: torch.device) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(64, 256),
        nn.GELU(),
        nn.Linear(256, 256),
        nn.GELU(),
        nn.Linear(256, 32),
    ).to(device)


def _train(
    models: list[nn.Module], rank: int, size: int, device: torch.device, steps: int
) -> None:
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m in models]
    for step in range(steps):
        gen = torch.Generator(device=device).manual_seed(1000 * step + rank)
        x = torch.randn(32, 64, device=device, generator=gen)
        y = torch.randn(32, 32, device=device, generator=gen)
        for model, opt in zip(models, opts):
            opt.zero_grad()
            F.mse_loss(model(x), y).backward()
            opt.step()


def _full(p: torch.Tensor) -> torch.Tensor:
    return p.full_tensor() if isinstance(p, DTensor) else p


def _assert_trained_and_equal(
    base: nn.Module,
    ours: Iterator[tuple[str, torch.Tensor]],
    ref: Iterator[torch.Tensor],
) -> None:
    for (name, a), b, start in zip(ours, ref, base.parameters()):
        a, b = _full(a), _full(b)
        assert not torch.equal(a, start), f"{name} did not change"
        assert torch.equal(a, b), name


@_world.pyccl_worker
def _ddp_worker(rank: int, size: int) -> None:
    device = torch.device("cuda", rank)
    nccl = dist.new_group(backend="nccl")
    base = _model(device)
    ours = DistributedDataParallel(copy.deepcopy(base), device_ids=[rank])
    ref = DistributedDataParallel(
        copy.deepcopy(base), device_ids=[rank], process_group=nccl
    )
    _train([ours, ref], rank, size, device, steps=8)
    _assert_trained_and_equal(
        base, ours.module.named_parameters(), ref.module.parameters()
    )


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_ddp_training_matches_nccl_bit_for_bit(nodes: int) -> None:
    _world.spawn(_ddp_worker, nodes=nodes)


@_world.pyccl_worker
def _fsdp_worker(rank: int, size: int) -> None:
    device = torch.device("cuda", rank)
    nccl = dist.new_group(backend="nccl")
    base = _model(device)
    ours, ref = copy.deepcopy(base), copy.deepcopy(base)
    pyccl_mesh = DeviceMesh.from_group(dist.group.WORLD, "cuda")
    nccl_mesh = DeviceMesh.from_group(nccl, "cuda")
    for model, mesh in ((ours, pyccl_mesh), (ref, nccl_mesh)):
        for layer in model:
            if isinstance(layer, nn.Linear):
                fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
    _train([ours, ref], rank, size, device, steps=8)
    _assert_trained_and_equal(base, ours.named_parameters(), ref.parameters())


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_fsdp2_training_matches_nccl_bit_for_bit(nodes: int) -> None:
    _world.spawn(_fsdp_worker, nodes=nodes)
