# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.nvls.test_allreduce import _check, _input

from torchpyimpl.distributed.backends.nvls import calibrate
from torchpyimpl.distributed.backends.nvls._calibrate import SIZES
from torchpyimpl.distributed.backends.nvls.kernels.ll import ll_slot_bytes


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


@dist_worker(backend="nvls")
def _calibrates(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    workspace = backend.workspace()
    assert workspace is not None
    backend._model.forced["all_gather"] = "nccl"
    model = calibrate()
    assert model is backend._model and model.forced == {"all_gather": "nccl"}
    points = {
        (op, algo): curve.points
        for op, curves in model.curves.items()
        for algo, curve in curves.items()
    }
    everyone: list[object] = [None] * ws
    dist.all_gather_object(everyone, points)
    assert all(p == points for p in everyone)
    slot = ll_slot_bytes(workspace, ws)
    measured = [x for x, _ in points[("allreduce", "ll")]]
    assert measured == [s for s in SIZES["allreduce"] if s <= slot]
    assert all(us > 0 for pts in points.values() for _, us in pts)
    for seed, numel in enumerate([1024, 1 << 18]):
        t = _input(rank, numel, torch.float32, seed).cuda()
        dist.all_reduce(t)
        _check(t, ws, seed)


def test_calibrate() -> None:
    ws = world_size()
    mp.spawn(_calibrates, args=(ws, store_path()), nprocs=ws)
