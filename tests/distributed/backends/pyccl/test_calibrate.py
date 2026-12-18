# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.backends.nccl._world import world_size
from tests.distributed.backends.pyccl.test_allreduce import _check, _input

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.pyccl import calibrate, PyCCLOptions
from torchpyimpl.distributed.backends.pyccl._calibrate import SIZES
from torchpyimpl.distributed.backends.pyccl._model import (
    Algo,
    COST_MODEL_ENV,
    Curve,
    ENV,
    H100_X8,
    Op,
    PerfModel,
)
from torchpyimpl.distributed.backends.pyccl.kernels.ll import ll_slot_bytes


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [pytest.mark.multi_gpu, pytest.mark.multicast]


@dist_worker(backend="pyccl")
def _calibrates(rank: int, ws: int) -> None:
    backend = dist.get_backend_impl()
    workspace = backend.workspace()
    assert workspace is not None
    backend._model.forced[Op.ALL_GATHER] = Algo.LL
    torch.cuda.set_device((rank + 1) % ws)
    model = calibrate()
    torch.cuda.set_device(rank)
    assert model is backend._model and model.forced == {Op.ALL_GATHER: Algo.LL}
    assert model.device == torch.cuda.get_device_name(rank)
    assert model.world_size == ws
    points = {
        (op, algo): curve.points
        for op, curves in model.curves.items()
        for algo, curve in curves.items()
    }
    everyone: list[object] = [None] * ws
    gloo = dist.new_group(backend="gloo")
    dist.all_gather_object(everyone, points, group=gloo)
    dist.destroy_process_group(gloo)
    assert all(p == points for p in everyone)
    slot = ll_slot_bytes(workspace, ws)
    measured = [x for x, _ in points[(Op.ALLREDUCE, Algo.LL)]]
    assert measured == [s for s in SIZES[Op.ALLREDUCE] if s <= slot]
    assert all(us > 1.0 for pts in points.values() for _, us in pts)
    scratch = symm_mem.empty(1 << 20, dtype=torch.uint8, device="cuda")
    assert backend._multicast_address(scratch) == 0
    for seed, numel in enumerate([1024, 1 << 18]):
        t = _input(rank, numel, torch.float32, seed).cuda()
        dist.all_reduce(t)
        _check(t, ws, seed)


@dist_worker(backend="pyccl")
def _saves_and_loads(rank: int, ws: int, path: str) -> None:
    model = calibrate(ops=["allreduce"])
    assert model is not None
    assert set(model.measured()) == {Op.ALLREDUCE}
    assert model.curves[Op.ALL_GATHER] == H100_X8[Op.ALL_GATHER]
    if rank == 0:
        model.save(path)
    gloo = dist.new_group(backend="gloo")
    dist.barrier(group=gloo)
    dist.destroy_process_group(gloo)
    pg = dist.new_group(backend="pyccl", pg_options=PyCCLOptions(cost_model=path))
    loaded = dist.get_backend_impl(pg)._model
    assert loaded.digest() == model.digest()
    assert loaded.curves[Op.ALL_GATHER] == H100_X8[Op.ALL_GATHER]
    os.environ[COST_MODEL_ENV] = path
    pg = dist.new_group(backend="pyccl")
    assert dist.get_backend_impl(pg)._model.digest() == model.digest()
    sub = dist.new_group(list(range(ws - 1)), backend="pyccl")
    if rank < ws - 1:
        assert dist.get_backend_impl(sub)._model.measured() == {}


@dist_worker(backend="pyccl")
def _different_models_raise(rank: int, ws: int, path: str) -> None:
    mine = f"{path}.{rank}"
    PerfModel(
        {Op.ALLREDUCE: {Algo.LL: Curve([(1, float(rank + 1))])}},
        device=torch.cuda.get_device_name(rank),
        world_size=ws,
    ).save(mine)
    opts = PyCCLOptions(cost_model=mine)
    with pytest.raises(ValueError, match="different cost models"):
        dist.new_group(backend="pyccl", pg_options=opts)
    opts = PyCCLOptions(cost_model=f"{path}.missing" if rank == 0 else None)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        dist.new_group(backend="pyccl", pg_options=opts)
    os.environ[ENV] = "allreduce=ll" if rank == 0 else "allreduce=two_shot"
    with pytest.raises(ValueError, match="different cost models"):
        dist.new_group(backend="pyccl")


@dist_worker(backend="pyccl")
def _calibrates_a_subgroup(rank: int, ws: int) -> None:
    ranks = list(range(ws // 2, ws))
    pg = dist.new_group(ranks, backend="pyccl")
    if rank in ranks:
        assert calibrate(pg) is dist.get_backend_impl(pg)._model
        dist.destroy_process_group(pg)


def test_calibrate() -> None:
    ws = world_size()
    mp.spawn(_calibrates, args=(ws, store_path()), nprocs=ws)


def test_calibrate_rejects_bad_ops() -> None:
    with pytest.raises(ValueError, match="at least one op"):
        calibrate(ops=[])
    with pytest.raises(ValueError, match="is not a valid Op"):
        calibrate(ops=["nope"])


def test_save_and_load(tmp_path: Path) -> None:
    ws = world_size()
    path = str(tmp_path / "model.json")
    mp.spawn(_saves_and_loads, args=(ws, store_path(), path), nprocs=ws)


def test_ranks_with_different_models_raise(tmp_path: Path) -> None:
    ws = world_size()
    path = str(tmp_path / "model.json")
    mp.spawn(_different_models_raise, args=(ws, store_path(), path), nprocs=ws)


def test_calibrate_a_subgroup_without_rank_0() -> None:
    ws = world_size()
    mp.spawn(_calibrates_a_subgroup, args=(ws, store_path()), nprocs=ws)
