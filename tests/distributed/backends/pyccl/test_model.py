# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from torchpyimpl.distributed.backends.pyccl._model import (
    Algo,
    ALGORITHMS,
    Curve,
    ENV,
    H100_X8,
    Op,
    PerfModel,
    Point,
)


if TYPE_CHECKING:
    from pathlib import Path


_K, _M = 1 << 10, 1 << 20


def test_curve_interpolates_and_extends() -> None:
    curve = Curve([(100, 10.0), (300, 20.0), (200, 12.0)])
    assert curve.points[0] == Point(nbytes=100, us=10.0)
    assert curve(50) == 10.0
    assert curve(200) == 12.0
    assert curve(250) == pytest.approx(16.0)
    assert curve(500) == pytest.approx(36.0)


def test_choose_cheapest_candidate() -> None:
    model = PerfModel(
        {
            Op.ALLREDUCE: {
                Algo.LL: Curve([(1, 5.0), (100, 50.0)]),
                Algo.TWO_SHOT: Curve([(1, 20.0)]),
            }
        }
    )
    assert model.choose(Op.ALLREDUCE, 10, [Algo.LL, Algo.TWO_SHOT]) == Algo.LL
    assert model.choose(Op.ALLREDUCE, 90, [Algo.LL, Algo.TWO_SHOT]) == Algo.TWO_SHOT
    assert model.choose(Op.ALLREDUCE, 10, [Algo.TWO_SHOT]) == Algo.TWO_SHOT
    assert model.choose(Op.ALLREDUCE, 10, []) is None


def test_forced_algorithm_when_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "allreduce=two_shot,reduce_scatter=symmetric")
    model = PerfModel.from_env()
    assert model.choose(Op.ALLREDUCE, 4 * _K, [Algo.LL, Algo.TWO_SHOT]) == Algo.TWO_SHOT
    assert model.choose(Op.REDUCE_SCATTER, 64 * _K, [Algo.STAGED]) == Algo.STAGED
    with pytest.raises(ValueError, match="unknown algorithm"):
        PerfModel(forced={Op.ALLREDUCE: Algo.STAGED})
    monkeypatch.setenv(ENV, "allreduce=nccl")
    with pytest.raises(ValueError, match="unknown algorithm"):
        PerfModel.from_env()
    monkeypatch.setenv(ENV, "allgather=ll")
    with pytest.raises(ValueError, match="unknown algorithm"):
        PerfModel.from_env()


def test_env_spec_allows_spaces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, " allreduce = two_shot , reduce_scatter=staged,")
    model = PerfModel.from_env()
    assert model.forced == {Op.ALLREDUCE: Algo.TWO_SHOT, Op.REDUCE_SCATTER: Algo.STAGED}
    monkeypatch.setenv(ENV, "allreduce")
    with pytest.raises(ValueError, match="list of op=algorithm items"):
        PerfModel.from_env()


def test_models_do_not_share_curves() -> None:
    model = PerfModel()
    model.curves[Op.ALLREDUCE][Algo.LL] = Curve([(1, 0.0)])
    assert PerfModel().curves[Op.ALLREDUCE][Algo.LL] is H100_X8[Op.ALLREDUCE][Algo.LL]


def test_default_curves() -> None:
    assert H100_X8.keys() == ALGORITHMS.keys()
    for op, algos in ALGORITHMS.items():
        assert set(H100_X8[op]) == set(algos)
    model = PerfModel()
    staged = [Algo.ONE_SHOT, Algo.TWO_SHOT]
    assert model.choose(Op.ALLREDUCE, 64 * _K, [Algo.LL, *staged]) == Algo.LL
    assert model.choose(Op.ALLREDUCE, 96 * _K, staged) == Algo.ONE_SHOT
    assert model.choose(Op.ALLREDUCE, _M, staged) == Algo.TWO_SHOT
    assert model.choose(Op.ALLREDUCE, 4 * _M, staged) == Algo.TWO_SHOT
    assert (
        model.choose(Op.ALLREDUCE, 256 * _K, [Algo.LL, Algo.TWO_SHOT_SYMMETRIC])
        == Algo.TWO_SHOT_SYMMETRIC
    )
    assert (
        model.choose(Op.ALLREDUCE, 1 << 30, [Algo.TWO_SHOT, Algo.TWO_SHOT_SYMMETRIC])
        == Algo.TWO_SHOT_SYMMETRIC
    )
    assert (
        model.choose(Op.REDUCE_SCATTER, 64 * _K, [Algo.STAGED, Algo.SYMMETRIC])
        == Algo.SYMMETRIC
    )


def test_curve_does_not_fall_past_the_last_point() -> None:
    assert Curve([(1, 5.0), (2, 3.0)])(10) == 3.0
    assert Curve([(1, 1.0), (2, 2.0), (2, 3.0)])(5) == 3.0
    assert Curve([(1, 1.0), (2, 2.0)])(4) == 4.0


def _measured(us: float, op: Op = Op.ALLREDUCE, world_size: int = 4) -> PerfModel:
    curves = {op: {Algo.LL: Curve([(1, us), (100, us + 1)])}}
    return PerfModel(curves, device="GPU A", world_size=world_size)


def test_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    model = _measured(3.0)
    model.save(path)
    loaded = PerfModel.load(path, "GPU A", 4)
    assert loaded is not None
    assert loaded.curves[Op.ALLREDUCE][Algo.LL].points == [(1, 3.0), (100, 4.0)]
    assert loaded.curves[Op.ALL_GATHER] == H100_X8[Op.ALL_GATHER]
    assert (
        loaded.curves[Op.ALLREDUCE][Algo.ONE_SHOT]
        is H100_X8[Op.ALLREDUCE][Algo.ONE_SHOT]
    )
    assert loaded.digest() != PerfModel().digest()
    assert PerfModel.load(path, "GPU A", 8) is None
    assert PerfModel.load(path, "GPU B", 4) is None


def test_save_merges(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    _measured(3.0).save(path)
    _measured(5.0, Op.ALL_GATHER).save(path)
    _measured(7.0, world_size=8).save(path)
    four = PerfModel.load(path, "GPU A", 4)
    assert four is not None
    assert four.curves[Op.ALLREDUCE][Algo.LL](1) == 3.0
    assert four.curves[Op.ALL_GATHER][Algo.LL](1) == 5.0
    eight = PerfModel.load(path, "GPU A", 8)
    assert eight is not None and eight.curves[Op.ALLREDUCE][Algo.LL](1) == 7.0
    assert set(json.loads(path.read_text())["models"]["GPU A"]) == {"4", "8"}


def test_save_needs_a_measured_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="GPU name"):
        PerfModel().save(tmp_path / "model.json")


def test_load_rejects_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"format": 99, "models": {}}))
    with pytest.raises(ValueError, match="not a pyccl cost model file"):
        PerfModel.load(path, "GPU A", 4)
    for op, algo in (("allgather", "ll"), ("allreduce", "p3")):
        models = {"GPU A": {"4": {op: {algo: [[1, 1.0]]}}}}
        path.write_text(json.dumps({"format": 1, "models": models}))
        with pytest.raises(ValueError, match="unknown"):
            PerfModel.load(path, "GPU A", 4)


def test_digest_covers_curves_and_forced() -> None:
    assert PerfModel().digest() == PerfModel().digest()
    forced = PerfModel(forced={Op.ALLREDUCE: Algo.TWO_SHOT})
    assert forced.digest() != PerfModel().digest()
    assert _measured(3.0).digest() != _measured(3.5).digest()
