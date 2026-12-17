# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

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
