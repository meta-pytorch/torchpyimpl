# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import pytest

from torchpyimpl.distributed.backends.nvls._model import (
    ALGORITHMS,
    Curve,
    ENV,
    H100_X8,
    PerfModel,
)


_K, _M = 1 << 10, 1 << 20


def test_curve_interpolates_and_extends() -> None:
    curve = Curve([(100, 10.0), (300, 20.0), (200, 12.0)])
    assert curve(50) == 10.0
    assert curve(200) == 12.0
    assert curve(250) == pytest.approx(16.0)
    assert curve(500) == pytest.approx(36.0)


def test_choose_cheapest_candidate() -> None:
    model = PerfModel(
        {
            "allreduce": {
                "ll": Curve([(1, 5.0), (100, 50.0)]),
                "nccl": Curve([(1, 20.0)]),
            }
        }
    )
    assert model.choose("allreduce", 10, ["ll", "nccl"]) == "ll"
    assert model.choose("allreduce", 90, ["ll", "nccl"]) == "nccl"
    assert model.choose("allreduce", 10, ["nccl"]) == "nccl"


def test_forced_algorithm_when_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV, "allreduce=nccl,reduce_scatter=staged")
    model = PerfModel.from_env()
    assert model.choose("allreduce", 4 * _K, ["ll", "nccl"]) == "nccl"
    assert model.choose("reduce_scatter", 64 * _K, ["symmetric", "nccl"]) == "symmetric"
    with pytest.raises(ValueError, match="unknown algorithm"):
        PerfModel(forced={"allreduce": "staged"})


def test_default_curves() -> None:
    assert H100_X8.keys() == ALGORITHMS.keys()
    for op, algos in ALGORITHMS.items():
        assert set(H100_X8[op]) == set(algos)
    model = PerfModel()
    staged = ["nccl", "one_shot", "two_shot"]
    assert model.choose("allreduce", 64 * _K, ["ll", *staged]) == "ll"
    assert model.choose("allreduce", 96 * _K, staged) == "one_shot"
    assert model.choose("allreduce", _M, staged) == "two_shot"
    assert model.choose("allreduce", 4 * _M, staged) == "two_shot"
    assert (
        model.choose("allreduce", 256 * _K, ["ll", "two_shot_symmetric"])
        == "two_shot_symmetric"
    )
    assert (
        model.choose("allreduce", 1 << 30, ["nccl", "two_shot_symmetric"])
        == "two_shot_symmetric"
    )
    assert model.choose("all_gather", 256 * _K, ["ll", "nccl"]) == "ll"
    assert model.choose("reduce_scatter", 64 * _K, ["staged", "nccl"]) == "staged"


def test_curve_does_not_fall_past_the_last_point() -> None:
    assert Curve([(1, 5.0), (2, 3.0)])(10) == 3.0
    assert Curve([(1, 1.0), (2, 2.0), (2, 3.0)])(5) == 3.0
    assert Curve([(1, 1.0), (2, 2.0)])(4) == 4.0
