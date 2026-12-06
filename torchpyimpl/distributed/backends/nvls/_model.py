# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import bisect
import os
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

ALGORITHMS: dict[str, tuple[str, ...]] = {
    "allreduce": ("ll", "one_shot", "two_shot", "two_shot_symmetric", "nccl"),
    "all_gather": ("ll", "nccl"),
    "reduce_scatter": ("staged", "symmetric", "nccl"),
}

IN_PLACE: dict[str, str] = {
    "allreduce": "two_shot_symmetric",
    "reduce_scatter": "symmetric",
}

_K, _M = 1 << 10, 1 << 20


class Curve:
    def __init__(self, points: Iterable[tuple[int, float]]) -> None:
        self.points = sorted(points)
        self._x = [x for x, _ in self.points]

    def __call__(self, nbytes: int) -> float:
        pts = self.points
        if nbytes <= pts[0][0] or len(pts) == 1:
            return pts[0][1]
        i = min(bisect.bisect_left(self._x, nbytes), len(pts) - 1)
        (x0, y0), (x1, y1) = pts[i - 1], pts[i]
        slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 0.0
        if nbytes > x1:
            return y1 + max(slope, 0.0) * (nbytes - x1)
        return y0 + slope * (nbytes - x0)


H100_X8: dict[str, dict[str, Curve]] = {
    "allreduce": {
        "ll": Curve([(4 * _K, 6.2), (16 * _K, 6.4), (64 * _K, 6.9), (128 * _K, 8.6),
                     (256 * _K, 11.6)]),
        "one_shot": Curve([(4 * _K, 9.7), (16 * _K, 10.2), (64 * _K, 12.7),
                           (128 * _K, 15.0), (256 * _K, 20.8), (512 * _K, 26.7),
                           (_M, 39.4), (4 * _M, 112.6)]),
        "two_shot": Curve([(64 * _K, 14.3), (128 * _K, 15.1), (256 * _K, 15.7),
                           (512 * _K, 17.2), (_M, 20.1), (2 * _M, 27.7), (4 * _M, 39.9)]),
        "two_shot_symmetric": Curve([(256 * _K, 11.1), (_M, 14.8), (4 * _M, 30.7),
                                     (16 * _M, 79.1), (64 * _M, 265.8), (256 * _M, 998.7)]),
        "nccl": Curve([(64 * _K, 29.0), (256 * _K, 29.6), (512 * _K, 29.7), (_M, 34.7),
                       (2 * _M, 51.1), (4 * _M, 56.7), (16 * _M, 120.8), (64 * _M, 325.7),
                       (256 * _M, 1114.8)]),
    },
    "all_gather": {
        "ll": Curve([(_K, 7.8), (16 * _K, 7.8), (64 * _K, 8.5), (256 * _K, 13.0)]),
        "nccl": Curve([(_K, 20.8), (4 * _K, 23.9), (64 * _K, 24.4), (256 * _K, 28.2),
                       (_M, 43.9), (4 * _M, 124.0), (16 * _M, 384.8)]),
    },
    "reduce_scatter": {
        "staged": Curve([(4 * _K, 11.6), (16 * _K, 12.5), (64 * _K, 14.5),
                         (256 * _K, 23.1), (512 * _K, 31.1)]),
        "symmetric": Curve([(4 * _K, 9.6), (16 * _K, 10.2), (64 * _K, 12.1),
                            (256 * _K, 20.6), (512 * _K, 28.7), (2 * _M, 64.4),
                            (8 * _M, 200.8)]),
        "nccl": Curve([(4 * _K, 21.9), (64 * _K, 22.6), (256 * _K, 23.8),
                       (512 * _K, 31.7), (2 * _M, 67.9), (8 * _M, 202.4)]),
    },
}  # fmt: skip

ENV = "TORCHPYIMPL_NVLS_ALGOS"


class PerfModel:
    def __init__(
        self,
        curves: Mapping[str, Mapping[str, Curve]] = H100_X8,
        forced: Mapping[str, str] | None = None,
    ) -> None:
        self.curves = curves
        self.forced = dict(forced or {})
        for op, algo in self.forced.items():
            if algo not in ALGORITHMS.get(op, ()):
                raise ValueError(f"nvls: unknown algorithm {op}={algo}")

    @classmethod
    def from_env(cls) -> PerfModel:
        spec = os.environ.get(ENV, "")
        forced = dict(item.split("=", 1) for item in spec.split(",") if item)
        return cls(forced=forced)

    def cost(self, op: str, algo: str, nbytes: int) -> float:
        return self.curves[op][algo](nbytes)

    def choose(self, op: str, nbytes: int, candidates: Iterable[str]) -> str:
        candidates = list(candidates)
        forced = self.forced.get(op)
        if forced is not None and forced in candidates:
            return forced
        return min(candidates, key=lambda algo: self.cost(op, algo, nbytes))
