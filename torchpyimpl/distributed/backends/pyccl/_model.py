# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


"""The cost model that selects the algorithm of each pyccl op.

For each op and algorithm, a Curve gives the device time of one op as a
function of the message size. The backend gives the model the algorithms
that can run an op (the candidates), and the model selects the candidate
with the lowest time. TORCHPYIMPL_PYCCL_ALGOS can force an algorithm for an
op, for example "allreduce=two_shot". All ranks must select the same
algorithm, so all ranks must use the same curves and forced algorithms.

calibrate() measures the curves of the current machine. PerfModel.save()
writes them to a JSON file, under the GPU name and the world size. A backend
loads the curves for its GPU and group size from the file in
PyCCLOptions(cost_model=...) or in TORCHPYIMPL_PYCCL_COST_MODEL.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
from enum import StrEnum
from typing import NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


class Op(StrEnum):
    """A collective that the cost model selects an algorithm for.

    The value is the name of the op in TORCHPYIMPL_PYCCL_ALGOS.
    """

    ALLREDUCE = "allreduce"
    ALL_GATHER = "all_gather"
    REDUCE_SCATTER = "reduce_scatter"
    BROADCAST = "broadcast"
    REDUCE = "reduce"
    GATHER = "gather"
    SCATTER = "scatter"
    ALL_TO_ALL = "all_to_all"


class Algo(StrEnum):
    """An algorithm for an op: a kernel and the path of the data.

    The value is the name of the algorithm in TORCHPYIMPL_PYCCL_ALGOS.

    LL: the LL kernel: one flag round, through the LL buffers.
    ONE_SHOT: each rank reduces all of the data with multimem.ld_reduce.
    TWO_SHOT: each rank reduces 1/world_size of the data, through the
        staging buffer.
    TWO_SHOT_SYMMETRIC: the two-shot kernel in place on a tensor in symmetric
        memory.
    STAGED: a kernel that copies the data through the staging buffer.
    SYMMETRIC: a kernel that reads or writes a tensor in symmetric memory
        directly, without the staging buffer.
    P2P: the point-to-point kernel: each pair of ranks copies through
        the receive slots.
    """

    LL = "ll"
    ONE_SHOT = "one_shot"
    TWO_SHOT = "two_shot"
    TWO_SHOT_SYMMETRIC = "two_shot_symmetric"
    STAGED = "staged"
    SYMMETRIC = "symmetric"
    P2P = "p2p"


ALGORITHMS: dict[Op, tuple[Algo, ...]] = {
    Op.ALLREDUCE: (Algo.LL, Algo.ONE_SHOT, Algo.TWO_SHOT, Algo.TWO_SHOT_SYMMETRIC),
    Op.ALL_GATHER: (Algo.LL, Algo.STAGED, Algo.SYMMETRIC),
    Op.REDUCE_SCATTER: (Algo.LL, Algo.STAGED, Algo.SYMMETRIC),
    Op.BROADCAST: (Algo.LL, Algo.STAGED, Algo.SYMMETRIC),
    Op.REDUCE: (Algo.LL, Algo.TWO_SHOT),
    Op.GATHER: (Algo.LL, Algo.STAGED),
    Op.SCATTER: (Algo.LL, Algo.STAGED),
    Op.ALL_TO_ALL: (Algo.LL, Algo.P2P),
}

IN_PLACE: dict[Op, Algo] = {
    Op.ALLREDUCE: Algo.TWO_SHOT_SYMMETRIC,
    Op.REDUCE_SCATTER: Algo.SYMMETRIC,
    Op.ALL_GATHER: Algo.SYMMETRIC,
    Op.BROADCAST: Algo.SYMMETRIC,
}

_K, _M = 1 << 10, 1 << 20


class Point(NamedTuple):
    """One measurement of a Curve.

    ``nbytes`` is the message size in bytes, and ``us`` is the device time of
    one op in microseconds.
    """

    nbytes: int
    us: float


class Curve:
    """The device time of one algorithm of one op, as a function of the size.

    The x axis is the message size in bytes. For allreduce, it is the size of
    the tensor. For an op that moves one part for each rank, for example
    all_gather or reduce_scatter, it is the size of one part. The y axis is
    the device time of one op in microseconds, from replays of a CUDA graph.

    Between two points, the curve interpolates linearly. Below the first
    point, it gives the time of the first point. Above the last point, it
    continues along the last segment, but it does not decrease.
    """

    def __init__(self, points: Iterable[tuple[int, float]]) -> None:
        self.points = sorted(Point(int(x), float(y)) for x, y in points)
        self._x = [p.nbytes for p in self.points]

    def __call__(self, nbytes: int) -> float:
        """Return the device time in microseconds for ``nbytes``."""
        pts = self.points
        if nbytes <= pts[0].nbytes or len(pts) == 1:
            return pts[0].us
        i = min(bisect.bisect_left(self._x, nbytes), len(pts) - 1)
        (x0, y0), (x1, y1) = pts[i - 1], pts[i]
        slope = (y1 - y0) / (x1 - x0) if x1 > x0 else 0.0
        if nbytes > x1:
            return y1 + max(slope, 0.0) * (nbytes - x1)
        return y0 + slope * (nbytes - x0)


# Curves measured on 8 H100 GPUs with NVSwitch, from CUDA graph replays.
# calibrate() measures the curves of the current machine.
H100_X8: dict[Op, dict[Algo, Curve]] = {
    Op.ALLREDUCE: {
        Algo.LL: Curve([(4 * _K, 6.2), (16 * _K, 6.4), (64 * _K, 6.9), (128 * _K, 8.6),
                        (256 * _K, 11.6)]),
        Algo.ONE_SHOT: Curve([(4 * _K, 9.7), (16 * _K, 10.2), (64 * _K, 12.7),
                              (128 * _K, 15.0), (256 * _K, 20.8), (512 * _K, 26.7),
                              (_M, 39.4), (4 * _M, 112.6)]),
        Algo.TWO_SHOT: Curve([(64 * _K, 14.3), (128 * _K, 15.1), (256 * _K, 15.7),
                              (512 * _K, 17.2), (_M, 20.1), (2 * _M, 27.7), (4 * _M, 39.9)]),
        Algo.TWO_SHOT_SYMMETRIC: Curve([(256 * _K, 11.1), (_M, 14.8), (4 * _M, 30.7),
                                        (16 * _M, 79.1), (64 * _M, 265.8), (256 * _M, 998.7)]),
    },
    Op.ALL_GATHER: {
        Algo.LL: Curve([(_K, 7.8), (16 * _K, 7.8), (64 * _K, 8.5), (256 * _K, 13.0)]),
        Algo.STAGED: Curve([(_K, 11.3), (16 * _K, 11.8), (64 * _K, 12.4), (256 * _K, 20.1),
                            (_M, 53.7), (4 * _M, 213.2)]),
        Algo.SYMMETRIC: Curve([(_K, 9.4), (16 * _K, 9.2), (64 * _K, 10.0), (256 * _K, 16.8),
                               (_M, 34.1), (4 * _M, 101.4)]),
    },
    Op.REDUCE_SCATTER: {
        Algo.LL: Curve([(_K, 8.1), (4 * _K, 8.5), (16 * _K, 9.0), (32 * _K, 11.6)]),
        Algo.STAGED: Curve([(4 * _K, 11.6), (16 * _K, 12.5), (64 * _K, 14.5),
                            (256 * _K, 23.1), (512 * _K, 31.1), (_M, 62.8),
                            (2 * _M, 124.4), (4 * _M, 241.5), (8 * _M, 562.6)]),
        Algo.SYMMETRIC: Curve([(4 * _K, 9.6), (16 * _K, 10.2), (64 * _K, 12.1),
                               (256 * _K, 20.6), (512 * _K, 28.7), (2 * _M, 64.4),
                               (8 * _M, 200.8)]),
    },
    Op.BROADCAST: {
        Algo.LL: Curve([(_K, 6.0), (16 * _K, 5.8), (64 * _K, 6.0), (256 * _K, 9.8)]),
        Algo.STAGED: Curve([(_K, 9.6), (16 * _K, 9.8), (64 * _K, 9.8), (256 * _K, 16.0),
                            (_M, 22.4), (4 * _M, 56.0), (16 * _M, 222.8)]),
        Algo.SYMMETRIC: Curve([(_K, 9.3), (16 * _K, 9.0), (64 * _K, 9.2), (256 * _K, 15.8),
                               (_M, 22.3), (4 * _M, 53.2), (16 * _M, 181.8)]),
    },
    Op.REDUCE: {
        Algo.LL: Curve([(_K, 6.3), (16 * _K, 6.4), (64 * _K, 7.1), (256 * _K, 11.0)]),
        Algo.TWO_SHOT: Curve([(64 * _K, 13.6), (128 * _K, 14.2), (256 * _K, 14.9),
                              (512 * _K, 16.4), (_M, 19.5), (2 * _M, 27.0), (4 * _M, 37.9),
                              (16 * _M, 152.0)]),
    },
    Op.GATHER: {
        Algo.LL: Curve([(_K, 9.8), (16 * _K, 10.2), (64 * _K, 15.0), (256 * _K, 20.0)]),
        Algo.STAGED: Curve([(_K, 12.5), (16 * _K, 14.3), (64 * _K, 19.1), (256 * _K, 26.5),
                            (_M, 58.7), (4 * _M, 235.1)]),
    },
    Op.SCATTER: {
        Algo.LL: Curve([(_K, 8.7), (4 * _K, 8.9), (16 * _K, 9.3), (32 * _K, 9.7)]),
        Algo.STAGED: Curve([(_K, 11.9), (4 * _K, 12.0), (16 * _K, 12.8), (32 * _K, 13.0),
                            (256 * _K, 32.8), (_M, 108.7)]),
    },
    Op.ALL_TO_ALL: {
        Algo.LL: Curve([(_K, 8.9), (4 * _K, 9.2), (16 * _K, 10.0), (32 * _K, 12.9)]),
        Algo.P2P: Curve([(_K, 12.5), (4 * _K, 12.2), (16 * _K, 12.6), (32 * _K, 13.0),
                         (128 * _K, 18.0), (512 * _K, 29.9), (2 * _M, 80.7),
                         (8 * _M, 251.6)]),
    },
}  # fmt: skip

ENV = "TORCHPYIMPL_PYCCL_ALGOS"
COST_MODEL_ENV = "TORCHPYIMPL_PYCCL_COST_MODEL"
_FORMAT = 1


class PerfModel:
    """Selects the algorithm of each op from the curves.

    ``curves`` gives a Curve for each op and algorithm. ``forced`` gives an
    algorithm for some ops. The model selects a forced algorithm when it is
    a candidate, else the candidate with the lowest cost. ``device`` and
    ``world_size`` tell the GPU and the group size of measured curves. They
    are None for the default curves.
    """

    def __init__(
        self,
        curves: Mapping[Op, Mapping[Algo, Curve]] = H100_X8,
        forced: Mapping[Op, Algo] | None = None,
        *,
        device: str | None = None,
        world_size: int | None = None,
    ) -> None:
        self.curves = {op: dict(algos) for op, algos in curves.items()}
        self.forced = dict(forced or {})
        self.device = device
        self.world_size = world_size
        for op, algo in self.forced.items():
            if algo not in ALGORITHMS.get(op, ()):
                raise ValueError(f"pyccl: unknown algorithm {op}={algo}")

    @classmethod
    def from_env(cls) -> PerfModel:
        """Return the default model with the algorithms that ENV forces.

        ENV is a list of op=algorithm items, for example
        "allreduce=two_shot,reduce_scatter=staged".
        """
        forced = {}
        for raw in os.environ.get(ENV, "").split(","):
            item = raw.strip()
            if not item:
                continue
            op, sep, algo = item.partition("=")
            if not sep:
                raise ValueError(
                    f"pyccl: {ENV} must be a list of op=algorithm items, got {item!r}"
                )
            op, algo = op.strip(), algo.strip()
            if op not in set(Op) or algo not in set(Algo):
                raise ValueError(f"pyccl: unknown algorithm {op}={algo} in {ENV}")
            forced[Op(op)] = Algo(algo)
        return cls(forced=forced)

    def cost(self, op: Op, algo: Algo, nbytes: int) -> float:
        """Return the device time in microseconds of ``algo`` for ``op``."""
        return self.curves[op][algo](nbytes)

    def choose(self, op: Op, nbytes: int, candidates: Iterable[Algo]) -> Algo | None:
        """Select the algorithm for ``op`` on ``nbytes`` from ``candidates``.

        Returns None if there is no candidate.
        """
        candidates = list(candidates)
        forced = self.forced.get(op)
        if forced is not None and forced in candidates:
            return forced
        if not candidates:
            return None
        return min(candidates, key=lambda algo: self.cost(op, algo, nbytes))

    def measured(self) -> dict[Op, dict[Algo, Curve]]:
        """Return the curves that are not the default curves."""
        out: dict[Op, dict[Algo, Curve]] = {}
        for op, algos in self.curves.items():
            default = H100_X8.get(op, {})
            mine = {a: c for a, c in algos.items() if c is not default.get(a)}
            if mine:
                out[op] = mine
        return out

    def digest(self) -> str:
        """Return a hash of all curves and forced algorithms.

        Two models select the same algorithms if they have the same digest.
        """
        data = {
            "curves": _encode(self.curves),
            "forced": {str(op): str(algo) for op, algo in self.forced.items()},
        }
        text = json.dumps(data, sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the measured curves to the JSON file ``path``.

        The curves go under the GPU name and the world size of the model. The
        file keeps the curves of other GPUs, world sizes, ops and algorithms.
        The forced algorithms are not saved. Call this function on one rank
        only.

        Raises:
            ValueError: if the model has no GPU name or world size, that
                is, if calibrate() did not make it.
        """
        if self.device is None or self.world_size is None:
            raise ValueError(
                "pyccl: only a model from calibrate() or load() has a GPU name "
                "and a world size to save"
            )
        data = _read(path) if os.path.exists(path) else _empty()
        entry = data["models"].setdefault(self.device, {})
        curves = entry.setdefault(str(self.world_size), {})
        for op, algos in _encode(self.measured()).items():
            curves.setdefault(op, {}).update(algos)
        tmp = f"{os.fspath(path)}.tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, sort_keys=True)
        os.replace(tmp, path)

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        device: str,
        world_size: int,
        forced: Mapping[Op, Algo] | None = None,
    ) -> PerfModel | None:
        """Return the model for ``device`` and ``world_size`` from ``path``.

        The curves in the file replace the default curves of the same op and
        algorithm. Returns None if the file has no curves for the GPU and the
        world size.

        Raises:
            ValueError: if the file is not a cost model file of this format,
                or has an unknown op or algorithm.
        """
        data = _read(path)
        saved = data["models"].get(device, {}).get(str(world_size))
        if saved is None:
            return None
        curves = {op: dict(algos) for op, algos in H100_X8.items()}
        for op, algos in saved.items():
            if op not in set(Op):
                raise ValueError(f"pyccl: unknown op {op!r} in {path}")
            for algo, points in algos.items():
                if algo not in ALGORITHMS.get(Op(op), ()):
                    raise ValueError(f"pyccl: unknown algorithm {op}={algo} in {path}")
                curves.setdefault(Op(op), {})[Algo(algo)] = Curve(points)
        return cls(curves, forced, device=device, world_size=world_size)


def _encode(
    curves: Mapping[Op, Mapping[Algo, Curve]],
) -> dict[str, dict[str, list[list[float]]]]:
    return {
        str(op): {
            str(a): [[p.nbytes, p.us] for p in c.points] for a, c in algos.items()
        }
        for op, algos in curves.items()
    }


def _empty() -> dict:
    return {"format": _FORMAT, "models": {}}


def _read(path: str | os.PathLike[str]) -> dict:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        raise ValueError(
            f"pyccl: {path} is not a pyccl cost model file of format {_FORMAT}"
        )
    return data
