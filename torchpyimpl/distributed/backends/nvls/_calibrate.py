# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.nvls._backend import NVLSBackend
from torchpyimpl.distributed.backends.nvls._model import (
    ALGORITHMS,
    Curve,
    IN_PLACE,
    PerfModel,
)
from torchpyimpl.distributed.backends.nvls._options import PROVIDERS
from torchpyimpl.distributed.symmetric_memory import _mempool, _symm_mem


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_K, _M = 1 << 10, 1 << 20

SIZES: dict[str, list[int]] = {
    "allreduce": [4 * _K, 64 * _K, 256 * _K, _M, 4 * _M, 16 * _M],
    "all_gather": [_K, 16 * _K, 64 * _K, 256 * _K, _M],
    "reduce_scatter": [4 * _K, 64 * _K, 256 * _K, _M, 4 * _M],
}
_ITERS = 20
_REPLAYS = 3


def calibrate(group: dist.ProcessGroup | None = None) -> PerfModel | None:
    if group is None:
        group = dist.distributed_c10d._get_default_group()
    backend = dist.get_backend_impl(group, torch.device("cuda"))
    if not isinstance(backend, NVLSBackend):
        raise TypeError(f"calibrate needs an nvls group, got {type(backend).__name__}")
    ws = backend.workspace()
    if ws is None:
        return None
    n = group.size()
    largest = max(n * max(SIZES[op]) for op in SIZES)
    allocator = _symm_mem.get_allocator(PROVIDERS[backend.provider])
    with torch.cuda.use_mem_pool(
        _mempool.get_mem_pool(backend.device, allocator), device=backend.device
    ):
        sym = torch.empty(largest, dtype=torch.uint8, device=backend.device)
    symm_mem.rendezvous(sym, group)
    in_place = backend._multicast_address(sym) != 0
    plain = torch.zeros(largest, dtype=torch.uint8, device=backend.device)
    out = torch.zeros(largest, dtype=torch.uint8, device=backend.device)
    sym.zero_()

    keys, times = [], []
    for op, sizes in SIZES.items():
        for nbytes in sizes:
            algos = backend._candidates(op, nbytes, ws)
            if op in IN_PLACE and in_place:
                algos.append(IN_PLACE[op])
            for algo in algos:
                src = sym if algo == IN_PLACE.get(op) else plain
                run = _op(op, group, src, out, nbytes, n)
                with _forced(backend, op, algo):
                    times.append(_time(run, group))
                keys.append((op, algo, nbytes))
    agreed = torch.tensor(times, dtype=torch.float64, device=backend.device)
    dist.all_reduce(agreed, op=dist.ReduceOp.MAX, group=group)

    points: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for (op, algo, nbytes), us in zip(keys, agreed.tolist(), strict=True):
        points.setdefault((op, algo), []).append((nbytes, us))
    curves = {op: dict(backend._model.curves[op]) for op in ALGORITHMS}
    for (op, algo), pts in points.items():
        curves[op][algo] = Curve(pts)
    backend._model = PerfModel(curves, backend._model.forced)
    return backend._model


def _op(
    op: str,
    group: dist.ProcessGroup,
    src: torch.Tensor,
    out: torch.Tensor,
    nbytes: int,
    n: int,
) -> Callable[[], object]:
    def floats(t: torch.Tensor, count: int) -> torch.Tensor:
        return t[:count].view(torch.float32)

    if op == "allreduce":
        return lambda: dist.all_reduce(floats(src, nbytes), group=group)
    if op == "all_gather":
        return lambda: dist.all_gather_into_tensor(
            floats(out, n * nbytes), floats(src, nbytes), group=group
        )
    return lambda: dist.reduce_scatter_tensor(
        floats(out, nbytes), floats(src, n * nbytes), group=group
    )


@contextlib.contextmanager
def _forced(backend: NVLSBackend, op: str, algo: str) -> Iterator[None]:
    forced = backend._model.forced
    prev = forced.get(op)
    forced[op] = algo
    try:
        yield
    finally:
        if prev is None:
            del forced[op]
        else:
            forced[op] = prev


def _time(run: Callable[[], object], group: dist.ProcessGroup) -> float:
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(_ITERS):
            run()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier(group=group)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (_REPLAYS * _ITERS)
