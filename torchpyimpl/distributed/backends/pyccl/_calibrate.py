# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Measure the cost model of pyccl on the current machine.

calibrate() runs each eligible algorithm of each op at the sizes in SIZES,
in CUDA graph replays, and makes a Curve from the device times. All ranks
take the largest time of each measurement, so all ranks get the same model.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.pyccl._backend import PyCCLBackend
from torchpyimpl.distributed.backends.pyccl._buffers import _release_rendezvous
from torchpyimpl.distributed.backends.pyccl._model import (
    Algo,
    ALGORITHMS,
    Curve,
    IN_PLACE,
    Op,
    PerfModel,
)
from torchpyimpl.distributed.symmetric_memory import _mempool, _symm_mem


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from torchpyimpl.distributed.backends.pyccl._buffers import Workspace

_K, _M = 1 << 10, 1 << 20

SIZES: dict[Op, list[int]] = {
    Op.ALLREDUCE: [4 * _K, 64 * _K, 256 * _K, _M, 4 * _M, 16 * _M],
    Op.ALL_GATHER: [_K, 16 * _K, 64 * _K, 256 * _K, _M, 4 * _M],
    Op.REDUCE_SCATTER: [_K, 4 * _K, 16 * _K, 32 * _K, 64 * _K, 256 * _K, _M, 4 * _M],
    Op.BROADCAST: [_K, 16 * _K, 64 * _K, 256 * _K, _M, 4 * _M, 16 * _M],
    Op.REDUCE: [_K, 16 * _K, 64 * _K, 256 * _K, _M, 4 * _M],
    Op.GATHER: [_K, 16 * _K, 64 * _K, 256 * _K, _M, 4 * _M],
    Op.SCATTER: [_K, 4 * _K, 16 * _K, 32 * _K, 256 * _K, _M],
    Op.ALL_TO_ALL: [_K, 4 * _K, 16 * _K, 32 * _K, 256 * _K, _M, 4 * _M],
}
_SCALED = frozenset(
    {Op.ALL_GATHER, Op.REDUCE_SCATTER, Op.GATHER, Op.SCATTER, Op.ALL_TO_ALL}
)
_ITERS = 20
_REPLAYS = 3


def calibrate(
    group: dist.ProcessGroup | None = None, ops: Iterable[Op | str] | None = None
) -> PerfModel | None:
    """Measure the curves of ``ops`` on ``group`` and use them in its backend.

    All ranks of the group must call this function. It takes some seconds
    for each op. The other ops keep their curves. Save the result with
    PerfModel.save() on one rank, and load it in later jobs with
    PyCCLOptions(cost_model=...) or TORCHPYIMPL_PYCCL_COST_MODEL. For more
    world sizes, call it on groups of those sizes.

    Args:
        group: a pyccl process group. The default is the default group.
        ops: the ops to measure, for example [Op.ALLREDUCE] or ["allreduce"].
            The default is all ops.

    Returns:
        The new model of the backend, or None if the backend has no
        workspace.

    Raises:
        TypeError: if the group is not a pyccl group.
        ValueError: if an op is unknown, or if ``ops`` is empty.
    """
    selected = list(SIZES) if ops is None else [Op(op) for op in ops]
    if not selected:
        raise ValueError("calibrate needs at least one op")
    if group is None:
        group = dist.distributed_c10d._get_default_group()
    backend = dist.get_backend_impl(group, torch.device("cuda"))
    if not isinstance(backend, PyCCLBackend):
        raise TypeError(f"calibrate needs a pyccl group, got {type(backend).__name__}")
    ws = backend.workspace()
    if ws is None:
        return None
    with torch.cuda.device(backend.device):
        return _calibrate(backend, group, ws, selected)


def _calibrate(
    backend: PyCCLBackend, group: dist.ProcessGroup, ws: Workspace, ops: list[Op]
) -> PerfModel:
    n = group.size()
    cpu = backend._cpu
    largest = max(max(SIZES[op]) * (n if op in _SCALED else 1) for op in ops)
    allocator = _symm_mem.get_allocator("CUDA")
    with torch.cuda.use_mem_pool(
        _mempool.get_mem_pool(backend.device, allocator), device=backend.device
    ):
        sym = torch.empty(largest, dtype=torch.uint8, device=backend.device)
    handle = symm_mem.rendezvous(sym, group, rdzv_backend=cpu)
    in_place = backend._multicast_address(sym) != 0
    plain = torch.zeros(largest, dtype=torch.uint8, device=backend.device)
    out = torch.zeros(largest, dtype=torch.uint8, device=backend.device)
    sym.zero_()

    keys, times = [], []
    for op in ops:
        for nbytes in SIZES[op]:
            algos = backend._candidates(op, nbytes, ws)
            if op in IN_PLACE and in_place:
                algos.append(IN_PLACE[op])
            for algo in algos:
                src, dst = plain, out
                if algo == IN_PLACE.get(op):
                    src, dst = (plain, sym) if op == Op.ALL_GATHER else (sym, out)
                run = _op(op, group, src, dst, nbytes, n)
                with _forced(backend, op, algo):
                    times.append(_time(run, cpu))
                keys.append((op, algo, nbytes))
    everyone = _gather(cpu, n, times)
    _release_rendezvous(handle)
    agreed = [max(column) for column in zip(*everyone, strict=True)]

    points: dict[tuple[Op, Algo], list[tuple[int, float]]] = {}
    for (op, algo, nbytes), us in zip(keys, agreed, strict=True):
        points.setdefault((op, algo), []).append((nbytes, us))
    curves = {op: dict(backend._model.curves[op]) for op in ALGORITHMS}
    for (op, algo), pts in points.items():
        curves[op][algo] = Curve(pts)
    backend._model = PerfModel(
        curves,
        backend._model.forced,
        device=torch.cuda.get_device_name(backend.device),
        world_size=n,
    )
    return backend._model


def _op(
    op: Op,
    group: dist.ProcessGroup,
    src: torch.Tensor,
    out: torch.Tensor,
    nbytes: int,
    n: int,
) -> Callable[[], object]:
    def floats(t: torch.Tensor, count: int) -> torch.Tensor:
        return t[:count].view(torch.float32)

    if op == Op.ALLREDUCE:
        return lambda: dist.all_reduce(floats(src, nbytes), group=group)
    if op == Op.ALL_GATHER:
        return lambda: dist.all_gather_into_tensor(
            floats(out, n * nbytes), floats(src, nbytes), group=group
        )
    if op == Op.REDUCE_SCATTER:
        return lambda: dist.reduce_scatter_tensor(
            floats(out, nbytes), floats(src, n * nbytes), group=group
        )
    if op == Op.BROADCAST:
        return lambda: dist.broadcast(floats(src, nbytes), group=group, group_src=0)
    if op == Op.REDUCE:
        return lambda: dist.reduce(floats(src, nbytes), group=group, group_dst=0)
    root = group.rank() == 0
    chunks = list(floats(out, n * nbytes).chunk(n))
    if op == Op.GATHER:
        return lambda: dist.gather(
            floats(src, nbytes), chunks if root else None, group=group, group_dst=0
        )
    if op == Op.SCATTER:
        parts = list(floats(src, n * nbytes).chunk(n))
        return lambda: dist.scatter(
            floats(out, nbytes), parts if root else None, group=group, group_src=0
        )
    return lambda: dist.all_to_all_single(
        floats(out, n * nbytes), floats(src, n * nbytes), group=group
    )


@contextlib.contextmanager
def _forced(backend: PyCCLBackend, op: Op, algo: Algo) -> Iterator[None]:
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


def _gather(
    cpu: dist.ProcessGroupGloo, n: int, values: list[float]
) -> list[list[float]]:
    if not values:
        return [[] for _ in range(n)]
    mine = torch.tensor(values, dtype=torch.float64)
    out = [torch.empty_like(mine) for _ in range(n)]
    # pyrefly: ignore [missing-attribute]
    cpu.allgather([out], [mine]).wait()
    return [t.tolist() for t in out]


def _time(run: Callable[[], object], cpu: dist.ProcessGroupGloo) -> float:
    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(_ITERS):
            run()
    graph.replay()
    torch.cuda.synchronize()
    # pyrefly: ignore [missing-attribute]
    cpu.barrier().wait()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(_REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / (_REPLAYS * _ITERS)
