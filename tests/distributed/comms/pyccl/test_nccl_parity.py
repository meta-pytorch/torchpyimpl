# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import Communicator, testing as T
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

_FLOATS = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.float64,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
_INTS = (torch.int8, torch.uint8, torch.int32, torch.int64)
_NO_NCCL_PREMUL = (torch.float8_e4m3fn, torch.float8_e5m2)
_NCCL_SATURATES = (torch.float8_e5m2,)
_PATTERNS = (T.Pattern.NORMAL, T.Pattern.CANCEL, T.Pattern.EXACT, T.Pattern.SPECIAL)
_NUMEL = 1_000_003
_FACTOR = 1 / 3
_EXACT_OPS = (ReduceOp.MIN, ReduceOp.MAX)
_SCALED = (ReduceOp.AVG, ReduceOp.PREMUL_SUM)


def _nccl_op(op: ReduceOp) -> Any:
    if op is ReduceOp.PREMUL_SUM:
        return dist._make_nccl_premul_sum(_FACTOR)
    return getattr(dist.ReduceOp, op.name)


def _factor(op: ReduceOp) -> float | None:
    return _FACTOR if op is ReduceOp.PREMUL_SUM else None


def _as_nccl(x: torch.Tensor) -> torch.Tensor:
    if x.dtype not in _NCCL_SATURATES:
        return x
    top = torch.finfo(x.dtype).max
    return x.float().clamp(-top, top).to(x.dtype)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.cpu(), b.cpu()
    same = T.bits(a) == T.bits(b)
    if a.dtype.is_floating_point:
        same |= torch.isnan(a) & torch.isnan(b)
    return float(same.double().mean())


def _accuracy(
    case: str,
    inputs: list[torch.Tensor],
    op: ReduceOp,
    ours: torch.Tensor,
    nccl: torch.Tensor,
) -> dict[str, Any]:
    factor = _factor(op)
    keep = ~T.sum_overflows(inputs) if op in _SCALED else slice(None)
    ref = T.reference(inputs, op, factor)[keep]
    bound = T.error_bound(inputs, op, factor)[keep]
    return {
        "case": case,
        "kind": "bitwise" if op in _EXACT_OPS else "accuracy",
        "pyccl": dataclasses.asdict(T.error_stats(ours.cpu()[keep], ref, bound)),
        "nccl": dataclasses.asdict(T.error_stats(nccl.cpu()[keep], ref)),
        "same_bits": _same_bits(_as_nccl(ours), nccl),
    }


def _bitwise(case: str, ours: torch.Tensor, nccl: torch.Tensor) -> dict[str, Any]:
    return {"case": case, "kind": "bitwise", "same_bits": _same_bits(ours, nccl)}


def _reductions(
    comm: Communicator, rank: int, size: int, device: torch.device
) -> list[dict[str, Any]]:
    results = []
    for dtype in _FLOATS:
        for op in ReduceOp:
            if op is ReduceOp.PREMUL_SUM and dtype in _NO_NCCL_PREMUL:
                continue
            patterns = (
                _PATTERNS
                if op is ReduceOp.SUM
                else (T.Pattern.NORMAL, T.Pattern.SPECIAL)
            )
            for pattern in patterns:
                inputs = T.make_inputs(pattern, size, _NUMEL, dtype, seed=7)
                ours = inputs[rank].to(device)
                nccl = inputs[rank].to(device)
                comm.all_reduce(ours, op, factor=_factor(op))
                dist.all_reduce(nccl, op=_nccl_op(op))
                name = f"all_reduce/{op.name}/{dtype}/{pattern.value}"
                results.append(_accuracy(name, inputs, op, ours, nccl))
    for dtype in _INTS:
        for op in ReduceOp:
            if op is ReduceOp.PREMUL_SUM:
                continue
            inputs = T.make_inputs(T.Pattern.NORMAL, size, _NUMEL, dtype, seed=7)
            ours = inputs[rank].to(device)
            nccl = inputs[rank].to(device)
            comm.all_reduce(ours, op)
            dist.all_reduce(nccl, op=_nccl_op(op))
            results.append(_bitwise(f"all_reduce/{op.name}/{dtype}", ours, nccl))
    for dtype in (torch.bfloat16, torch.float32):
        for op in (ReduceOp.SUM, ReduceOp.AVG, ReduceOp.MAX):
            n = _NUMEL // size
            inputs = T.make_inputs(T.Pattern.NORMAL, size, n * size, dtype, seed=3)
            ours = torch.empty(n, dtype=dtype, device=device)
            nccl = torch.empty(n, dtype=dtype, device=device)
            comm.reduce_scatter(ours, inputs[rank].to(device), op)
            dist.reduce_scatter_tensor(nccl, inputs[rank].to(device), op=_nccl_op(op))
            parts = [x[rank * n : (rank + 1) * n] for x in inputs]
            name = f"reduce_scatter/{op.name}/{dtype}"
            results.append(_accuracy(name, parts, op, ours, nccl))
            root = size - 1
            ours = inputs[rank][:n].to(device)
            nccl = inputs[rank][:n].to(device)
            comm.reduce(ours, root, op)
            dist.reduce(nccl, dst=root, op=_nccl_op(op))
            if rank == root:
                parts = [x[:n] for x in inputs]
                name = f"reduce/{op.name}/{dtype}"
                results.append(_accuracy(name, parts, op, ours, nccl))
    return results


def _movements(
    comm: Communicator, rank: int, size: int, device: torch.device
) -> list[dict[str, Any]]:
    results = []
    root = size - 1
    peer = (rank + 1) % size
    source = (rank - 1) % size
    for dtype in (torch.bfloat16, torch.int8, torch.float32):
        for n in (1, 37, 100_003):
            x = T.make_input(T.Pattern.NORMAL, rank, size, n * size, dtype, seed=n)
            x = x.to(device)
            small = x[:n].contiguous()
            name = f"{dtype}/n={n}"

            ours = torch.empty(n * size, dtype=dtype, device=device)
            nccl = torch.empty_like(ours)
            comm.all_gather(ours, small)
            dist.all_gather_into_tensor(nccl, small)
            results.append(_bitwise(f"all_gather/{name}", ours, nccl))

            ours = torch.empty(n * size, dtype=dtype, device=device)
            nccl = torch.empty_like(ours)
            comm.all_to_all(ours, x)
            dist.all_to_all_single(nccl, x)
            results.append(_bitwise(f"all_to_all/{name}", ours, nccl))

            ours = small.clone()
            nccl = small.clone()
            comm.broadcast(ours, root)
            dist.broadcast(nccl, src=root)
            results.append(_bitwise(f"broadcast/{name}", ours, nccl))

            ours = torch.empty(n * size, dtype=dtype, device=device)
            parts = list(torch.empty_like(ours).chunk(size))
            comm.gather(ours if rank == root else None, small, root)
            dist.gather(small, parts if rank == root else None, dst=root)
            if rank == root:
                results.append(_bitwise(f"gather/{name}", ours, torch.cat(parts)))

            ours = torch.empty(n, dtype=dtype, device=device)
            nccl = torch.empty_like(ours)
            comm.scatter(ours, x if rank == root else None, root)
            dist.scatter(nccl, list(x.chunk(size)) if rank == root else None, src=root)
            results.append(_bitwise(f"scatter/{name}", ours, nccl))

            ours = torch.empty(n, dtype=dtype, device=device)
            nccl = torch.empty_like(ours)
            comm.batch_p2p([(small, peer)], [(ours, source)])
            works = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, small, peer),
                    dist.P2POp(dist.irecv, nccl, source),
                ]
            )
            for work in works:
                work.wait()
            results.append(_bitwise(f"send_recv/{name}", ours, nccl))
    return results


def _parity_worker(rank: int, size: int, store: dist.Store) -> list[dict[str, Any]]:
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("nccl", store),
        rank=rank,
        world_size=size,
        device_id=device,
    )
    comm = Communicator(dist.PrefixStore("pyccl", store), rank, size, device)
    results = _reductions(comm, rank, size, device) + _movements(
        comm, rank, size, device
    )
    dist.destroy_process_group()
    return results


@pytest.mark.timeout(300)
def test_results_match_nccl_or_are_more_accurate(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_parity_worker, _world.world_size(), tmp_path)
    lines = [f"{'case':<44}{'ulp max/mean pyccl':>22}{'ulp max/mean nccl':>22}"]
    for rank, results in enumerate(per_rank):
        for r in results:
            if r["kind"] == "bitwise":
                assert r["same_bits"] == 1.0, (rank, r)
                continue
            ours, nccl = r["pyccl"], r["nccl"]
            assert ours["bound_violations"] == 0, (rank, r)
            assert ours["nonfinite_mismatches"] <= nccl["nonfinite_mismatches"], r
            assert ours["max_ulp_error"] <= nccl["max_ulp_error"], (rank, r)
            assert ours["mean_ulp_error"] <= nccl["mean_ulp_error"] * (1 + 1e-9), r
            assert ours["correctly_rounded"] >= nccl["correctly_rounded"], (rank, r)
            if rank == 0:
                lines.append(
                    f"{r['case']:<44}"
                    f"{ours['max_ulp_error']:>11.4g}/{ours['mean_ulp_error']:<10.4g}"
                    f"{nccl['max_ulp_error']:>11.4g}/{nccl['mean_ulp_error']:<10.4g}"
                    f" same bits {r['same_bits']:.4f}"
                )
    print("\n".join(lines))
