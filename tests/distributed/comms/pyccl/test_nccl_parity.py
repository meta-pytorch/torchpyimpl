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


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_PATTERNS = [T.Pattern.NORMAL, T.Pattern.CANCEL, T.Pattern.EXACT, T.Pattern.SPECIAL]
_NUMEL = 1_000_003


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
    results = []
    for dtype_name, dtype in _DTYPES.items():
        for pattern in _PATTERNS:
            inputs = T.make_inputs(pattern, size, _NUMEL, dtype, seed=7)
            ref = T.reference(inputs)
            bound = T.sum_error_bound(inputs, torch.float32, dtype)
            ours = inputs[rank].to(device)
            nccl = inputs[rank].to(device)
            comm.all_reduce(ours)
            dist.all_reduce(nccl)
            ours_stats = T.error_stats(ours, ref, bound)
            nccl_stats = T.error_stats(nccl, ref)
            same = T.bits(ours.cpu()) == T.bits(nccl.cpu())
            same |= torch.isnan(ours.cpu()) & torch.isnan(nccl.cpu())
            results.append(
                {
                    "case": f"{pattern.value}/{dtype_name}",
                    "pyccl": dataclasses.asdict(ours_stats),
                    "nccl": dataclasses.asdict(nccl_stats),
                    "same_bits": float(same.double().mean()),
                }
            )
    dist.destroy_process_group()
    return results


def test_accuracy_is_at_least_that_of_nccl(tmp_path: pathlib.Path) -> None:
    per_rank = _world.run(_parity_worker, _world.world_size(), tmp_path)
    lines = [f"{'case':<16}{'ulp max/mean pyccl':>22}{'ulp max/mean nccl':>22}"]
    for cases in zip(*per_rank):
        for r in cases:
            ours, nccl = r["pyccl"], r["nccl"]
            assert ours["bound_violations"] == 0, r
            assert ours["nonfinite_mismatches"] == 0, r
            assert ours["max_ulp_error"] <= nccl["max_ulp_error"], r
            assert ours["mean_ulp_error"] <= nccl["mean_ulp_error"] * (1 + 1e-9), r
            assert ours["correctly_rounded"] >= nccl["correctly_rounded"], r
        r = cases[0]
        lines.append(
            f"{r['case']:<16}"
            f"{r['pyccl']['max_ulp_error']:>11.3f}/{r['pyccl']['mean_ulp_error']:<10.4f}"
            f"{r['nccl']['max_ulp_error']:>11.3f}/{r['nccl']['mean_ulp_error']:<10.4f}"
            f" same bits {r['same_bits']:.4f}"
        )
    print("\n".join(lines))
