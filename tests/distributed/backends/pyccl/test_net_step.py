# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path
from tests.distributed.symmetric_memory.test_net import _net_ready, _spec

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.backends.pyccl.kernels._reduce import sum_reduction
from torchpyimpl.distributed.backends.pyccl.kernels.net import (
    COUNTERS,
    Layout,
    LOOKAHEAD,
    NetStep,
    queue_count,
    SETS,
)


pytestmark = [pytest.mark.multi_gpu]

_SLOT = 256 << 10
_PARTS = SETS + LOOKAHEAD + 2
_OPS = 2
_TIMEOUT_NS = 60 * 10**9


def _sizes() -> list[int]:
    sizes = [_SLOT // 2 + 48 if i % 3 == 1 else _SLOT for i in range(_PARTS - 1)]
    return [*sizes, 16]


def _input(
    rank: int, op: int, part: int, nbytes: int, dtype: torch.dtype
) -> torch.Tensor:
    gen = torch.Generator().manual_seed((op * _PARTS + part) * 8 + rank)
    return torch.randn(nbytes // dtype.itemsize, generator=gen).to(dtype)


def _oracle(
    ws: int, op: int, part: int, nbytes: int, dtype: torch.dtype
) -> torch.Tensor:
    acc = _input(0, op, part, nbytes, dtype).float()
    for rank in range(1, ws):
        acc = acc + _input(rank, op, part, nbytes, dtype).float()
    return acc.to(dtype)


@dist_worker
def _parts(rank: int, ws: int, dtype: torch.dtype, lookahead: int) -> None:
    group = dist.group.WORLD
    assert group is not None
    layout = Layout(_SLOT, ws)
    buf = symm_mem.empty(layout.nbytes, dtype=torch.uint8, device="cuda")
    hdl = symm_mem.rendezvous(buf, group)
    table = symm_mem.connect(hdl, group, _spec())
    counters = torch.zeros(COUNTERS, dtype=torch.int64, device="cuda")
    abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    error = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    step = NetStep(
        table.ptr,
        table.state_ptr,
        counters.data_ptr(),
        hdl.buffer_ptr,
        layout,
        rank,
        table.queues_per_peer,
        abort_flag.data_ptr(),
        error.data_ptr(),
        rank,
    )
    kind = sum_reduction(dtype).kind
    stream = torch.cuda.current_stream().cuda_stream
    sizes = _sizes()
    count = queue_count(sizes[0], step.queues)
    staging = buf[layout.staging : layout.staging + _SLOT]
    result = buf[layout.result : layout.result + _SLOT]
    for op in range(_OPS):
        inputs = [
            _input(rank, op, i, n, dtype).cuda().view(torch.uint8)
            for i, n in enumerate(sizes)
        ]
        outs: list[torch.Tensor] = []

        def finish(i: int, keep: int) -> None:
            step.wait(count, keep, stream, _TIMEOUT_NS)
            step.reduce(sizes[i], kind, stream)
            outs.append(result[: sizes[i]].clone())

        for i, n in enumerate(sizes):
            staging[:n].copy_(inputs[i])
            step.stage(n, stream)
            step.post(n, count, stream, _TIMEOUT_NS)
            if i >= lookahead:
                finish(i - lookahead, lookahead)
        for i in range(max(0, len(sizes) - lookahead), len(sizes)):
            finish(i, len(sizes) - 1 - i)
        torch.cuda.synchronize()
        assert int(error[0]) == 0, error.tolist()
        for i, out in enumerate(outs):
            want = _oracle(ws, op, i, sizes[i], dtype)
            assert torch.equal(out.view(dtype).cpu(), want), (op, i, sizes[i])
    dist.barrier(group=group)
    table.close()


@pytest.mark.parametrize("lookahead", [0, LOOKAHEAD])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_parts_sum_in_domain_order(dtype: torch.dtype, lookahead: int) -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    ws = min(torch.cuda.device_count(), 4)
    mp.spawn(_parts, args=(ws, store_path(), dtype, lookahead), nprocs=ws)
