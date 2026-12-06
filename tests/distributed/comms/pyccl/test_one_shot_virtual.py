# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import random
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl.algorithms import one_shot
from torchpyimpl.distributed.comms.pyccl.device.sync import flag_slots


pytestmark = [pytest.mark.gpu]

_SCRATCH = 64 << 10
_TIMEOUT_MS = 30_000


class _VirtualWorld:
    def __init__(self, world_size: int) -> None:
        slots = flag_slots(world_size, one_shot.PHASES, one_shot.MAX_BLOCKS)
        self.world_size = world_size
        self.flags = torch.zeros(world_size, slots, dtype=torch.int32, device="cuda")
        self.scratch = torch.empty(
            world_size, _SCRATCH, dtype=torch.uint8, device="cuda"
        )
        self.flag_table = torch.tensor(
            [int(f.data_ptr()) for f in self.flags], dtype=torch.int64, device="cuda"
        )
        self.scratch_table = torch.tensor(
            [int(s.data_ptr()) for s in self.scratch], dtype=torch.int64, device="cuda"
        )
        self.streams = [torch.cuda.Stream() for _ in range(world_size)]
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count

    def all_reduce(
        self, xs: list[torch.Tensor], vec: int, delays: list[tuple[int, int]]
    ) -> None:
        blocks = -(-xs[0].numel() // vec // one_shot.THREADS)
        if blocks * self.world_size > self.sms:
            raise ValueError("the virtual ranks must fit on the GPU at the same time")
        ready = torch.cuda.Event()
        ready.record()
        for r, stream in enumerate(self.streams):
            stream.wait_event(ready)
            with torch.cuda.stream(stream):
                one_shot.one_shot_all_reduce(
                    xs[r],
                    xs[r],
                    self.scratch_table,
                    self.flag_table,
                    r,
                    self.world_size,
                    vec,
                    _TIMEOUT_MS,
                    delays[r],
                )
        for stream in self.streams:
            torch.cuda.current_stream().wait_stream(stream)


def _run_case(
    world: _VirtualWorld,
    inputs: list[torch.Tensor],
    vec: int,
    delays: list[tuple[int, int]] | None = None,
) -> list[torch.Tensor]:
    xs = [x.cuda() for x in inputs]
    world.all_reduce(xs, vec, delays or [one_shot.NO_DELAY] * world.world_size)
    return xs


def _contract_worker(
    rank: int, size: int, store: dist.Store, world_size: int
) -> list[dict[str, Any]]:
    world = _VirtualWorld(world_size)
    for dtype in one_shot.CUTE_DTYPES:
        one_shot.precompile(world_size, dtype, 0)
    results = []
    for dtype in one_shot.CUTE_DTYPES:
        full_vec = one_shot.VEC_BYTES // dtype.itemsize
        for pattern in T.Pattern:
            for numel, vec in ((12_288, full_vec), (37, 1)):
                inputs = T.make_inputs(pattern, world_size, numel, dtype, seed=numel)
                expected = T.fp32_accumulated_sum(inputs)
                outs = _run_case(world, inputs, vec)
                torch.cuda.synchronize()
                checks = [_world.compare(o, expected) for o in outs]
                results.append(
                    {
                        "case": f"W={world_size}/{pattern.value}/{dtype}/n={numel}",
                        "mismatches": [c["mismatch"] for c in checks],
                        "digests": len({c["digest"] for c in checks}),
                    }
                )
    return results


@pytest.mark.parametrize("world_size", [2, 3, 4, 5, 8])
def test_virtual_ranks_match_the_contract(
    world_size: int, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_contract_worker, 1, tmp_path, world_size)
    for r in results:
        assert all(m is None for m in r["mismatches"]), r
        assert r["digests"] == 1, r


def _stress_worker(
    rank: int, size: int, store: dist.Store, world_size: int, iters: int
) -> list[Any]:
    world = _VirtualWorld(world_size)
    for phase in (-1, 0, 1):
        one_shot._compiled(world_size, torch.bfloat16, 8, True, phase, 0)
    rng = random.Random(world_size)
    sizes = [12_288, 4096, 8000]
    pending = []
    for i in range(iters):
        inputs = T.make_inputs(
            T.Pattern.NORMAL, world_size, sizes[i % 3], torch.bfloat16, seed=i
        )
        delays = [
            (rng.choice([-1, 0, 1]), rng.randrange(0, 200_000))
            for _ in range(world_size)
        ]
        pending.append((inputs, _run_case(world, inputs, 8, delays)))
    torch.cuda.synchronize()
    return [
        [_world.compare(o, T.fp32_accumulated_sum(inputs))["mismatch"] for o in outs]
        for inputs, outs in pending
    ]


@pytest.mark.parametrize("world_size", [3, 4])
def test_virtual_ranks_with_injected_delays(
    world_size: int, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_stress_worker, 1, tmp_path, world_size, 60)
    bad = [(i, m) for i, ms in enumerate(results) for m in ms if m is not None]
    assert not bad, bad[:3]
