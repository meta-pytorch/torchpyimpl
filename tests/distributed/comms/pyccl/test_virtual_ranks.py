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
from torchpyimpl.distributed.comms.pyccl.algorithms import _common, one_shot, two_shot
from torchpyimpl.distributed.comms.pyccl.device.sync import flag_slots


pytestmark = [pytest.mark.gpu]

_SCRATCH = 256 << 10
_TIMEOUT_NS = 30_000_000_000
_ALGORITHMS = ("one_shot", "two_shot")
_DELAY_PHASES = {"one_shot": (-1, 0, 1), "two_shot": (-1, 0, 1, 2)}


class _VirtualWorld:
    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.flags = torch.zeros(
            world_size, flag_slots(world_size), dtype=torch.int32, device="cuda"
        )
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

    def precompile(self, dtype: torch.dtype, vec: int) -> None:
        for algo in _ALGORITHMS:
            for phase in _DELAY_PHASES[algo]:
                self._kernel(algo, dtype, vec, phase)

    def _kernel(self, algo: str, dtype: torch.dtype, vec: int, phase: int) -> Any:
        module = one_shot if algo == "one_shot" else two_shot
        return module.kernel(self.world_size, dtype, vec, True, phase, 0)

    def all_reduce(
        self,
        xs: list[torch.Tensor],
        algo: str,
        vec: int,
        delays: list[tuple[int, int]],
    ) -> None:
        n_vec = xs[0].numel() // vec
        w = self.world_size
        if algo == "one_shot":
            blocks, extra = one_shot.blocks(n_vec), ()
        else:
            blocks, extra = two_shot.blocks(n_vec, w), (two_shot.segment(n_vec, w),)
            assert two_shot.scratch_vectors(n_vec, w) * 16 <= _SCRATCH
        assert blocks * w <= self.sms, "the virtual ranks must fit on the GPU"
        ready = torch.cuda.Event()
        ready.record()
        for r, stream in enumerate(self.streams):
            stream.wait_event(ready)
            kernel = self._kernel(algo, xs[r].dtype, vec, delays[r][0])
            ptr = xs[r].data_ptr()
            kernel(
                ptr,
                ptr,
                int(self.scratch_table.data_ptr()),
                int(self.flag_table.data_ptr()),
                r,
                n_vec,
                *extra,
                _TIMEOUT_NS,
                delays[r][1],
                blocks,
                stream.cuda_stream,
            )
        for stream in self.streams:
            torch.cuda.current_stream().wait_stream(stream)


def _contract_worker(
    rank: int, size: int, store: dist.Store, world_size: int
) -> list[dict[str, Any]]:
    world = _VirtualWorld(world_size)
    for dtype in _common.CUTE_DTYPES:
        world.precompile(dtype, _common.VEC_BYTES // dtype.itemsize)
        world.precompile(dtype, 1)
    results = []
    for algo in _ALGORITHMS:
        for dtype in _common.CUTE_DTYPES:
            full_vec = _common.VEC_BYTES // dtype.itemsize
            for pattern in T.Pattern:
                for numel, vec in ((12_288, full_vec), (12_296, full_vec), (37, 1)):
                    inputs = T.make_inputs(
                        pattern, world_size, numel, dtype, seed=numel
                    )
                    xs = [_world.guarded(x, "cuda") for x in inputs]
                    world.all_reduce(xs, algo, vec, [_common.NO_DELAY] * world_size)
                    torch.cuda.synchronize()
                    expected = T.fp32_accumulated_sum(inputs)
                    checks = [_world.compare(x, expected) for x in xs]
                    results.append(
                        {
                            "case": f"{algo}/W={world_size}/{pattern.value}/{dtype}"
                            f"/n={numel}",
                            "mismatches": [
                                c["mismatch"] if _world.guards_intact(x) else "guard"
                                for c, x in zip(checks, xs)
                            ],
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
    world.precompile(torch.bfloat16, 8)
    rng = random.Random(world_size)
    sizes = [12_288, 4096, 8000, 12_296]
    pending = []
    for i in range(iters):
        algo = _ALGORITHMS[rng.randrange(2)]
        inputs = T.make_inputs(
            T.Pattern.NORMAL, world_size, sizes[i % len(sizes)], torch.bfloat16, seed=i
        )
        delays = [
            (rng.choice(_DELAY_PHASES[algo]), rng.randrange(0, 200_000))
            for _ in range(world_size)
        ]
        xs = [_world.guarded(x, "cuda") for x in inputs]
        world.all_reduce(xs, algo, 8, delays)
        pending.append((inputs, xs))
    torch.cuda.synchronize()
    return [
        [_world.compare(x, T.fp32_accumulated_sum(inputs))["mismatch"] for x in xs]
        for inputs, xs in pending
    ]


@pytest.mark.parametrize("world_size", [3, 4])
def test_virtual_ranks_with_injected_delays(
    world_size: int, tmp_path: pathlib.Path
) -> None:
    (results,) = _world.run(_stress_worker, 1, tmp_path, world_size, 80)
    bad = [(i, m) for i, ms in enumerate(results) for m in ms if m is not None]
    assert not bad, bad[:3]
