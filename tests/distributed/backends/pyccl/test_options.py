# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import copy
import os
from datetime import timedelta
from typing import Any

import _backend_world as _world
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.backends.pyccl import PycclBackend, PycclOptions, register
from torchpyimpl.distributed.backends.pyccl._options import SETTINGS
from torchpyimpl.distributed.comms.pyccl import _multinode as M, _one_sided as O
from torchpyimpl.distributed.comms.pyccl._communicator import DEFAULT_SCRATCH_BYTES


OPTIONS: dict[str, int] = {
    "scratch_bytes": 8 << 20,
    "net_chunk_bytes": 2 << 20,
    "net_lag": 2,
    "ll_bytes": 64 << 10,
    "p2p_chunk_bytes": 1 << 20,
    "p2p_qps_per_nic": 2,
    "part_bytes": 8 << 20,
    "signals": 8,
    "rma_qps_per_nic": 2,
}
DEFAULTS: dict[str, Any] = {
    "scratch_bytes": DEFAULT_SCRATCH_BYTES,
    "net_chunk_bytes": M.DEFAULT_NET_CHUNK_BYTES,
    "net_lag": M.DEFAULT_NET_LAG,
    "ll_bytes": M.DEFAULT_LL_BYTES,
    "p2p_chunk_bytes": M.DEFAULT_P2P_CHUNK_BYTES,
    "p2p_qps_per_nic": M.DEFAULT_P2P_QPS_PER_NIC,
    "part_bytes": M.PART_BYTES,
    "signals": O.DEFAULT_SIGNALS,
    "rma_qps_per_nic": O.DEFAULT_RMA_QPS_PER_NIC,
}
BAD: list[tuple[str, Any, type[Exception], str]] = [
    ("scratch_bytes", 16, ValueError, r"scratch_bytes must be in the range \[32, "),
    ("scratch_bytes", 2 << 30, ValueError, "scratch_bytes must be in the range"),
    ("net_chunk_bytes", 0, ValueError, "net_chunk_bytes must be 1 or more, got 0"),
    ("net_lag", 0, ValueError, "net_lag must be 1 or more, got 0"),
    ("ll_bytes", 100, ValueError, "ll_bytes must be a multiple of 16, got 100"),
    ("p2p_chunk_bytes", -1, ValueError, "p2p_chunk_bytes must be 1 or more"),
    ("p2p_qps_per_nic", 0, ValueError, "p2p_qps_per_nic must be 1 or more"),
    ("part_bytes", 0, ValueError, "part_bytes must be 1 or more"),
    ("signals", 0, ValueError, "signals must be 1 or more"),
    (
        "rma_qps_per_nic",
        17,
        ValueError,
        r"rma_qps_per_nic must be in the range \[1, 16\]",
    ),
    ("signals", 2.0, TypeError, "signals must be an int, got 2.0"),
    ("net_lag", True, TypeError, "net_lag must be an int, got True"),
    ("node", "", ValueError, "node must be None or a node name"),
]


def test_options_have_the_library_defaults() -> None:
    options = PycclOptions()
    assert PycclBackend.Options is PycclOptions
    assert options.backend == "pyccl"
    assert options.settings() == {**DEFAULTS, "node": None}
    assert set(SETTINGS) == set(DEFAULTS)
    copied = copy.copy(PycclOptions(**OPTIONS, node="a"))
    assert type(copied) is PycclOptions
    assert copied.settings() == {**OPTIONS, "node": "a"}


@pytest.mark.parametrize(("name", "value", "error", "text"), BAD)
def test_options_reject_bad_values(
    name: str, value: Any, error: type[Exception], text: str
) -> None:
    with pytest.raises(error, match=text):
        PycclOptions(**{name: value})
    options = PycclOptions()
    setattr(options, name, value)
    with pytest.raises(error, match=text):
        options.settings()


def _settings(group: dist.ProcessGroup, dev: torch.device) -> dict[str, Any]:
    backend = group._get_backend(dev)
    assert isinstance(backend, PycclBackend)
    assert isinstance(backend.options, PycclOptions)
    used = backend.communicator._settings
    mine = backend.options.settings()
    assert {k: used[k] for k in SETTINGS} == {k: mine[k] for k in SETTINGS}
    return {k: mine[k] for k in SETTINGS}


def _check(
    group: dist.ProcessGroup, dev: torch.device, want: dict[str, Any], what: str
) -> None:
    assert _settings(group, dev) == want, what
    n = group.size()
    x = torch.full((1000,), float(group.rank() + 1), device=dev)
    dist.all_reduce(x, group=group)
    assert torch.equal(x.cpu(), torch.full((1000,), float(n * (n + 1) // 2))), what


@_world.pyccl_worker
def _inherit_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    every = list(range(size))
    world = dist.group.WORLD
    _check(world, dev, OPTIONS, "default group")
    comm = world._get_backend(dev).communicator
    if comm.nodes > 1:
        assert comm.layout.slots == 2 * OPTIONS["net_lag"] + 2
        assert comm.layout.ll_cap == OPTIONS["ll_bytes"]
    else:
        assert comm.local._scratch_bytes == OPTIONS["scratch_bytes"]

    child = dist.split_group(split_ranks=[every], timeout=timedelta(seconds=77))
    assert child is not None
    _check(child, dev, OPTIONS, "split_group")
    assert child._get_backend(dev).options._timeout == timedelta(seconds=77)
    assert child._get_backend(dev).communicator._timeout_ns == 77 * 10**9

    other = {"scratch_bytes": 4 << 20, "signals": 4, "net_lag": 3}
    override = dist.split_group(split_ranks=[every], pg_options=PycclOptions(**other))
    assert override is not None
    _check(override, dev, {**DEFAULTS, **other}, "split_group with pg_options")
    grandchild = dist.split_group(override, split_ranks=[every])
    assert grandchild is not None
    _check(grandchild, dev, {**DEFAULTS, **other}, "split of a split")

    _check(dist.new_group(every), dev, OPTIONS, "new_group")
    lagged = dist.new_group(every, pg_options=PycclOptions(net_lag=3))
    _check(lagged, dev, {**DEFAULTS, "net_lag": 3}, "new_group with pg_options")
    with pytest.raises(TypeError, match="takes PycclBackend.Options as pg_options"):
        dist.new_group(every, pg_options=dist.ProcessGroupNCCL.Options())


@pytest.mark.gpu
@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_groups_use_and_inherit_the_options(nodes: int) -> None:
    _world.spawn(_inherit_worker, nodes=nodes, options=OPTIONS, timeout=_world.SHORT)


def _mismatch_worker(rank: int, size: int, port: int) -> None:
    os.environ["LOCAL_RANK"] = str(rank)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    register()
    store = dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=60)
    )
    by_rank = [(r + 1) << 20 for r in range(size)]
    with pytest.raises(ValueError, match=rf"scratch_bytes by rank: \[{by_rank[0]}, "):
        dist.init_process_group(
            "pyccl",
            store=store,
            rank=rank,
            world_size=size,
            device_id=device,
            pg_options=PycclOptions(scratch_bytes=by_rank[rank]),
        )
    store.set(f"done/{rank}", "1")
    store.wait([f"done/{r}" for r in range(size)])


@pytest.mark.gpu
@pytest.mark.multi_gpu
def test_ranks_with_different_options_get_an_error() -> None:
    size = _world.world_size()
    mp.spawn(_mismatch_worker, args=(size, _world._free_port()), nprocs=size, join=True)
