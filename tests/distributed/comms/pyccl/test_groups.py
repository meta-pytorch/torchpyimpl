# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist

from tests.distributed.comms.pyccl import _world
from tests.distributed.comms.pyccl.test_multinode import needs_net

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import Communicator
from torchpyimpl.distributed.comms.pyccl._groups import split_members, survivors
from torchpyimpl.distributed.comms.pyccl._multinode import (
    discover,
    MultiNodeCommunicator,
)


if TYPE_CHECKING:
    import pathlib


LONG = timedelta(seconds=60)
SCRATCH = 1 << 20
KINDS = (
    "local",
    "one_node",
    pytest.param("network", marks=needs_net),
)


def _make(kind: str, rank: int, size: int, store: dist.Store) -> Any:
    if kind == "local":
        return Communicator(
            store, rank, size, rank, scratch_bytes=SCRATCH, timeout=LONG
        )
    node = "node" if kind == "one_node" else f"node{rank}"
    return MultiNodeCommunicator(
        store, rank, size, rank, node=node, scratch_bytes=SCRATCH, timeout=LONG
    )


def _sum(comm: Any, ranks: list[int], n: int) -> bool:
    inputs = [T.make_input(T.Pattern.NORMAL, r, 8, n, torch.float32) for r in ranks]
    x = inputs[comm.rank].to(comm.device)
    comm.all_reduce(x)
    torch.cuda.synchronize()
    return T.first_bitwise_mismatch(x.cpu(), T.contract(inputs)) is None


def _split_worker(rank: int, size: int, store: dist.Store, kind: str) -> dict[str, Any]:
    comm = _make(kind, rank, size, store)
    swapped = comm.split(0, key=-rank)
    alone = comm.split(rank)
    nocolor = comm.split(None if rank == 0 else 7)
    if rank == 0:
        with pytest.raises(ValueError, match="color"):
            comm.split(-1)
        lone = None
    else:
        lone = comm.split(5)
    order = [size - 1 - r for r in range(size)]
    result = {
        "swapped": (swapped.rank, swapped.world_size),
        "swapped_sum": _sum(swapped, order, 4099),
        "alone": (alone.rank, alone.world_size),
        "alone_sum": _sum(alone, [rank], 513),
        "nocolor": None if nocolor is None else (nocolor.rank, nocolor.world_size),
        "parent_sum": _sum(comm, list(range(size)), 1000),
        "splits": comm.splits,
        "lone": None if lone is None else lone.world_size,
    }
    if nocolor is not None:
        result["nocolor_sum"] = _sum(nocolor, [rank], 77)
    src = swapped.window_empty(4096, torch.float32)
    dst = swapped.window_empty(4096, torch.float32)
    src.tensor.copy_(torch.full((4096,), float(rank + 1)))
    peer = 1 - swapped.rank
    swapped.put_signal(src.tensor, peer, dst, 0, signal=3)
    swapped.wait_signal([(peer, 3, 1)])
    torch.cuda.synchronize()
    result["put"] = float(dst.tensor[0]), float(dst.tensor[-1])
    swapped.deregister_window(src)
    swapped.deregister_window(dst)
    store.set(f"split-done/{rank}", "1")
    store.wait([f"split-done/{r}" for r in range(size)], LONG)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("kind", KINDS)
def test_split_orders_ranks_by_key_and_keeps_the_parent(
    kind: str, tmp_path: pathlib.Path
) -> None:
    results = _world.run(_split_worker, 2, tmp_path, kind)
    for rank, r in enumerate(results):
        assert r["swapped"] == [1 - rank, 2]
        assert r["alone"] == [0, 1]
        assert r["swapped_sum"] and r["alone_sum"] and r["parent_sum"]
        assert r["splits"] == 4
    assert results[0]["put"] == [2.0, 2.0]
    assert results[1]["put"] == [1.0, 1.0]
    assert results[1]["lone"] == 1
    assert results[0]["nocolor"] is None
    assert results[1]["nocolor"] == [0, 1]
    assert results[1]["nocolor_sum"]


def _shrink_worker(
    rank: int, size: int, store: dist.Store, kind: str, abort: bool
) -> dict[str, Any]:
    signals = dist.PrefixStore("shrink", store)
    comm = _make(kind, rank, size, store)
    if rank != 0:
        if not abort:
            signals.wait(["shrunk"], LONG)
            again = comm.split(0, key=rank)
            return {"again": _sum(again, list(range(size)), 333)}
        signals.wait(["done"], LONG)
        return {}
    if abort:
        comm.all_reduce(torch.ones(1 << 20, device=comm.device))
    child = comm.shrink([1], abort=abort)
    result = {
        "child": (child.rank, child.world_size),
        "sum": _sum(child, [0], 4099),
        "parent_error": None if comm.error() is None else str(comm.error()),
        "shrinks": comm.shrinks,
    }
    torch.cuda.synchronize()
    with pytest.raises(ValueError, match="is excluded"):
        child.shrink([0])
    if not abort:
        signals.set("shrunk", "1")
        again = comm.split(0, key=rank)
        result["again"] = _sum(again, list(range(size)), 333)
    signals.set("done", "1")
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_shrink_leaves_out_a_missing_peer(
    kind: str, abort: bool, tmp_path: pathlib.Path
) -> None:
    first, second = _world.run(_shrink_worker, 2, tmp_path, kind, abort)
    assert first["child"] == [0, 1]
    assert first["sum"]
    assert first["shrinks"] == 1
    if abort:
        assert "the communicator was aborted" in first["parent_error"]
    else:
        assert first["parent_error"] is None
        assert first["again"] and second["again"]


def _in_threads(size: int, fn: Any) -> list[Any]:
    with ThreadPoolExecutor(size) as pool:
        futures = [pool.submit(fn, r) for r in range(size)]
        return [f.result() for f in futures]


def test_split_members_groups_by_color_and_orders_by_key() -> None:
    store = dist.HashStore()
    colors = [1, 0, None, 1, 0, 1]
    keys = [5, 0, 0, 5, -1, 2]
    groups = _in_threads(
        6, lambda r: split_members(store, "s", r, 6, colors[r], keys[r])
    )
    assert groups == [[5, 0, 3], [4, 1], [], [5, 0, 3], [4, 1], [5, 0, 3]]


def test_split_rejects_a_negative_color() -> None:
    with pytest.raises(ValueError, match="color"):
        split_members(dist.HashStore(), "s", 0, 1, -1, 0)


def test_survivors_checks_the_excluded_ranks() -> None:
    assert survivors(5, 3, [1, 4, 1]) == [0, 2, 3]
    with pytest.raises(ValueError, match="at least one"):
        survivors(4, 0, [])
    with pytest.raises(ValueError, match=r"\[-1, 4\]"):
        survivors(4, 0, [4, -1])
    with pytest.raises(ValueError, match="is excluded"):
        survivors(4, 2, [2])


def test_nodes_of_different_sizes_use_one_node_for_each_rank() -> None:
    store = dist.HashStore()
    names = ["a", "a", "b"]
    topologies = _in_threads(3, lambda r: discover(store, "t", r, 3, names[r]))
    for t in topologies:
        assert t.nodes == ((0,), (1,), (2,))
        assert t.local_size == 1
    even = _in_threads(4, lambda r: discover(store, "e", r, 4, "ab"[r % 2]))
    assert even[0].nodes == ((0, 2), (1, 3))
