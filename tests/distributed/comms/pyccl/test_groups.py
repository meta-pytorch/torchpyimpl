# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Any, TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist

from tests.distributed.comms.pyccl import _world
from tests.distributed.comms.pyccl.test_multinode import needs_net

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import (
    Communicator,
    SHARED_FLAG_BYTES,
)
from torchpyimpl.distributed.comms.pyccl._groups import split_members, survivors
from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_P2P_CHUNK_BYTES,
    DEFAULT_P2P_QPS_PER_NIC,
    DEFAULT_RMA_QPS_PER_NIC,
    discover,
    link_plan,
    MultiNodeCommunicator,
)
from torchpyimpl.distributed.comms.pyccl._status import PycclError


if TYPE_CHECKING:
    import pathlib


LONG = timedelta(seconds=60)
SCRATCH = 1 << 20
RACE_SCRATCH = 4 << 20
RACE_DELAY_NS = 300_000_000
RACE_CHILD_NS = 100_000_000
RACE_START_S = 0.05
KINDS = (
    "local",
    "one_node",
    pytest.param("network", marks=needs_net),
)
NODE_KINDS = ("one_node", pytest.param("network", marks=needs_net))


def _make(
    kind: str, rank: int, size: int, store: dist.Store, scratch: int = SCRATCH
) -> Any:
    if kind == "local":
        return Communicator(
            store, rank, size, rank, scratch_bytes=scratch, timeout=LONG
        )
    node = "node" if kind == "one_node" else f"node{rank}"
    return MultiNodeCommunicator(
        store, rank, size, rank, node=node, scratch_bytes=scratch, timeout=LONG
    )


def _close(*comms: Any) -> None:
    for comm in comms:
        if isinstance(comm, MultiNodeCommunicator):
            comm.close()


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


def _collectives(comm: Any, ranks: list[int]) -> dict[str, bool]:
    w, me = comm.world_size, comm.rank
    result = {"sum": _sum(comm, ranks, 4099), "large_sum": _sum(comm, ranks, 3 << 18)}
    n = 70_001
    parts = [T.make_input(T.Pattern.NORMAL, r, 8, n, torch.float32) for r in ranks]
    out = torch.empty(w * n, device=comm.device)
    comm.all_gather(out, parts[me].to(comm.device))
    whole = [T.make_input(T.Pattern.NORMAL, r, 8, w * n, torch.float32) for r in ranks]
    mine = torch.empty(n, device=comm.device)
    comm.reduce_scatter(mine, whole[me].to(comm.device))
    torch.cuda.synchronize()
    slots = [x.view(w, n)[me] for x in whole]
    result["all_gather"] = torch.equal(out.cpu(), torch.cat(parts))
    result["reduce_scatter"] = (
        T.first_bitwise_mismatch(mine.cpu(), T.contract(slots)) is None
    )
    if w > 1:
        peer, source = (me + 1) % w, (me - 1) % w
        data = [
            T.make_input(T.Pattern.EXACT, r, 8, 300_001, torch.bfloat16) for r in ranks
        ]
        got = torch.empty(300_001, dtype=torch.bfloat16, device=comm.device)
        comm.batch_p2p([(data[me].to(comm.device), peer)], [(got, source)])
        torch.cuda.synchronize()
        result["ring"] = torch.equal(got.cpu(), data[source])
    return result


def _shared_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> dict[str, Any]:
    comm = _make(kind, rank, size, store)
    network = kind == "network"
    key = rank if network else -rank
    order = list(range(size)) if network else [size - 1 - r for r in range(size)]
    child = comm.split(0, key=key, share=True)
    grand = child.split(0, share=True)
    alone = None
    if network:
        with pytest.raises(ValueError, match="no NVLink communicator"):
            comm.split(rank, share=True)
        with pytest.raises(ValueError, match="same rail in the same node order"):
            comm.split(0, key=-rank, share=True)
    else:
        alone = comm.split(rank, share=True)
    with pytest.raises(NotImplementedError):
        child.recv_any(torch.empty(4, device=comm.device))
    result: dict[str, Any] = {
        "child": _collectives(child, order),
        "parent": _collectives(comm, list(range(size))),
        "grand": _collectives(grand, order),
    }
    if alone is not None:
        result["alone"] = _collectives(alone, [rank])
    src = child.window_empty(4096, torch.float32)
    dst = child.window_empty(4096, torch.float32)
    src.tensor.fill_(float(rank + 1))
    peer = 1 - child.rank
    child.put_signal(src.tensor, peer, dst, 0, signal=3)
    child.wait_signal([(peer, 3, 1)])
    torch.cuda.synchronize()
    result["put"] = float(dst.tensor[0])
    if network:
        result["one_transport"] = child.transport is comm.transport
        result["links"] = (len(comm._family.links), len(comm._family.rma))
    else:
        own = child if kind == "local" else child.local
        parent = comm if kind == "local" else comm.local
        result["flags_only"] = own._buffer.numel() == SHARED_FLAG_BYTES
        result["same_scratch"] = own._scratch_bases == parent._scratch_bases[::-1]
    _close(grand, child, alone, comm)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("kind", KINDS)
def test_shared_split_matches_the_contract(kind: str, tmp_path: pathlib.Path) -> None:
    results = _world.run(_shared_worker, 2, tmp_path, kind)
    for rank, r in enumerate(results):
        for group in ("child", "parent", "grand", "alone"):
            if group in r:
                assert all(r[group].values()), (rank, group, r[group])
        assert r["put"] == float(2 - rank)
        if kind == "network":
            assert r["one_transport"] and r["links"] == [1, 1]
        else:
            assert r["flags_only"] and r["same_scratch"]


def _race_worker(
    rank: int, size: int, store: dist.Store, kind: str, op: str, streams: str
) -> dict[str, bool]:
    comm = _make(kind, rank, size, store, RACE_SCRATCH)
    alone = comm.split(rank, share=True)
    lone = alone if kind == "local" else alone.local
    whole = comm if kind == "local" else comm.local
    n = RACE_SCRATCH // 2 // 4
    inputs = [
        T.make_input(T.Pattern.NORMAL, r, 8, n, torch.float32) for r in range(size)
    ]
    mine = T.make_input(T.Pattern.NORMAL, 10 + rank, 8, n, torch.float32)
    x, y = inputs[rank].to(comm.device), mine.to(comm.device)
    got = torch.empty(n, device=comm.device)
    splits = [n // size] * (size - 1) + [n - n // size * (size - 1)]

    if op == "all_reduce_ws":
        whole._algorithm = "two_shot_ws"

    def parent() -> None:
        if op in ("all_reduce", "all_reduce_ws"):
            comm.all_reduce(x)
        elif op == "all_to_allv":
            comm.all_to_allv(got, x, splits, splits)
        elif rank == 1:
            comm.send(x, 0)
        else:
            comm.recv(got, 1)

    side = torch.cuda.Stream(comm.device)
    main = torch.cuda.current_stream(comm.device)
    lone._debug_delay = (0, RACE_DELAY_NS if streams == "same" else RACE_CHILD_NS)
    if streams != "same" and rank == 0:
        whole._debug_delay = (1, RACE_DELAY_NS)
    with torch.cuda.stream(side if streams == "side" else main):
        alone.all_reduce(y.clone())
    parent()
    torch.cuda.synchronize()
    x.copy_(inputs[rank])
    got.zero_()
    if rank == 0:
        if streams == "same":
            alone.all_reduce(y)
            parent()
        else:
            parent()
            with torch.cuda.stream(side):
                alone.all_reduce(y)
            main.wait_stream(side)
        store.set("race/go", "1")
    else:
        store.wait(["race/go"], LONG)
        time.sleep(RACE_START_S)
        parent()
    torch.cuda.synchronize()
    result = {"child": torch.equal(y.cpu(), mine), "clean": comm.error() is None}
    if op in ("all_reduce", "all_reduce_ws"):
        result["parent"] = T.first_bitwise_mismatch(x.cpu(), T.contract(inputs)) is None
    elif op == "all_to_allv":
        start = sum(splits[:rank])
        want = torch.cat([i[start : start + splits[rank]] for i in inputs])
        result["parent"] = torch.equal(got.cpu(), want)
    elif rank == 0:
        result["parent"] = torch.equal(got.cpu(), inputs[1])
    _close(alone, comm)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("streams", ["same", "side", "fresh"])
@pytest.mark.parametrize("op", ["all_reduce", "all_reduce_ws", "send", "all_to_allv"])
@pytest.mark.parametrize("kind", ["local", "one_node"])
def test_shared_parent_waits_for_the_child(
    kind: str, op: str, streams: str, tmp_path: pathlib.Path
) -> None:
    results = _world.run(_race_worker, 2, tmp_path, kind, op, streams)
    for rank, r in enumerate(results):
        assert all(r.values()), (rank, r)


def _close_worker(
    rank: int, size: int, store: dist.Store, kind: str, parent_first: bool
) -> dict[str, Any]:
    comm = _make(kind, rank, size, store)
    child = comm.split(0, key=rank, share=True)
    ranks = list(range(size))
    before = _collectives(child, ranks)
    first, second = (comm, child) if parent_first else (child, comm)
    first.close()
    result = {"before": before, "after": _collectives(second, ranks)}
    result["open"] = len(comm._family.links)
    second.close()
    result["closed"] = len(comm._family.links) + len(comm._family.transports)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("parent_first", [True, False])
@pytest.mark.parametrize("kind", NODE_KINDS)
def test_shared_resources_live_until_the_last_close(
    kind: str, parent_first: bool, tmp_path: pathlib.Path
) -> None:
    results = _world.run(_close_worker, 2, tmp_path, kind, parent_first)
    for r in results:
        assert all(r["before"].values()) and all(r["after"].values()), r
        assert r["open"] == (1 if kind == "network" else 0)
        assert r["closed"] == 0


def _abort_worker(
    rank: int, size: int, store: dist.Store, kind: str, which: str
) -> dict[str, Any]:
    comm = _make(kind, rank, size, store)
    child = comm.split(0, key=rank, share=True)
    other = comm.split(0, key=rank)
    (child if which == "child" else comm).abort()
    result = {
        "parent": str(comm.error()),
        "child": str(child.error()),
        "other": other.error() is None and _sum(other, list(range(size)), 4099),
    }
    with pytest.raises(PycclError):
        child.all_reduce(torch.ones(8, device=child.device))
    fresh = _make(kind, rank, size, dist.PrefixStore("fresh", store))
    result["fresh"] = _sum(fresh, list(range(size)), 4099)
    _close(fresh, other, child, comm)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("which", ["child", "parent"])
@pytest.mark.parametrize("kind", KINDS)
def test_abort_stops_all_shared_communicators(
    kind: str, which: str, tmp_path: pathlib.Path
) -> None:
    results = _world.run(_abort_worker, 2, tmp_path, kind, which)
    for r in results:
        assert "the communicator was aborted" in r["parent"], r
        assert "the communicator was aborted" in r["child"], r
        assert r["other"] and r["fresh"], r


def _share_errors_worker(
    rank: int, size: int, store: dist.Store, kind: str
) -> dict[str, Any]:
    comm = _make(kind, rank, size, store)
    with pytest.raises(ValueError, match="same value of share"):
        comm.split(0, share=rank == 0)
    signals = dist.PrefixStore("share-errors", store)
    result: dict[str, Any] = {}
    if rank == 0:
        with pytest.raises(ValueError, match="shares its buffers already"):
            comm.shrink([1], share=True)
    child = comm.split(0, key=rank, share=True)
    if rank == 0:
        with pytest.raises(ValueError, match="abort=True"):
            comm.shrink([1], abort=True, share=True)
        shrunk = comm.shrink([1], share=True) if kind != "network" else None
        if shrunk is not None:
            result["shrunk"] = _collectives(shrunk, [0])
            _close(shrunk)
        signals.set("shrunk", "1")
    else:
        signals.wait(["shrunk"], LONG)
    result["parent"] = _sum(comm, list(range(size)), 4099)
    result["child"] = _sum(child, list(range(size)), 4099)
    _close(child, comm)
    return result


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.parametrize("kind", KINDS)
def test_share_gives_clear_errors(kind: str, tmp_path: pathlib.Path) -> None:
    first, second = _world.run(_share_errors_worker, 2, tmp_path, kind)
    assert first["parent"] and first["child"] and second["parent"] and second["child"]
    if kind != "network":
        assert all(first["shrunk"].values()), first


def test_link_plan_keeps_the_defaults_for_few_peers() -> None:
    defaults = (
        DEFAULT_P2P_QPS_PER_NIC,
        DEFAULT_P2P_CHUNK_BYTES,
        DEFAULT_RMA_QPS_PER_NIC,
    )
    for peers in (1, 2, 8, 12):
        plan = link_plan(peers, 2, link_qps=512, link_bytes=512 << 20)
        assert tuple(plan) == defaults, (peers, plan)


def test_link_plan_scales_with_the_peers() -> None:
    plan = link_plan(13, 2, link_qps=512, link_bytes=512 << 20)
    assert tuple(plan) == (7, 4 << 20, 3)
    assert 13 * 2 * (2 * plan.p2p_qps_per_nic + plan.rma_qps_per_nic) <= 512
    plan = link_plan(20, 2, link_qps=512, link_bytes=512 << 20)
    assert tuple(plan) == (4, 51 << 16, 2)
    assert 20 * 8 * plan.p2p_chunk_bytes <= 512 << 20
    plan = link_plan(120, 2, link_qps=512, link_bytes=512 << 20)
    assert tuple(plan) == (1, 512 << 10, 1)
    plan = link_plan(120, 1, link_qps=512, link_bytes=1 << 20)
    assert tuple(plan) == (1, 64 << 10, 1)


def test_link_plan_keeps_explicit_settings() -> None:
    plan = link_plan(
        120,
        2,
        link_qps=512,
        link_bytes=512 << 20,
        p2p_qps_per_nic=8,
        p2p_chunk_bytes=1 << 20,
        rma_qps_per_nic=2,
    )
    assert tuple(plan) == (8, 1 << 20, 2)
    plan = link_plan(1, 2, link_qps=4, link_bytes=8 << 20, rma_qps_per_nic=16)
    assert tuple(plan) == (1, 1 << 20, 16)
