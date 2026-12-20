# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.distributed._dist_worker import dist_worker, store_path

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.symmetric_memory import _net


def _net_ready() -> str:
    try:
        from torch.distributed import _ibverbs
    except ImportError:
        return "requires torch.distributed._ibverbs"
    if not _ibverbs.is_available():
        return f"requires ibverbs: {_ibverbs.unavailable_reason()}"
    if not _ibverbs.nearest_devices(0):
        return "requires an RDMA device with an active port"
    return ""


def _spec() -> _net.NetSpec:
    gid = os.environ.get("TORCHPYIMPL_NET_TEST_GID_INDEX")
    return _net.NetSpec(
        domain_size=1,
        traffic_class=int(os.environ.get("TORCHPYIMPL_NET_TEST_TC", "0")),
        gid_index=None if gid is None else int(gid),
    )


def test_topology_groups_ranks_by_host() -> None:
    topo = _net.topology(["a", "a", "b", "b"], 3, None)
    assert (topo.num_domains, topo.domain_size, topo.domain, topo.rail) == (2, 2, 1, 1)
    assert topo.rail_peer(0) == 1
    assert topo.peer_domains() == [0]


def test_topology_accepts_a_smaller_domain_size() -> None:
    topo = _net.topology(["a", "a", "a", "a"], 2, 1)
    assert (topo.num_domains, topo.domain, topo.rail) == (4, 2, 0)
    assert topo.peer_domains() == [0, 1, 3]


def test_topology_rejects_a_domain_on_two_hosts() -> None:
    with pytest.raises(ValueError, match="not on one host"):
        _net.topology(["a", "b", "a", "b"], 0, None)


@pytest.mark.parametrize(
    "hosts", [["a", "b", "b", "b"], ["a", "a", "b", "b", "b", "b"]]
)
def test_topology_rejects_hosts_with_different_rank_counts(hosts: list[str]) -> None:
    with pytest.raises(ValueError, match="different numbers of ranks"):
        _net.topology(hosts, 0, None)


def test_topology_rejects_a_size_that_does_not_divide() -> None:
    with pytest.raises(ValueError, match="does not divide"):
        _net.topology(["a", "a", "a"], 0, 2)


@dist_worker
def _connect_worker(rank: int, world_size: int) -> None:
    group = dist.group.WORLD
    assert group is not None
    buf = symm_mem.empty(1 << 20, dtype=torch.uint8, device="cuda")
    hdl = symm_mem.rendezvous(buf, group)
    table = symm_mem.connect(hdl, group, _spec())
    bases: list[object] = [None] * world_size
    dist.all_gather_object(bases, hdl.buffer_ptr, group=group)
    assert table.topology.num_domains == world_size
    assert table.rows == (world_size - 1) * table.queues_per_peer
    fields = table.table.cpu()
    for row in range(table.rows):
        peer = table.peer_of(row)
        assert peer != rank
        assert fields[row, _net.REMOTE] == bases[peer]
        assert fields[row, _net.LOCAL] == hdl.buffer_ptr
        assert fields[row, _net.RKEY] != 0
        assert fields[row, _net.QPN] != 0
        num = int(fields[row, _net.SQ_NUM])
        assert num > 0
        assert num & (num - 1) == 0
        assert fields[row, _net.SQ_MASK] == num - 1
    assert torch.equal(table.table.cpu(), table.fields)
    assert (table.state.cpu()[: table.rows, _net.RQ_PI] > 0).all()
    table.close()
    assert table.closed
    table.close()


@pytest.mark.multi_gpu
def test_connect_makes_a_queue_pair_for_each_rail_peer() -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    world_size = min(torch.cuda.device_count(), 4)
    mp.spawn(_connect_worker, args=(world_size, store_path()), nprocs=world_size)
