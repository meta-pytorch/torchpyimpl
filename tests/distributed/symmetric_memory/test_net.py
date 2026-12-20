# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from cuda.bindings import driver as cuda_driver
from cutlass import Int64

from tests.distributed._dist_worker import dist_worker, store_path

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.symmetric_memory import _net, _net_device as nd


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


def _exchange_launcher(num_peers: int, queues_per_peer: int) -> object:
    @cute.kernel
    def kernel(
        table: Int64,
        state: Int64,
        slot: Int64,
        own: Int64,
        nbytes: Int64,
        iters: Int64,
        abort_flag: Int64,
        error: Int64,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        if tidx == 0:
            for _ in cutlass.range(iters):
                for p in cutlass.range_constexpr(num_peers):
                    row = Int64(p * queues_per_peer)
                    nd.put(
                        table,
                        state,
                        row,
                        own * slot,
                        Int64(0),
                        nbytes,
                        abort_flag,
                        Int64(0),
                        error,
                        True,
                    )
                for p in cutlass.range_constexpr(num_peers):
                    row = Int64(p * queues_per_peer)
                    nd.wait_signal(table, state, row, abort_flag, Int64(0), error)
            for p in cutlass.range_constexpr(num_peers):
                row = Int64(p * queues_per_peer)
                nd.flush(table, state, row, abort_flag, Int64(0), error)

    @cute.jit
    def launch(
        table: Int64,
        state: Int64,
        slot: Int64,
        own: Int64,
        nbytes: Int64,
        iters: Int64,
        abort_flag: Int64,
        error: Int64,
        stream: cuda_driver.CUstream,
    ) -> None:
        kernel(table, state, slot, own, nbytes, iters, abort_flag, error).launch(
            grid=[1, 1, 1], block=[32, 1, 1], stream=stream
        )

    example = [Int64(0)] * 8
    return cute.compile(launch, *example, cuda_driver.CUstream(0))


@dist_worker
def _put_worker(rank: int, world_size: int, sizes: list[int], iters: int) -> None:
    group = dist.group.WORLD
    assert group is not None
    slot = max(*sizes, 16)
    buf = symm_mem.empty((world_size + 1) * slot, dtype=torch.uint8, device="cuda")
    hdl = symm_mem.rendezvous(buf, group)
    table = symm_mem.connect(hdl, group, _spec())
    abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    error = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    run = _exchange_launcher(world_size - 1, table.queues_per_peer)
    stream = torch.cuda.current_stream()
    for nbytes in sizes:
        buf.zero_()
        pattern = torch.arange(nbytes, device="cuda", dtype=torch.int32)
        buf[:nbytes] = ((pattern * 7 + rank * 31) % 251).to(torch.uint8)
        torch.cuda.synchronize()
        dist.barrier(group=group)
        args = (
            table.ptr,
            table.state_ptr,
            slot,
            rank + 1,
            nbytes,
            iters,
            abort_flag.data_ptr(),
            error.data_ptr(),
        )
        run(*(Int64(a) for a in args), cuda_driver.CUstream(stream.cuda_stream))  # type: ignore[operator]
        torch.cuda.synchronize()
        assert int(error[0]) == 0, error.tolist()
        for peer in range(world_size):
            if peer == rank:
                continue
            got = buf[(peer + 1) * slot : (peer + 1) * slot + nbytes]
            want = ((pattern * 7 + peer * 31) % 251).to(torch.uint8)
            assert torch.equal(got, want), (rank, peer, nbytes)
        dist.barrier(group=group)
    table.close()


@pytest.mark.multi_gpu
@pytest.mark.parametrize(
    ("sizes", "iters"), [([0, 64, 4096, (1 << 20) + 3], 1), ([256], 600), ([0], 300)]
)
def test_put_with_signal_reaches_each_rail_peer(sizes: list[int], iters: int) -> None:
    reason = _net_ready()
    if reason:
        pytest.skip(reason)
    world_size = min(torch.cuda.device_count(), 4)
    mp.spawn(
        _put_worker, args=(world_size, store_path(), sizes, iters), nprocs=world_size
    )
