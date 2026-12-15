# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta

import _backend_world as _world
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


pytestmark = [pytest.mark.gpu]

_OPS = {
    dist.ReduceOp.SUM: ReduceOp.SUM,
    dist.ReduceOp.AVG: ReduceOp.AVG,
    dist.ReduceOp.PRODUCT: ReduceOp.PRODUCT,
    dist.ReduceOp.MIN: ReduceOp.MIN,
    dist.ReduceOp.MAX: ReduceOp.MAX,
}
_FACTOR = 1 / 3


def _inputs(size: int, numel: int, dtype: torch.dtype, seed: int) -> list[torch.Tensor]:
    return T.make_inputs(T.Pattern.NORMAL, size, numel, dtype, seed=seed)


def _same(got: torch.Tensor, want: torch.Tensor, what: str) -> None:
    got = got.cpu()
    assert got.dtype == want.dtype, (what, got.dtype, want.dtype)
    mismatch = T.first_bitwise_mismatch(got.reshape(-1), want.reshape(-1))
    assert mismatch is None, (what, mismatch)


@_world.pyccl_worker
def _reductions_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    for dtype in (
        torch.bfloat16,
        torch.float32,
        torch.int32,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.uint64,
    ):
        for torch_op, op in _OPS.items():
            if op is ReduceOp.AVG and not dtype.is_floating_point:
                continue
            xs = _inputs(size, 4099, dtype, seed=int(op))
            x = xs[rank].to(dev)
            dist.all_reduce(x, op=torch_op)
            _same(x, T.contract(xs, op), f"all_reduce {op.name} {dtype}")

            n = 1000
            big = _inputs(size, n * size, dtype, seed=7)
            out = torch.empty(n, dtype=dtype, device=dev)
            dist.reduce_scatter_tensor(out, big[rank].to(dev), op=torch_op)
            parts = [b[rank * n : (rank + 1) * n] for b in big]
            _same(out, T.contract(parts, op), f"reduce_scatter_tensor {op.name}")

            out = torch.empty(n, dtype=dtype, device=dev)
            dist.reduce_scatter(out, list(big[rank].to(dev).chunk(size)), op=torch_op)
            _same(out, T.contract(parts, op), f"reduce_scatter {op.name}")

            root = size - 1
            x = xs[rank].to(dev)
            dist.reduce(x, dst=root, op=torch_op)
            want = T.contract(xs, op) if rank == root else xs[rank]
            _same(x, want, f"reduce {op.name} {dtype}")

    n = 1000
    for dtype in (torch.bfloat16, torch.float16, torch.float8_e5m2):
        for torch_op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG):
            big = _inputs(size, n * size, dtype, seed=9)
            out = torch.empty(n, dtype=torch.float32, device=dev)
            dist.reduce_scatter_tensor(out, big[rank].to(dev), op=torch_op)
            parts = [b[rank * n : (rank + 1) * n] for b in big]
            want = T.contract(parts, _OPS[torch_op], None, torch.float32)
            _same(out, want, f"reduce_scatter_tensor {dtype} to float32")

    xs = _inputs(size, 513, torch.bfloat16, seed=3)
    x = xs[rank].to(dev)
    dist.all_reduce(x, op=dist._make_nccl_premul_sum(_FACTOR))
    _same(x, T.contract(xs, ReduceOp.PREMUL_SUM, _FACTOR), "premul_sum")

    flags = [torch.tensor([True, False, rank == 0, False]) for rank in range(size)]
    x = flags[rank].to(dev)
    dist.all_reduce(x)
    _same(x, torch.tensor([True, False, True, False]), "bool sum")
    x = flags[rank].to(dev)
    dist.all_reduce(x, op=dist.ReduceOp.MIN)
    _same(x, torch.tensor([True, False, size == 1, False]), "bool min")

    zs = [
        torch.complex(a, b)
        for a, b in zip(
            _inputs(size, 77, torch.float32, 1), _inputs(size, 77, torch.float32, 2)
        )
    ]
    z = zs[rank].to(dev)
    dist.all_reduce(z)
    want = torch.view_as_complex(T.contract([torch.view_as_real(v) for v in zs]))
    _same(torch.view_as_real(z), torch.view_as_real(want), "complex sum")


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_reductions_match_the_contract(nodes: int) -> None:
    _world.spawn(_reductions_worker, nodes=nodes)


def _point_to_point(
    rank: int, size: int, dev: torch.device, xs: list[torch.Tensor], n: int
) -> None:
    dtype = xs[0].dtype
    x = xs[rank].to(dev)
    small = [v[:n] for v in xs]
    peer, source = (rank + 1) % size, (rank - 1) % size
    uneven = [torch.empty(n + p, dtype=dtype, device=dev) for p in range(size)]
    mine = xs[rank][: n + rank].to(dev)
    dist.all_gather(uneven, mine)
    for p, o in enumerate(uneven):
        _same(o, xs[p][: n + p], "uneven all_gather")

    out = torch.empty(n * size, dtype=dtype, device=dev)
    dist.all_to_all_single(out, x)
    want = torch.cat([v[rank * n : (rank + 1) * n] for v in xs])
    _same(out, want, "all_to_all_single")

    in_splits = [(rank + p) % 3 + 1 for p in range(size)]
    out_splits = [(p + rank) % 3 + 1 for p in range(size)]
    rows = (
        torch.arange(sum(in_splits) * 4, dtype=torch.int64).reshape(-1, 4) + 1000 * rank
    )
    out = torch.empty(sum(out_splits), 4, dtype=torch.int64, device=dev)
    dist.all_to_all_single(out, rows.to(dev), out_splits, in_splits)
    expected = []
    for p in range(size):
        p_splits = [(p + q) % 3 + 1 for q in range(size)]
        p_rows = (
            torch.arange(sum(p_splits) * 4, dtype=torch.int64).reshape(-1, 4) + 1000 * p
        )
        start = sum(p_splits[:rank])
        expected.append(p_rows[start : start + p_splits[rank]])
    _same(out, torch.cat(expected), "uneven all_to_all_single")

    outs = [torch.empty(n, dtype=dtype, device=dev) for _ in range(size)]
    dist.all_to_all(outs, list(x.chunk(size)))
    _same(torch.cat(outs), want, "all_to_all")

    def part(s: int, d: int) -> int:
        return 0 if (s + 2 * d) % 3 == 0 else n + 7 * s + d

    sends = [xs[rank][: part(rank, q)] for q in range(size)]
    out = torch.empty(sum(part(p, rank) for p in range(size)), dtype=dtype, device=dev)
    dist.all_to_all_single(
        out,
        torch.cat(sends).to(dev),
        [part(p, rank) for p in range(size)],
        [part(rank, q) for q in range(size)],
    )
    want_parts = [xs[p][: part(p, rank)] for p in range(size)]
    _same(out, torch.cat(want_parts), "all_to_all_single with empty parts")
    outs = [torch.empty(part(p, rank), dtype=dtype, device=dev) for p in range(size)]
    dist.all_to_all(outs, [s.to(dev) for s in sends])
    _same(torch.cat(outs), torch.cat(want_parts), "all_to_all with uneven lists")

    out = torch.empty(n, dtype=dtype, device=dev)
    works = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, small[rank].to(dev), peer),
            dist.P2POp(dist.irecv, out, source),
        ]
    )
    for w in works:
        w.wait()
    _same(out, small[source], "batch_isend_irecv")

    if rank == 0:
        dist.send(small[0].to(dev), dst=size - 1)
    elif rank == size - 1:
        out = torch.empty(n, dtype=dtype, device=dev)
        dist.recv(out, src=0)
        _same(out, small[0], "send and recv")


@_world.pyccl_worker
def _movement_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    root = size - 1
    for dtype in (torch.bfloat16, torch.int8, torch.float64, torch.float8_e4m3fn):
        n = 333
        xs = _inputs(size, n * size, dtype, seed=11)
        x = xs[rank].to(dev)
        small = [v[:n] for v in xs]

        out = torch.empty(n * size, dtype=dtype, device=dev)
        dist.all_gather_into_tensor(out, small[rank].to(dev))
        _same(out, torch.cat(small), "all_gather_into_tensor")

        outs = [torch.empty(n, dtype=dtype, device=dev) for _ in range(size)]
        dist.all_gather(outs, small[rank].to(dev))
        _same(torch.cat(outs), torch.cat(small), "all_gather")

        _point_to_point(rank, size, dev, xs, n)

        b = small[rank].to(dev)
        dist.broadcast(b, src=root)
        _same(b, small[root], "broadcast")

        parts = [torch.empty(n, dtype=dtype, device=dev) for _ in range(size)]
        dist.gather(small[rank].to(dev), parts if rank == root else None, dst=root)
        if rank == root:
            _same(torch.cat(parts), torch.cat(small), "gather")

        out = torch.empty(n, dtype=dtype, device=dev)
        dist.scatter(out, list(x.chunk(size)) if rank == root else None, src=root)
        _same(out, xs[root][rank * n : (rank + 1) * n], "scatter")

        dist.barrier()


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_data_movement_matches_the_inputs(nodes: int) -> None:
    _world.spawn(_movement_worker, nodes=nodes)


@_world.pyccl_worker
def _async_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    xs = _inputs(size, 70_001, torch.float32, seed=5)
    x = xs[rank].to(dev)
    work = dist.all_reduce(x, async_op=True)
    work.wait()
    _same(x, T.contract(xs), "async all_reduce")
    y = xs[rank].to(dev)
    fut = dist.all_reduce(y, async_op=True).get_future()
    (result,) = fut.wait()
    _same(result, T.contract(xs), "future result")
    work = dist.barrier(async_op=True)
    work.wait()
    torch.cuda.synchronize()
    assert work.is_completed()


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_async_ops_and_futures(nodes: int) -> None:
    _world.spawn(_async_worker, nodes=nodes)


@_world.pyccl_worker
def _graph_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    n = 4096
    x = torch.zeros(n, dtype=torch.bfloat16, device=dev)
    gathered = torch.empty(n * size, dtype=torch.bfloat16, device=dev)
    scattered = torch.empty(n, dtype=torch.bfloat16, device=dev)

    def step() -> None:
        dist.all_reduce(x, op=dist.ReduceOp.AVG)
        dist.all_gather_into_tensor(gathered, x)
        dist.reduce_scatter_tensor(scattered, gathered, op=dist.ReduceOp.MAX)

    step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for i in range(5):
        xs = _inputs(size, n, torch.bfloat16, seed=i)
        x.copy_(xs[rank])
        graph.replay()
        torch.cuda.synchronize()
        avg = T.contract(xs, ReduceOp.AVG)
        _same(x, avg, "graph all_reduce")
        _same(gathered, torch.cat([avg] * size), "graph all_gather")
        _same(scattered, avg, "graph reduce_scatter")


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_cuda_graph_capture_and_replay(nodes: int) -> None:
    _world.spawn(_graph_worker, nodes=nodes)


@_world.pyccl_worker
def _groups_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    group = dist.new_group(list(range(size)))
    assert dist.get_backend(group) == "pyccl"
    for i in range(4):
        xs = _inputs(size, 1000 + i, torch.float32, seed=i)
        a, b = xs[rank].to(dev), xs[rank].to(dev)
        dist.all_reduce(a)
        dist.all_reduce(b, group=group)
        _same(a, T.contract(xs), "default group")
        _same(b, T.contract(xs), "new group")


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_new_groups_have_their_own_communicator(nodes: int) -> None:
    _world.spawn(_groups_worker, nodes=nodes)


@_world.pyccl_worker
def _split_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    assert dist.group.WORLD._get_backend(dev).supports_splitting
    backend = dist.group.WORLD._get_backend(dev)
    whole = dist.split_group(split_ranks=[list(range(size))])
    alone = dist.split_group(split_ranks=[[r] for r in range(size)])
    backwards = list(reversed(range(size)))
    reverse = dist.split_group(split_ranks=[backwards])
    first_only = dist.split_group(split_ranks=[[0]])
    assert (first_only is None or first_only == dist.GroupMember.NON_GROUP_MEMBER) == (
        rank != 0
    )
    assert backend.comm_split_count() == 4
    again = backend.communicator.split(0, key=rank)
    x = torch.full((10,), float(rank + 1), device=dev)
    again.all_reduce(x)
    _same(x, torch.full((10,), float(size * (size + 1) // 2)), "library split")
    assert reverse is not None
    assert reverse.rank() == backwards.index(rank)
    x = torch.full((7,), float(rank), device=dev)
    dist.broadcast(x, src=backwards[0], group=reverse)
    _same(x, torch.full((7,), float(backwards[0])), "broadcast in a reversed group")
    for group, ranks in (
        (whole, list(range(size))),
        (alone, [rank]),
        (reverse, backwards),
    ):
        assert group is not None
        assert dist.get_backend(group) == "pyccl"
        assert group.rank() == ranks.index(rank)
        assert group._get_backend(dev).rank() == group.rank()
        xs = [_inputs(size, 999, torch.float32, seed=r)[r] for r in ranks]
        x = xs[group.rank()].to(dev)
        dist.all_reduce(x, group=group)
        _same(x, T.contract(xs), f"split group of {len(ranks)}")
    first = dist.new_group([0])
    if rank == 0:
        x = torch.arange(5.0, device=dev)
        dist.all_reduce(x, group=first)
        _same(x, torch.arange(5.0), "new group of rank 0")


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_split_group_and_new_group_split_the_communicator(nodes: int) -> None:
    _world.spawn(_split_worker, nodes=nodes)


@_world.pyccl_worker
def _merge_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    singles = [dist.new_group([r]) for r in range(size)]
    store = dist.PrefixStore("merge", dist.distributed_c10d._get_default_store())
    merged = singles[rank].merge_remote_group(store, size, timedelta(seconds=60))
    assert merged.size() == size
    x = torch.ones(5, device=dev)
    merged._get_backend(dev).allreduce([x], dist.AllreduceOptions()).wait()
    _same(x, torch.full((5,), float(size)), "merged group")


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_merge_remote_group_joins_groups(nodes: int) -> None:
    _world.spawn(_merge_worker, nodes=nodes)
