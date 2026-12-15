# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import hashlib
import itertools
import os
import random
import socket
import sys
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._multinode import MultiNodeCommunicator
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float32,
    torch.int32,
    torch.float8_e5m2,
    torch.uint64,
)
WIDE_INPUTS: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
OPS: tuple[ReduceOp, ...] = (
    ReduceOp.SUM,
    ReduceOp.AVG,
    ReduceOp.MAX,
    ReduceOp.PRODUCT,
)
SIZES: tuple[int, ...] = (1, 3, 1000, 4096, 65537, 1 << 20, 9 << 20, 33 << 20)
GATHER_SIZES: tuple[int, ...] = (1, 1000, 65537, 1 << 20)
P2P_SIZES: tuple[int, ...] = (1, 333, 4096, 65537, 3 << 20, 9 << 20)


def make(rank: int, n: int, dtype: torch.dtype, op: ReduceOp) -> torch.Tensor:
    gen = torch.Generator().manual_seed(7919 * rank + 31 * n + int(op))
    if op is ReduceOp.PRODUCT:
        return (1 + torch.rand(n, generator=gen) / 8).to(dtype)
    if dtype.is_floating_point:
        return torch.randn(n, generator=gen).to(dtype)
    return torch.randint(-1000, 1000, (n,), generator=gen).to(dtype)


def reductions() -> Iterator[tuple[torch.dtype, ReduceOp]]:
    for dtype in DTYPES:
        for op in OPS:
            if not (op is ReduceOp.PRODUCT and not dtype.is_floating_point):
                yield dtype, op


class Checker:
    def __init__(self, comm: MultiNodeCommunicator, store: dist.Store) -> None:
        self.comm = comm
        self.store = store
        self.cases = 0
        self.failures = 0

    def check(self, name: str, out: torch.Tensor, expect: torch.Tensor) -> None:
        torch.cuda.synchronize()
        out = out.cpu()
        mismatch = T.first_bitwise_mismatch(out, expect)
        digest = hashlib.sha256(T.bits(out).numpy().tobytes()).hexdigest()
        self.store.set(f"check/{name}/{self.comm.rank}", digest)
        self.cases += 1
        if mismatch is not None:
            self.failures += 1
            print(f"rank {self.comm.rank}: {name}: mismatch {mismatch}", flush=True)

    def same_on_ranks(self, name: str) -> bool:
        digests = {
            self.store.get(f"check/{name}/{r}").decode()
            for r in range(self.comm.world_size)
        }
        return len(digests) == 1


def point_to_point(c: Checker, sizes: tuple[int, ...]) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    for dtype in (torch.bfloat16, torch.int64, torch.uint8):
        for n in sizes:
            inputs = [make(r, w * n, dtype, ReduceOp.SUM) for r in range(w)]
            out = torch.empty(w * n, dtype=dtype, device=comm.device)
            comm.all_to_all(out, inputs[rank].cuda())
            expect = torch.cat([x.view(w, n)[rank] for x in inputs])
            c.check(f"all_to_all/{dtype}/{n}", out, expect)
            gen = random.Random(n)
            pairs = [tuple(gen.sample(range(w), 2)) for _ in range(3 * w)]
            sizes_of = [(n * (i + 1)) % (n + 17) + 1 for i in range(len(pairs))]
            sends, recvs, expect_parts, outs = [], [], [], []
            for i, (a, b) in enumerate(pairs):
                part = make(a + 100 * i, sizes_of[i], dtype, ReduceOp.SUM)
                if rank == a:
                    sends.append((part.cuda(), b))
                if rank == b:
                    outs.append(torch.empty(sizes_of[i], dtype=dtype, device="cuda"))
                    recvs.append((outs[-1], a))
                    expect_parts.append(part)
            comm.batch_p2p(sends, recvs)
            if outs:
                c.check(
                    f"batch_p2p/{dtype}/{n}/{rank}",
                    torch.cat(outs),
                    torch.cat(expect_parts),
                )


def split_matrix(n: int, w: int, seed: int) -> list[list[int]]:
    gen = random.Random(seed)
    choices = (0, 1, n, 2 * n + 3)
    return [
        [gen.choice(choices) + gen.randrange(n + 1) for _ in range(w)] for _ in range(w)
    ]


def uneven_parts(
    matrix: list[list[int]], inputs: list[torch.Tensor], rank: int
) -> torch.Tensor:
    return torch.cat(
        [x[sum(row[:rank]) :][: row[rank]] for x, row in zip(inputs, matrix)]
    )


def uneven(c: Checker, sizes: tuple[int, ...]) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    for dtype in (torch.bfloat16, torch.uint8):
        for n in (0, *sizes):
            matrix = split_matrix(n, w, 17 * n + w)
            if n == 0:
                matrix = [[0] * w for _ in range(w)]
            inputs = [
                make(s + 50, sum(row), dtype, ReduceOp.SUM)
                for s, row in enumerate(matrix)
            ]
            recv = [matrix[p][rank] for p in range(w)]
            expect = uneven_parts(matrix, inputs, rank)
            shift = (rank + n) % 3
            buf = torch.zeros(sum(matrix[rank]) + 3, dtype=dtype, device=comm.device)
            src = buf[shift : shift + sum(matrix[rank])]
            src.copy_(inputs[rank])
            out = torch.zeros(sum(recv) + 3, dtype=dtype, device=comm.device)
            out = out[shift : shift + sum(recv)]
            comm.all_to_allv(out, src, recv, matrix[rank])
            c.check(f"all_to_allv/{dtype}/{n}/{rank}", out, expect)
            outs = [torch.zeros(k, dtype=dtype, device=comm.device) for k in recv]
            ins = list(inputs[rank].cuda().split(matrix[rank]))
            comm.all_to_allv_list(outs, ins)
            c.check(f"all_to_allv_list/{dtype}/{n}/{rank}", torch.cat(outs), expect)


def uneven_graph(c: Checker) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    matrix = split_matrix(3 << 20, w, 5)
    recv = [matrix[p][rank] for p in range(w)]
    x = torch.zeros(sum(matrix[rank]), dtype=torch.bfloat16, device=comm.device)
    out = torch.zeros(sum(recv), dtype=torch.bfloat16, device=comm.device)
    comm.all_to_allv(out, x, recv, matrix[rank])
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        comm.all_to_allv(out, x, recv, matrix[rank])
    torch.cuda.synchronize()
    for step in range(3):
        inputs = [
            make(s + 10 * step, sum(row), torch.bfloat16, ReduceOp.SUM)
            for s, row in enumerate(matrix)
        ]
        x.copy_(inputs[rank])
        graph.replay()
        c.check(
            f"graph all_to_allv/{step}/{rank}", out, uneven_parts(matrix, inputs, rank)
        )


def graphs(c: Checker) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    groups = comm.topology.nodes
    n = 20 << 20
    x = torch.zeros(n, device=comm.device)
    comm.all_reduce(x)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        comm.all_reduce(x)
    torch.cuda.synchronize()
    for step in range(2):
        inputs = [make(r + 10 * step, n, torch.float32, ReduceOp.SUM) for r in range(w)]
        x.copy_(inputs[rank])
        graph.replay()
        expect = T.contract_levels([[inputs[r] for r in g] for g in groups])
        c.check(f"graph all_reduce/{n}/{step}", x, expect)
    for n in (1000, 1 << 20):
        x = torch.zeros(w * n, dtype=torch.bfloat16, device=comm.device)
        out = torch.empty_like(x)
        comm.all_to_all(out, x)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            comm.all_to_all(out, x)
        torch.cuda.synchronize()
        for step in range(3):
            inputs = [
                make(r + 10 * step, w * n, torch.bfloat16, ReduceOp.SUM)
                for r in range(w)
            ]
            x.copy_(inputs[rank])
            graph.replay()
            expect = torch.cat([v.view(w, n)[rank] for v in inputs])
            c.check(f"graph all_to_all/{n}/{step}/{rank}", out, expect)


def _captured(fn: Callable[[], None]) -> torch.cuda.CUDAGraph:
    fn()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize()
    return graph


def part_graphs(c: Checker) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    groups = comm.topology.nodes
    root = w - 1
    n = (100 << 20) // 4 // w + 4
    big = torch.zeros(w * n, device=comm.device)
    small = torch.zeros(n, device=comm.device)
    rs_out = torch.zeros(n, device=comm.device)
    ag_out = torch.zeros(w * n, device=comm.device)
    g_out = torch.zeros(w * n, device=comm.device)
    s_out = torch.zeros(n, device=comm.device)

    def run() -> None:
        comm.reduce_scatter(rs_out, big)
        comm.all_gather(ag_out, small)
        comm.gather(g_out if rank == root else None, small, root)
        comm.scatter(s_out, big if rank == root else None, root)

    graph = _captured(run)
    for step in range(2):
        inputs = [
            make(r + 10 * step, w * n, torch.float32, ReduceOp.SUM) for r in range(w)
        ]
        big.copy_(inputs[rank])
        small.copy_(inputs[rank][:n])
        g_out.zero_()
        graph.replay()
        slots = [[inputs[q].view(w, n)[rank] for q in g] for g in groups]
        c.check(f"graph reduce_scatter/{n}/{step}", rs_out, T.contract_levels(slots))
        shards = torch.cat([x[:n] for x in inputs])
        c.check(f"graph all_gather/{n}/{step}", ag_out, shards)
        expect = shards if rank == root else torch.zeros(w * n)
        c.check(f"graph gather/{n}/{step}", g_out, expect)
        c.check(
            f"graph scatter/{n}/{step}", s_out, inputs[root][rank * n : (rank + 1) * n]
        )


GROUP_CASES: tuple[tuple[torch.dtype, ReduceOp], ...] = (
    (torch.bfloat16, ReduceOp.SUM),
    (torch.float32, ReduceOp.MAX),
    (torch.float8_e5m2, ReduceOp.AVG),
)
GROUP_SIZES: tuple[int, ...] = (1, 4099, 1 << 20, 9 << 20)


def group_check(
    c: Checker, label: str, child: MultiNodeCommunicator, members: list[int]
) -> None:
    w = child.world_size
    me = child.rank
    nodes = child.topology.nodes
    for dtype, op in GROUP_CASES:
        for n in GROUP_SIZES:
            inputs = [make(members[i], n, dtype, op) for i in range(w)]
            x = inputs[me].cuda()
            child.all_reduce(x, op)
            c.check(
                f"{label}/all_reduce/{dtype}/{op.name}/{n}",
                x,
                T.contract_levels([[inputs[i] for i in g] for g in nodes], op),
            )
            out = torch.empty(w * n, dtype=dtype, device=child.device)
            child.all_gather(out, inputs[me].cuda())
            c.check(f"{label}/all_gather/{dtype}/{n}", out, torch.cat(inputs))
            whole = [make(members[i], w * n, dtype, op) for i in range(w)]
            out = torch.empty(n, dtype=dtype, device=child.device)
            child.reduce_scatter(out, whole[me].cuda(), op)
            slots = [[whole[i].view(w, n)[me] for i in g] for g in nodes]
            c.check(
                f"{label}/reduce_scatter/{dtype}/{op.name}/{n}",
                out,
                T.contract_levels(slots, op),
            )
    if w == 1:
        return
    peer = (me + 1) % w
    source = (me - 1) % w
    for n in (333, 3 << 20):
        data = [make(members[i], n, torch.bfloat16, ReduceOp.SUM) for i in range(w)]
        out = torch.empty(n, dtype=torch.bfloat16, device=child.device)
        child.batch_p2p([(data[me].cuda(), peer)], [(out, source)])
        c.check(f"{label}/ring/{n}", out, data[source])


def group_phase(c: Checker, share: bool) -> None:
    comm = c.comm
    rank, w = comm.rank, comm.world_size
    topo = comm.topology
    rails = comm.split(topo.local_rank, key=rank, share=share)
    nodes = comm.split(topo.node, key=rank, share=share and comm.local is not None)
    if rails is None or nodes is None:
        raise RuntimeError("split with a color must give a communicator")
    if rank == 0:
        print(f"rail split shares the transport: {rails.transport is comm.transport}")
    group_check(c, "rail split", rails, sorted(topo.rail))
    group_check(c, "node split", nodes, sorted(topo.nodes[topo.node]))
    if share:
        group_check(c, "parent after shared splits", comm, list(range(w)))
    if w > 2 and rank != w - 1:
        shrunk = comm.shrink([w - 1])
        if rank == 0:
            print(f"shrunk: {shrunk}; nodes {shrunk.topology.nodes}", flush=True)
        group_check(c, "shrink", shrunk, list(range(w - 1)))
        shrunk.close()
    rails.close()
    nodes.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="*", default=list(SIZES))
    parser.add_argument(
        "--interleave",
        action="store_true",
        help="give rank r of node m the label r * nodes + m",
    )
    parser.add_argument(
        "--node-per-rank",
        action="store_true",
        help="give each rank its own node, so that all transfers use the network",
    )
    parser.add_argument(
        "--groups-only", action="store_true", help="check only split and shrink"
    )
    parser.add_argument(
        "--uneven-only", action="store_true", help="check only all_to_allv"
    )
    parser.add_argument(
        "--share", action="store_true", help="split with share=True in the group checks"
    )
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if args.interleave:
        local_size = int(os.environ["LOCAL_WORLD_SIZE"])
        nodes = world_size // local_size
        rank = local_rank * nodes + rank // local_size
    torch.cuda.set_device(local_rank)
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]) + 1,
        world_size,
        is_master=rank == 0,
        timeout=timedelta(seconds=300),
    )
    node = f"{socket.gethostname()}/{local_rank}" if args.node_per_rank else None
    comm = MultiNodeCommunicator(
        store, rank, world_size, local_rank, node=node, timeout=timedelta(seconds=60)
    )
    groups = comm.topology.nodes
    if rank == 0:
        print(f"{comm}; nodes {groups}", flush=True)
    c = Checker(comm, store)
    w = world_size
    if args.uneven_only:
        uneven(c, P2P_SIZES)
        uneven_graph(c)
    elif not args.groups_only:
        for dtype, op in reductions():
            for n in args.sizes:
                inputs = [make(r, n, dtype, op) for r in range(w)]
                x = inputs[rank].cuda()
                comm.all_reduce(x, op)
                name = f"all_reduce/{dtype}/{op.name}/{n}"
                c.check(
                    name,
                    x,
                    T.contract_levels([[inputs[r] for r in g] for g in groups], op),
                )
                if not c.same_on_ranks(name):
                    c.failures += 1
                    print(f"rank {rank}: {name}: ranks differ", flush=True)
            for n in GATHER_SIZES:
                inputs = [make(r, w * n, dtype, op) for r in range(w)]
                out = torch.empty(n, dtype=dtype, device=comm.device)
                comm.reduce_scatter(out, inputs[rank].cuda(), op)
                slots = [[inputs[q].view(w, n)[rank] for q in g] for g in groups]
                c.check(
                    f"reduce_scatter/{dtype}/{op.name}/{n}",
                    out,
                    T.contract_levels(slots, op),
                )
                if dtype in WIDE_INPUTS:
                    out = torch.empty(n, dtype=torch.float32, device=comm.device)
                    comm.reduce_scatter(out, inputs[rank].cuda(), op)
                    c.check(
                        f"reduce_scatter/{dtype}->float32/{op.name}/{n}",
                        out,
                        T.contract_levels(slots, op, out_dtype=torch.float32),
                    )
        for dtype in DTYPES:
            for n in GATHER_SIZES:
                inputs = [make(r, n, dtype, ReduceOp.SUM) for r in range(w)]
                out = torch.empty(w * n, dtype=dtype, device=comm.device)
                comm.all_gather(out, inputs[rank].cuda())
                c.check(f"all_gather/{dtype}/{n}", out, torch.cat(inputs))
                for root in range(w):
                    x = inputs[rank].cuda()
                    comm.broadcast(x, root)
                    c.check(f"broadcast/{dtype}/{n}/{root}", x, inputs[root])
                    out = torch.zeros(w * n, dtype=dtype, device=comm.device)
                    comm.gather(
                        out if rank == root else None, inputs[rank].cuda(), root
                    )
                    expect = (
                        torch.cat(inputs) if rank == root else torch.zeros_like(out)
                    )
                    c.check(f"gather/{dtype}/{n}/{root}", out, expect)
                    whole = torch.cat(inputs[root:] + inputs[:root])
                    part = torch.zeros(n, dtype=dtype, device=comm.device)
                    comm.scatter(part, whole.cuda() if rank == root else None, root)
                    c.check(
                        f"scatter/{dtype}/{n}/{root}",
                        part,
                        whole[rank * n : (rank + 1) * n],
                    )
        for dtype, total, extra in itertools.product(
            (torch.bfloat16, torch.float32), (64 << 20, 100 << 20, 200 << 20), (0, 40)
        ):
            if total == 64 << 20 and extra:
                continue
            n = total // dtype.itemsize // w + extra
            inputs = [make(r, w * n, dtype, ReduceOp.SUM) for r in range(w)]
            out = torch.empty(n, dtype=dtype, device=comm.device)
            comm.reduce_scatter(out, inputs[rank].cuda())
            slots = [[inputs[q].view(w, n)[rank] for q in g] for g in groups]
            c.check(f"large reduce_scatter/{dtype}/{n}", out, T.contract_levels(slots))
            out = torch.empty(w * n, dtype=dtype, device=comm.device)
            comm.all_gather(out, inputs[rank][:n].cuda())
            c.check(
                f"large all_gather/{dtype}/{n}", out, torch.cat([x[:n] for x in inputs])
            )
            shift = rank % 2
            buf = torch.empty(w * n + 8, dtype=dtype, device=comm.device)
            src = buf[shift : shift + w * n]
            src.copy_(inputs[rank])
            out = torch.empty(n + 8, dtype=dtype, device=comm.device)[shift : shift + n]
            comm.reduce_scatter(out, src)
            c.check(
                f"large reduce_scatter odd ranks misaligned/{dtype}/{n}",
                out,
                T.contract_levels(slots),
            )
            part = buf[shift : shift + n]
            part.copy_(inputs[rank][:n])
            out = torch.empty(w * n + 8, dtype=dtype, device=comm.device)[
                shift : shift + w * n
            ]
            comm.all_gather(out, part)
            c.check(
                f"large all_gather odd ranks misaligned/{dtype}/{n}",
                out,
                torch.cat([x[:n] for x in inputs]),
            )
        n = (100 << 20) // 4 // w + 3
        inputs = [make(r, n, torch.float32, ReduceOp.SUM) for r in range(w)]
        for root in range(w):
            out = torch.zeros(w * n, device=comm.device)
            comm.gather(out if rank == root else None, inputs[rank].cuda(), root)
            expect = torch.cat(inputs) if rank == root else torch.zeros_like(out)
            c.check(f"large gather/{n}/{root}", out, expect)
            whole = torch.cat(inputs[root:] + inputs[:root])
            part = torch.zeros(n, device=comm.device)
            comm.scatter(part, whole.cuda() if rank == root else None, root)
            c.check(f"large scatter/{n}/{root}", part, whole[rank * n : (rank + 1) * n])
        point_to_point(c, P2P_SIZES)
        uneven(c, P2P_SIZES)
        graphs(c)
        uneven_graph(c)
        part_graphs(c)
    if not args.uneven_only:
        group_phase(c, args.share)
    comm.barrier()
    torch.cuda.synchronize()
    store.set(f"failures/{rank}", str(c.failures))
    total = sum(int(store.get(f"failures/{r}")) for r in range(w))
    if rank == 0:
        print(f"{c.cases} cases per rank, {total} failures on all ranks", flush=True)
    comm.close()
    store.set(f"exit/{rank}", "1")
    if rank == 0:
        store.wait([f"exit/{r}" for r in range(w)])
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
