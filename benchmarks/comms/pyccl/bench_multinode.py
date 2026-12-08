# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import os
import random
from datetime import timedelta
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_LINK_BYTES,
    DEFAULT_LINK_QPS,
    DEFAULT_NET_CHUNK_BYTES,
    DEFAULT_NET_LAG,
    MultiNodeCommunicator,
)


_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _eager_us(op: Callable[[], None], iters: int, warmup: int) -> float:
    for _ in range(warmup):
        op()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _graph_us(op: Callable[[], None], iters: int) -> float:
    op()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(iters):
            op()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _busbw(op: str, nbytes: int, us: float, size: int) -> float:
    share = (size - 1) / size
    factor = {
        "all_reduce": 2 * share,
        "all_to_all": share,
        "reduce_scatter": share,
        "reduce_scatter_wide": share,
        "all_gather": share * size,
    }
    return nbytes / us / 1e3 * factor.get(op, 1.0)


def _ops(
    op: str, comm: MultiNodeCommunicator, nbytes: int, dtype: torch.dtype
) -> tuple[Callable[[], None], Callable[[], None]]:
    rank, size = comm.rank, comm.world_size
    n = nbytes // dtype.itemsize
    x = torch.randn(n, device=comm.device).to(dtype)
    y = x.clone()
    if op == "all_reduce":
        return lambda: comm.all_reduce(x), lambda: dist.all_reduce(y)
    if op.startswith("reduce_scatter"):
        wide = op == "reduce_scatter_wide"
        shard = torch.empty(
            n // size, dtype=torch.float32 if wide else dtype, device=comm.device
        )
        ref_shard = torch.empty_like(shard)

        def nccl_reduce_scatter() -> None:
            dist.reduce_scatter_tensor(ref_shard, y.float() if wide else y)

        return lambda: comm.reduce_scatter(shard, x), nccl_reduce_scatter
    if op == "all_gather":
        part = x[: n // size]
        out = torch.empty_like(x)
        return (
            lambda: comm.all_gather(out, part),
            lambda: dist.all_gather_into_tensor(out, part),
        )
    if op in ("gather", "scatter"):
        return _rooted(op, comm, x)
    if op == "broadcast":
        return lambda: comm.broadcast(x, 0), lambda: dist.broadcast(y, 0)
    if op == "all_to_allv":
        send = [n // size // 4] * size
        send[0] = n - sum(send[1:])
        recv = [send[rank]] * size
        out = torch.empty(sum(recv), dtype=dtype, device=comm.device)
        ref = torch.empty_like(out)
        return (
            lambda: comm.all_to_allv(out, x, recv, send),
            lambda: dist.all_to_all_single(ref, y, recv, send),
        )
    if op == "batch_p2p":
        return _random_p2p(comm, nbytes, dtype)
    out, ref = torch.empty_like(x), torch.empty_like(x)
    if op == "all_to_all":
        return (
            lambda: comm.all_to_all(out, x),
            lambda: dist.all_to_all_single(ref, y),
        )
    peer = (rank + size // 2) % size

    def nccl() -> None:
        ops = [dist.P2POp(dist.isend, y, peer), dist.P2POp(dist.irecv, ref, peer)]
        for work in dist.batch_isend_irecv(ops):
            work.wait()

    return lambda: comm.batch_p2p([(x, peer)], [(out, peer)]), nccl


def _random_p2p(
    comm: MultiNodeCommunicator, nbytes: int, dtype: torch.dtype
) -> tuple[Callable[[], None], Callable[[], None]]:
    rank, size = comm.rank, comm.world_size
    gen = random.Random(nbytes)
    pairs = [tuple(gen.sample(range(size), 2)) for _ in range(2 * size)]
    n = max(1, nbytes // size // dtype.itemsize)
    sends, recvs, ops = [], [], []
    for a, b in pairs:
        if rank == a:
            t = torch.randn(n, device=comm.device).to(dtype)
            sends.append((t, b))
            ops.append(dist.P2POp(dist.isend, t, b))
        if rank == b:
            t = torch.empty(n, dtype=dtype, device=comm.device)
            recvs.append((t, a))
            ops.append(dist.P2POp(dist.irecv, t, a))

    def nccl() -> None:
        if ops:
            for work in dist.batch_isend_irecv(ops):
                work.wait()

    return lambda: comm.batch_p2p(sends, recvs), nccl


def _rooted(
    op: str, comm: MultiNodeCommunicator, x: torch.Tensor
) -> tuple[Callable[[], None], Callable[[], None]]:
    root = comm.rank == 0
    part = torch.empty(x.numel() // comm.world_size, dtype=x.dtype, device=x.device)
    parts = list(x.chunk(comm.world_size)) if root else None
    if op == "gather":
        return (
            lambda: comm.gather(x if root else None, part, 0),
            lambda: dist.gather(part, parts, dst=0),
        )
    return (
        lambda: comm.scatter(part, x if root else None, 0),
        lambda: dist.scatter(part, parts, src=0),
    )


def _against(
    args: argparse.Namespace,
    comm: MultiNodeCommunicator,
    store: dist.Store,
    dtype: torch.dtype,
    node: str | None,
) -> None:
    other = MultiNodeCommunicator(
        dist.PrefixStore("against", store),
        comm.rank,
        comm.world_size,
        comm.device,
        node=node,
        link_qps=args.against[0],
        link_bytes=args.against[1],
        timeout=timedelta(seconds=60),
    )
    if comm.rank == 0 and comm.nodes > 1:
        print(f"{comm}\nA: {comm.link_plan()}\nB: {other.link_plan()}", flush=True)
        print(f"{'bytes':>11} {'A us':>9} {'B us':>9} {'A GB/s':>8} {'B GB/s':>8}")
    nbytes = args.min_bytes
    while nbytes <= args.max_bytes:
        ops = [_ops(args.op, c, nbytes, dtype)[0] for c in (comm, other)]
        best = [float("inf"), float("inf")]
        for _ in range(3):
            for i, op in enumerate(ops):
                best[i] = min(best[i], _graph_us(op, args.iters))
        a, b = best
        bw_a, bw_b = (_busbw(args.op, nbytes, t, comm.world_size) for t in best)
        if comm.rank == 0:
            print(f"{nbytes:>11} {a:>9.1f} {b:>9.1f} {bw_a:>8.1f} {bw_b:>8.1f}")
        nbytes *= 4
    other.close()
    comm.close()
    dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="pyccl multi-node collectives against NCCL (run with torchrun)"
    )
    parser.add_argument(
        "--op",
        choices=[
            "all_reduce",
            "all_to_all",
            "all_to_allv",
            "batch_p2p",
            "sendrecv",
            "reduce_scatter",
            "reduce_scatter_wide",
            "all_gather",
            "gather",
            "scatter",
            "broadcast",
        ],
        default="all_reduce",
    )
    parser.add_argument("--dtype", choices=list(_DTYPES), default="bf16")
    parser.add_argument("--min-bytes", type=int, default=4 << 10)
    parser.add_argument("--max-bytes", type=int, default=256 << 20)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--gpu-nodes", action="store_true")
    parser.add_argument("--net-chunk-bytes", type=int, default=DEFAULT_NET_CHUNK_BYTES)
    parser.add_argument("--p2p-chunk-bytes", type=int, default=None)
    parser.add_argument("--net-lag", type=int, default=DEFAULT_NET_LAG)
    parser.add_argument("--p2p-qps-per-nic", type=int, default=None)
    parser.add_argument("--link-qps", type=int, default=DEFAULT_LINK_QPS)
    parser.add_argument("--link-bytes", type=int, default=DEFAULT_LINK_BYTES)
    parser.add_argument(
        "--against",
        type=int,
        nargs=2,
        metavar=("QPS", "BYTES"),
        help="also time a communicator with these link budgets, in turns with the "
        "first one, in CUDA graphs",
    )
    parser.add_argument("--copy-engine-bytes", type=int, default=-1)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    store = dist.TCPStore(
        os.environ["MASTER_ADDR"],
        int(os.environ["MASTER_PORT"]) + 1,
        size,
        is_master=rank == 0,
        timeout=timedelta(seconds=300),
    )
    node = f"gpu{rank}" if args.gpu_nodes else None
    comm = MultiNodeCommunicator(
        store,
        rank,
        size,
        local_rank,
        node=node,
        net_chunk_bytes=args.net_chunk_bytes,
        net_lag=args.net_lag,
        p2p_chunk_bytes=args.p2p_chunk_bytes,
        p2p_qps_per_nic=args.p2p_qps_per_nic,
        link_qps=args.link_qps,
        link_bytes=args.link_bytes,
        timeout=timedelta(seconds=60),
    )
    if args.copy_engine_bytes >= 0 and comm.local is not None:
        comm.local._copy_engine_bytes = args.copy_engine_bytes
    dtype = _DTYPES[args.dtype]
    if args.against:
        _against(args, comm, store, dtype, node)
        return
    if rank == 0:
        head = f"{'bytes':>11} {'pyccl us':>10} {'nccl us':>10} {'pyccl GB/s':>10} {'nccl GB/s':>10}"
        if args.graph:
            head += f" {'pyccl graph':>11} {'nccl graph':>10}"
        print(f"{comm}\n{head}", flush=True)
    nbytes = args.min_bytes
    while nbytes <= args.max_bytes:
        ours, nccl = _ops(args.op, comm, nbytes, dtype)
        a = _eager_us(ours, args.iters, args.warmup)
        b = _eager_us(nccl, args.iters, args.warmup)
        bw_a, bw_b = (_busbw(args.op, nbytes, t, size) for t in (a, b))
        row = f"{nbytes:>11} {a:>10.1f} {b:>10.1f} {bw_a:>10.1f} {bw_b:>10.1f}"
        if args.graph:
            ga = _graph_us(ours, args.iters)
            gb = _graph_us(nccl, args.iters)
            row += f" {ga:>11.1f} {gb:>10.1f}"
        if rank == 0:
            print(row, flush=True)
        nbytes *= 4
    comm.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
