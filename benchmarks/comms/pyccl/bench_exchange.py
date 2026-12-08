# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import ast
import functools
import socket
import statistics
from contextlib import closing
from datetime import timedelta
from typing import Any, NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.comms.pyccl import Communicator


_OPS = ("all_gather", "all_to_all", "broadcast", "gather", "scatter")
_NCCL = "nccl"


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _variant(text: str) -> tuple[str, dict[str, Any]]:
    name, _, rest = text.partition(":")
    settings = {}
    for item in filter(None, rest.split(",")):
        key, _, value = item.partition("=")
        settings[key] = ast.literal_eval(value)
    return name, settings


class _Op(NamedTuple):
    ours: Callable[[], None]
    nccl: Callable[[], None]
    mine: torch.Tensor | None
    ref: torch.Tensor | None


def _calls(op: str, comm: Communicator, nbytes: int) -> _Op:
    rank, size, dev = comm.rank, comm.world_size, comm.device
    n = nbytes // 2
    big = torch.randn(n, device=dev).to(torch.bfloat16)
    part = big[: n // size].clone()
    out, ref = torch.empty_like(big), torch.empty_like(big)
    root = rank == 0
    if op == "all_gather":
        return _Op(
            lambda: comm.all_gather(out, part),
            lambda: dist.all_gather_into_tensor(ref, part),
            out,
            ref,
        )
    if op == "all_to_all":
        return _Op(
            lambda: comm.all_to_all(out, big),
            lambda: dist.all_to_all_single(ref, big),
            out,
            ref,
        )
    if op == "broadcast":
        mine = big.clone()
        return _Op(
            lambda: comm.broadcast(mine, 0), lambda: dist.broadcast(big, 0), mine, big
        )
    if op == "gather":
        refs = list(ref.chunk(size)) if root else None
        return _Op(
            lambda: comm.gather(out if root else None, part, 0),
            lambda: dist.gather(part, refs, dst=0),
            out if root else None,
            ref if root else None,
        )
    got, want = torch.empty_like(part), torch.empty_like(part)
    parts = list(big.chunk(size)) if root else None
    return _Op(
        lambda: comm.scatter(got, big if root else None, 0),
        lambda: dist.scatter(want, parts, src=0),
        got,
        want,
    )


def _check(op: str, nbytes: int, calls: _Op) -> None:
    calls.ours()
    calls.nccl()
    torch.cuda.synchronize()
    mine, ref = calls.mine, calls.ref
    if mine is not None and ref is not None:
        if not torch.equal(mine.view(torch.int16), ref.view(torch.int16)):
            raise RuntimeError(f"pyccl {op} of {nbytes} bytes differs from NCCL")


def _capture(op: Callable[[], None], iters: int) -> torch.cuda.CUDAGraph:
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
    return graph


def _replay_us(graph: torch.cuda.CUDAGraph, iters: int) -> float:
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _eager_us(op: Callable[[], None], iters: int) -> float:
    op()
    dist.barrier()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        op()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iters


def _apply(comm: Communicator, settings: dict[str, Any]) -> dict[str, Any]:
    old = {k: getattr(comm, k) for k in settings}
    for k, v in settings.items():
        setattr(comm, k, v)
    return old


def _measure(
    comm: Communicator,
    op: str,
    nbytes: int,
    variants: list[tuple[str, dict[str, Any]]],
    args: argparse.Namespace,
) -> dict[str, float]:
    calls = _calls(op, comm, nbytes)
    runs: dict[str, Callable[[], float]] = {}
    for name, settings in variants:
        if name != _NCCL:
            old = _apply(comm, settings)
            _check(op, nbytes, calls)
            _apply(comm, old)
        fn = calls.nccl if name == _NCCL else calls.ours
        if args.eager:
            runs[name] = functools.partial(_eager_with, comm, settings, fn, args.iters)
        else:
            old = _apply(comm, settings)
            graph = _capture(fn, args.iters)
            _apply(comm, old)
            runs[name] = functools.partial(_replay_us, graph, args.iters)
    times: dict[str, list[float]] = {name: [] for name in runs}
    for _ in range(args.rounds):
        for name, run in runs.items():
            times[name].append(run())
    return {name: statistics.median(t) for name, t in times.items()}


def _eager_with(
    comm: Communicator, settings: dict[str, Any], op: Callable[[], None], iters: int
) -> float:
    old = _apply(comm, settings)
    us = _eager_us(op, iters)
    _apply(comm, old)
    return us


def _worker(rank: int, size: int, port: int, args: argparse.Namespace) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    store = dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=120)
    )
    dist.init_process_group(
        "nccl",
        store=dist.PrefixStore("nccl", store),
        rank=rank,
        world_size=size,
        device_id=device,
    )
    comm = Communicator(
        dist.PrefixStore("pyccl", store),
        rank,
        size,
        device,
        scratch_bytes=args.scratch_bytes,
        timeout=timedelta(seconds=60),
    )
    variants = [_variant(v) for v in args.variant] or [("pyccl", {})]
    if args.nccl:
        variants.append((_NCCL, {}))
    names = [name for name, _ in variants]
    if rank == 0:
        print(f"{'op':<11} {'bytes':>10} " + " ".join(f"{n:>9}" for n in names))
    for op in args.ops:
        for nbytes in args.bytes:
            row = _measure(comm, op, nbytes, variants, args)
            if rank == 0:
                cells = " ".join(f"{row[n]:>9.1f}" for n in names)
                print(f"{op:<11} {nbytes:>10} {cells}", flush=True)
    dist.destroy_process_group()


def _size(text: str) -> int:
    units = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if text[-1] in units:
        return int(text[:-1]) * units[text[-1]]
    return int(text)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="pyccl exchange collectives against NCCL, with A/B variants. "
        "The bytes are the larger tensor (bf16)."
    )
    parser.add_argument("--world-size", type=int, default=torch.cuda.device_count())
    parser.add_argument("--ops", nargs="+", choices=_OPS, default=list(_OPS))
    parser.add_argument(
        "--bytes", nargs="+", type=_size, default=[1 << 20, 16 << 20, 128 << 20]
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="NAME:attr=value,... sets Communicator attributes for one column",
    )
    parser.add_argument("--nccl", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--scratch-bytes", type=int, default=256 << 20)
    args = parser.parse_args()
    mp.spawn(
        _worker, args=(args.world_size, _free_port(), args), nprocs=args.world_size
    )


if __name__ == "__main__":
    main()
