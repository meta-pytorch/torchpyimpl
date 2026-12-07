# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib.util
import random
import struct
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import cutlass.cute as cute
import pytest
import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int64

from tests.distributed.comms.pyccl import _world

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_NET_LAG,
    discover,
    MultiNodeCommunicator,
)
from torchpyimpl.distributed.comms.pyccl._ops import LEVEL_ONE_OPS, ReduceOp
from torchpyimpl.distributed.comms.pyccl.algorithms._common import compile_stream
from torchpyimpl.distributed.comms.pyccl.device import mlx5 as M
from torchpyimpl.distributed.comms.pyccl.net._nic import load_config


def _net_available() -> bool:
    if torch.cuda.device_count() < 2 or importlib.util.find_spec("ibverbs") is None:
        return False
    import ibverbs

    from torchpyimpl.distributed.comms.pyccl.net._nic import list_nics

    return bool(list_nics(ibverbs))


needs_net = pytest.mark.skipif(
    not _net_available(), reason="needs 2 GPUs, ibverbs and an active RDMA NIC"
)

DTYPE_OPS: tuple[tuple[torch.dtype, ReduceOp], ...] = (
    (torch.bfloat16, ReduceOp.SUM),
    (torch.bfloat16, ReduceOp.AVG),
    (torch.float16, ReduceOp.PREMUL_SUM),
    (torch.float32, ReduceOp.MAX),
    (torch.float32, ReduceOp.PRODUCT),
    (torch.float64, ReduceOp.MIN),
    (torch.int8, ReduceOp.SUM),
    (torch.int64, ReduceOp.AVG),
)
SIZES: tuple[int, ...] = (1, 3, 1000, 4096, 65537, 300_000, 1 << 20)
CHUNK_BYTES: int = 1 << 20
FACTOR: float = 0.25


def _input(rank: int, n: int, dtype: torch.dtype, op: ReduceOp) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1009 * rank + 7 * n + int(op))
    if op is ReduceOp.PRODUCT:
        return (1 + torch.rand(n, generator=gen) / 8).to(dtype)
    if dtype.is_floating_point:
        return torch.randn(n, generator=gen).to(dtype)
    return torch.randint(-100, 100, (n,), generator=gen).to(dtype)


def _comm(
    rank: int, size: int, store: dist.Store, lag: int = DEFAULT_NET_LAG
) -> MultiNodeCommunicator:
    return MultiNodeCommunicator(
        store,
        rank,
        size,
        rank,
        node=f"node{rank}",
        net_chunk_bytes=CHUNK_BYTES,
        net_lag=lag,
        timeout=timedelta(seconds=60),
    )


def _all_reduce_cases(
    rank: int, size: int, store: dist.Store, lag: int
) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store, lag)
    results = []
    for dtype, op in DTYPE_OPS:
        factor = FACTOR if op is ReduceOp.PREMUL_SUM else None
        for n in SIZES:
            inputs = [_input(r, n, dtype, op) for r in range(size)]
            x = _world.guarded(inputs[rank], comm.device)
            comm.all_reduce(x, op, factor=factor)
            torch.cuda.synchronize()
            result = _world.compare(x, T.contract(inputs, op, factor))
            result.update(
                case=f"{dtype} {op.name} n={n}", guards=_world.guards_intact(x)
            )
            results.append(result)
    comm.close()
    return results


@needs_net
@pytest.mark.parametrize("lag", [0, 1, DEFAULT_NET_LAG])
def test_net_all_reduce_matches_contract(tmp_path: pathlib.Path, lag: int) -> None:
    ranks = _world.run(_all_reduce_cases, 2, tmp_path, lag)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case
        assert len({c["digest"] for c in case}) == 1, case


def _graph_replays(rank: int, size: int, store: dist.Store) -> list[bool]:
    comm = _comm(rank, size, store)
    results = []
    for n in (2048, 3 << 20):
        x = torch.zeros(n, dtype=torch.bfloat16, device=comm.device)
        comm.all_reduce(x)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            comm.all_reduce(x)
        torch.cuda.synchronize()
        for step in range(4):
            inputs = [
                _input(r + 10 * step, n, torch.bfloat16, ReduceOp.SUM)
                for r in range(size)
            ]
            x.copy_(inputs[rank])
            graph.replay()
            torch.cuda.synchronize()
            results.append(
                T.first_bitwise_mismatch(x.cpu(), T.contract(inputs)) is None
            )
    comm.close()
    return results


@needs_net
def test_net_all_reduce_in_cuda_graph(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_graph_replays, 2, tmp_path)
    assert all(all(r) for r in ranks), ranks


def _barriers(rank: int, size: int, store: dist.Store) -> bool:
    comm = _comm(rank, size, store)
    for _ in range(20):
        comm.barrier()
    torch.cuda.synchronize()
    ok = comm.transport.error() is None
    comm.close()
    return ok


@needs_net
def test_net_barrier(tmp_path: pathlib.Path) -> None:
    assert all(_world.run(_barriers, 2, tmp_path))


@cute.kernel
def _encode_kernel(
    sq: Int64, index: Int64, flags: Int64, remote: Int64, local: Int64, nbytes: Int64
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        M.post_write(
            sq,
            Int64(3),
            index,
            Int64(0x123456),
            M.OP_RDMA_WRITE_IMM,
            flags,
            remote,
            Int64(0xAABBCCDD),
            local,
            Int64(0x11223344),
            nbytes,
        )


@cute.jit
def _encode(
    sq: Int64,
    index: Int64,
    flags: Int64,
    remote: Int64,
    local: Int64,
    nbytes: Int64,
    stream: cuda_driver.CUstream,
) -> None:
    _encode_kernel(sq, index, flags, remote, local, nbytes).launch(
        grid=[1, 1, 1], block=[32, 1, 1], stream=stream
    )


def _expected_wqe(
    index: int, flags: int, remote: int, local: int, nbytes: int
) -> bytes:
    segments = 3 if nbytes else 2
    ctrl = struct.pack(
        ">II3xBI",
        ((index & 0xFFFF) << 8) | M.OP_RDMA_WRITE_IMM,
        (0x123456 << 8) | segments,
        flags,
        0,
    )
    raddr = struct.pack(">QI4x", remote, 0xAABBCCDD)
    data = struct.pack(">IIQ", nbytes, 0x11223344, local)
    return ctrl + raddr + data


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("nbytes", [0, 4096, (1 << 30) - 16])
def test_wqe_encoding(nbytes: int) -> None:
    from cutlass.base_dsl.compiler import EnableTVMFFI

    sq = torch.zeros(4 * 64, dtype=torch.uint8, device="cuda")
    fn = cute.compile[EnableTVMFFI](
        _encode,
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        Int64(0),
        compile_stream(),
    )
    index, remote, local = 0x10006, 0x7F00_1234_5678_9ABC, 0x0102_0304_0506_0708
    fn(
        sq.data_ptr(),
        index,
        M.CQ_UPDATE,
        remote,
        local,
        nbytes,
        torch.cuda.current_stream().cuda_stream,
    )
    torch.cuda.synchronize()
    slot = (index & 3) * 64
    got = bytes(sq[slot : slot + 48].cpu().tolist())
    assert got == _expected_wqe(index, M.CQ_UPDATE, remote, local, nbytes)


def test_discover_groups_ranks_by_node() -> None:
    store = dist.HashStore()
    names = ["b", "a", "b", "a"]
    for rank, name in enumerate(names):
        store.set(f"t/node/{rank}", name.encode())
    topo = discover(store, "t", 3, 4, "a")
    assert topo.nodes == ((0, 2), (1, 3))
    assert (topo.node, topo.local_rank, topo.rail) == (1, 1, (2, 3))


def test_discover_needs_equal_nodes() -> None:
    store = dist.HashStore()
    for rank, name in enumerate(["a", "a", "b"]):
        store.set(f"u/node/{rank}", name.encode())
    with pytest.raises(RuntimeError, match="same number of ranks"):
        discover(store, "u", 0, 3, "a")


def test_load_config_reads_nccl_conf(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conf = tmp_path / "nccl.conf"
    conf.write_text(
        "NCCL_IB_TC=96\nNCCL_IB_GID_INDEX=1\nNCCL_IB_HCA=mlx5_0:1,mlx5_1:1\n"
    )
    for name in (
        "PYCCL_NET_TC",
        "PYCCL_NET_GID_INDEX",
        "PYCCL_NET_DEVICES",
        "NCCL_IB_TC",
        "NCCL_IB_GID_INDEX",
        "NCCL_IB_HCA",
        "PYCCL_NET_QPS_PER_NIC",
    ):
        monkeypatch.delenv(name, raising=False)
    config = load_config(str(conf))
    assert (config.traffic_class, config.gid_index, config.devices, config.exclude) == (
        96,
        1,
        ("mlx5_0", "mlx5_1"),
        False,
    )
    monkeypatch.setenv("PYCCL_NET_TC", "106")
    monkeypatch.setenv("NCCL_IB_HCA", "^mlx5_2")
    config = load_config(str(conf))
    assert (config.traffic_class, config.devices, config.exclude) == (
        106,
        ("mlx5_2",),
        True,
    )


@pytest.mark.parametrize(
    "op", [ReduceOp.SUM, ReduceOp.AVG, ReduceOp.MAX, ReduceOp.PREMUL_SUM]
)
def test_contract_levels(op: ReduceOp) -> None:
    factor = FACTOR if op is ReduceOp.PREMUL_SUM else None
    xs = [_input(r, 513, torch.bfloat16, op) for r in range(4)]
    assert torch.equal(
        T.contract_levels([[x] for x in xs], op, factor), T.contract(xs, op, factor)
    )
    first = LEVEL_ONE_OPS.get(op, op)
    partials = [T.contract(xs[:2], first), T.contract(xs[2:], first)]
    acc = partials[0].float()
    acc = (
        torch.fmax(acc, partials[1].float())
        if op is ReduceOp.MAX
        else acc + partials[1].float()
    )
    if op is ReduceOp.AVG:
        acc = acc / 4
    if op is ReduceOp.PREMUL_SUM:
        acc = acc * FACTOR
    assert torch.equal(
        T.contract_levels([xs[:2], xs[2:]], op, factor), acc.to(torch.bfloat16)
    )


GATHER_SIZES: tuple[int, ...] = (1, 7, 4096, 300_001)


def _gather_cases(rank: int, size: int, store: dist.Store) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store)
    results = []
    for dtype in (torch.bfloat16, torch.int64, torch.uint8):
        for n in GATHER_SIZES:
            inputs = [_input(r, n, dtype, ReduceOp.SUM) for r in range(size)]
            out = _world.guarded(torch.zeros(size * n, dtype=dtype), comm.device)
            comm.all_gather(out, inputs[rank].to(comm.device))
            torch.cuda.synchronize()
            result = _world.compare(out, torch.cat(inputs))
            result.update(
                case=f"all_gather {dtype} n={n}", guards=_world.guards_intact(out)
            )
            results.append(result)
            for root in range(size):
                x = _world.guarded(inputs[rank], comm.device)
                comm.broadcast(x, root)
                torch.cuda.synchronize()
                result = _world.compare(x, inputs[root])
                result.update(
                    case=f"broadcast {dtype} n={n} root={root}",
                    guards=_world.guards_intact(x),
                )
                results.append(result)
    comm.close()
    return results


@needs_net
def test_net_all_gather_and_broadcast(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_gather_cases, 2, tmp_path)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case


def _reduce_scatter_cases(
    rank: int, size: int, store: dist.Store
) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store)
    results = []
    for dtype, op in DTYPE_OPS:
        factor = FACTOR if op is ReduceOp.PREMUL_SUM else None
        for n in GATHER_SIZES:
            inputs = [_input(r, size * n, dtype, op) for r in range(size)]
            out = _world.guarded(torch.zeros(n, dtype=dtype), comm.device)
            comm.reduce_scatter(out, inputs[rank].to(comm.device), op, factor=factor)
            torch.cuda.synchronize()
            expect = T.contract([x.view(size, n)[rank] for x in inputs], op, factor)
            result = _world.compare(out, expect)
            result.update(
                case=f"reduce_scatter {dtype} {op.name} n={n}",
                guards=_world.guards_intact(out),
            )
            results.append(result)
    comm.close()
    return results


@needs_net
def test_net_reduce_scatter_matches_contract(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_reduce_scatter_cases, 2, tmp_path)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case


def _mixed_cases(rank: int, size: int, store: dist.Store, lag: int) -> list[str]:
    comm = _comm(rank, size, store, lag)
    gen = random.Random(lag)
    plan = []
    for i in range(30):
        kind = gen.choice(
            [
                "all_reduce",
                "all_gather",
                "reduce_scatter",
                "broadcast",
                "barrier",
            ]
        )
        n = gen.choice([1, 4097, 300_001, 3 << 20])
        plan.append((kind, n, i))
    checks = []
    for kind, n, i in plan:
        if kind == "barrier":
            comm.barrier()
            continue
        dtype = torch.float32
        if kind == "reduce_scatter":
            inputs = [_input(r + i, size * n, dtype, ReduceOp.SUM) for r in range(size)]
            out = torch.zeros(n, device=comm.device)
            comm.reduce_scatter(out, inputs[rank].to(comm.device))
            parts = [x.view(size, n)[rank] for x in inputs]
            want = T.contract(parts)
        elif kind == "all_gather":
            inputs = [_input(r + i, n, dtype, ReduceOp.SUM) for r in range(size)]
            out = torch.zeros(size * n, device=comm.device)
            comm.all_gather(out, inputs[rank].to(comm.device))
            want = torch.cat(inputs)
        elif kind == "broadcast":
            inputs = [_input(r + i, n, dtype, ReduceOp.SUM) for r in range(size)]
            out = inputs[rank].to(comm.device)
            comm.broadcast(out, i % size)
            want = inputs[i % size]
        else:
            inputs = [_input(r + i, n, dtype, ReduceOp.SUM) for r in range(size)]
            out = inputs[rank].to(comm.device)
            comm.all_reduce(out)
            want = T.contract(inputs)
        checks.append((f"{kind} n={n} step={i}", out, want))
    torch.cuda.synchronize()
    bad = [
        name
        for name, out, want in checks
        if T.first_bitwise_mismatch(out.cpu(), want) is not None
    ]
    comm.close()
    return bad


@needs_net
@pytest.mark.parametrize("lag", [0, DEFAULT_NET_LAG])
def test_net_mixed_collectives_back_to_back(tmp_path: pathlib.Path, lag: int) -> None:
    ranks = _world.run(_mixed_cases, 2, tmp_path, lag)
    assert ranks == [[], []], ranks
