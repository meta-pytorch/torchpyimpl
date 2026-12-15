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
    from collections.abc import Callable

import cutlass.cute as cute
import pytest
import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int64

from tests.distributed.comms.pyccl import _world

from torchpyimpl.distributed.comms.pyccl import testing as T
from torchpyimpl.distributed.comms.pyccl._communicator import p2p_rounds
from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_NET_LAG,
    DEFAULT_P2P_CHUNK_BYTES,
    discover,
    MultiNodeCommunicator,
    net_rounds,
)
from torchpyimpl.distributed.comms.pyccl._ops import LEVEL_ONE_OPS, ReduceOp
from torchpyimpl.distributed.comms.pyccl.algorithms import net_p2p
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
    (torch.float8_e5m2, ReduceOp.SUM),
    (torch.uint64, ReduceOp.MAX),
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
    ok = comm.error() is None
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


def test_contract_levels_keeps_fp32_partials() -> None:
    xs = [_input(r, 513, torch.bfloat16, ReduceOp.SUM) for r in range(4)]
    a, b, c, d = (x.float() for x in xs)
    want = (a + b) + (c + d)
    got = T.contract_levels([xs[:2], xs[2:]], out_dtype=torch.float32)
    assert torch.equal(got, want)
    assert not torch.equal(got, T.contract_levels([xs[:2], xs[2:]]).float())
    one = torch.tensor([1.0], dtype=torch.bfloat16)
    tiny = torch.tensor([2.0**-8], dtype=torch.bfloat16)
    zero = torch.zeros(1, dtype=torch.bfloat16)
    exact = T.contract_levels([[one, tiny], [tiny, zero]], out_dtype=torch.float32)
    assert exact.item() == 1 + 2.0**-7


GATHER_SIZES: tuple[int, ...] = (1, 7, 4096, 300_001)


def _gather_scatter(
    comm: MultiNodeCommunicator, inputs: list[torch.Tensor], rank: int, root: int
) -> list[dict[str, Any]]:
    size = len(inputs)
    n = inputs[0].numel()
    dtype = inputs[0].dtype
    results = []
    out = _world.guarded(torch.zeros(size * n, dtype=dtype), comm.device)
    comm.gather(out if rank == root else None, inputs[rank].to(comm.device), root)
    torch.cuda.synchronize()
    expect = torch.cat(inputs) if rank == root else torch.zeros(size * n, dtype=dtype)
    result = _world.compare(out, expect)
    result.update(
        case=f"gather {dtype} n={n} root={root}", guards=_world.guards_intact(out)
    )
    results.append(result)
    whole = torch.cat(inputs[root:] + inputs[:root])
    part = _world.guarded(torch.zeros(n, dtype=dtype), comm.device)
    comm.scatter(part, whole.to(comm.device) if rank == root else None, root)
    torch.cuda.synchronize()
    result = _world.compare(part, whole[rank * n : (rank + 1) * n])
    result.update(
        case=f"scatter {dtype} n={n} root={root}", guards=_world.guards_intact(part)
    )
    results.append(result)
    return results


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
                results += _gather_scatter(comm, inputs, rank, root)
    comm.close()
    return results


@needs_net
def test_net_exchange_collectives(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_gather_cases, 2, tmp_path)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case


def _misaligned_cases(rank: int, size: int, store: dist.Store) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store)
    results = []
    for n in (1000, 4096):
        inputs = [_input(r, n, torch.bfloat16, ReduceOp.SUM) for r in range(size)]
        out = _world.guarded(
            torch.zeros(size * n, dtype=torch.bfloat16), comm.device, rank
        )
        comm.all_gather(out, inputs[rank].to(comm.device))
        x = _world.guarded(inputs[rank], comm.device, rank)
        comm.broadcast(x, 0)
        torch.cuda.synchronize()
        for name, view, expect in (
            ("all_gather", out, torch.cat(inputs)),
            ("broadcast", x, inputs[0]),
        ):
            result = _world.compare(view, expect)
            result.update(
                case=f"{name} n={n} offset={rank}", guards=_world.guards_intact(view)
            )
            results.append(result)
    comm.close()
    return results


@needs_net
def test_net_small_collectives_with_one_misaligned_rank(
    tmp_path: pathlib.Path,
) -> None:
    ranks = _world.run(_misaligned_cases, 2, tmp_path)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case


def test_part_bytes_must_be_positive() -> None:
    with pytest.raises(ValueError, match="part_bytes"):
        MultiNodeCommunicator(dist.HashStore(), 0, 1, 0, part_bytes=0)


def _parts_cases(rank: int, size: int, store: dist.Store) -> list[dict[str, Any]]:
    comm = MultiNodeCommunicator(
        store,
        rank,
        size,
        rank,
        node=f"node{rank}",
        part_bytes=64 << 10,
        timeout=timedelta(seconds=60),
    )
    results = []
    for dtype in (torch.bfloat16, torch.int64):
        for n in (4096, 300_001):
            inputs = [_input(r, n, dtype, ReduceOp.SUM) for r in range(size)]
            for root in range(size):
                results += _gather_scatter(comm, inputs, rank, root)
    comm.close()
    return results


@needs_net
def test_net_gather_and_scatter_in_parts(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_parts_cases, 2, tmp_path)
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


WIDE_OPS: tuple[tuple[torch.dtype, ReduceOp], ...] = (
    (torch.bfloat16, ReduceOp.SUM),
    (torch.bfloat16, ReduceOp.AVG),
    (torch.bfloat16, ReduceOp.MAX),
    (torch.float16, ReduceOp.PREMUL_SUM),
    (torch.float16, ReduceOp.SUM),
)


def _wide_reduce_scatter_cases(
    rank: int, size: int, store: dist.Store
) -> list[dict[str, Any]]:
    comm = _comm(rank, size, store)
    results = []
    for dtype, op in WIDE_OPS:
        factor = FACTOR if op is ReduceOp.PREMUL_SUM else None
        for n in (*GATHER_SIZES, 3 << 20):
            for offset in (0, 1):
                inputs = [_input(r, size * n, dtype, op) for r in range(size)]
                src = _world.guarded(inputs[rank], comm.device, offset)
                out = _world.guarded(torch.zeros(n), comm.device, offset)
                comm.reduce_scatter(out, src, op, factor=factor)
                torch.cuda.synchronize()
                parts = [x.view(size, n)[rank] for x in inputs]
                result = _world.compare(
                    out, T.contract(parts, op, factor, torch.float32)
                )
                result.update(
                    case=f"reduce_scatter {dtype}->float32 {op.name} n={n} "
                    f"offset={offset}",
                    guards=_world.guards_intact(out),
                )
                results.append(result)
    comm.close()
    return results


@needs_net
def test_net_reduce_scatter_to_float32(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_wide_reduce_scatter_cases, 2, tmp_path)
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
                "wide",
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
        dtype = torch.bfloat16 if kind == "wide" else torch.float32
        if kind in ("reduce_scatter", "wide"):
            inputs = [_input(r + i, size * n, dtype, ReduceOp.SUM) for r in range(size)]
            out = torch.zeros(n, device=comm.device)
            comm.reduce_scatter(out, inputs[rank].to(comm.device))
            parts = [x.view(size, n)[rank] for x in inputs]
            want = T.contract(parts, ReduceOp.SUM, None, torch.float32)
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


P2P_SIZES: tuple[int, ...] = (0, 1, 7, 4096, 65537, 300_001, 3 << 20)
P2P_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.uint8, torch.int64)


BUDGET_QPS: int = 8
BUDGET_BYTES: int = 1 << 20


def _p2p_comm(
    rank: int, size: int, store: dist.Store, chunk: int | None
) -> MultiNodeCommunicator:
    budget = {} if chunk else {"link_qps": BUDGET_QPS, "link_bytes": BUDGET_BYTES}
    return MultiNodeCommunicator(
        store,
        rank,
        size,
        rank,
        node=f"node{rank}",
        net_chunk_bytes=CHUNK_BYTES,
        p2p_chunk_bytes=chunk,
        timeout=timedelta(seconds=60),
        **budget,
    )


def _p2p_cases(
    rank: int, size: int, store: dist.Store, chunk: int | None
) -> list[dict[str, Any]]:
    comm = _p2p_comm(rank, size, store, chunk)
    peer = 1 - rank
    results = []
    if chunk is None:
        link = comm._link(peer)
        results.append(
            {
                "case": "planned link",
                "equal": (comm.link_plan().p2p_chunk_bytes, link.layout.lanes)
                == (BUDGET_BYTES // 8, link.transport.qps_per_peer // 2)
                and link.layout.lanes == len(link.transport.nics),
                "guards": True,
            }
        )
    for dtype in P2P_DTYPES:
        for n in P2P_SIZES:
            for offset in (0, 1):
                data = [_input(r, n, dtype, ReduceOp.SUM) for r in range(size)]
                src = _world.guarded(data[rank], comm.device, offset)
                out = _world.guarded(torch.zeros(n, dtype=dtype), comm.device, offset)
                comm.batch_p2p([(src, peer)], [(out, peer)])
                torch.cuda.synchronize()
                result = _world.compare(out, data[peer])
                result.update(
                    case=f"exchange {dtype} n={n} offset={offset}",
                    guards=_world.guards_intact(out) and _world.guards_intact(src),
                )
                results.append(result)
            first, second = (_input(r, n, dtype, ReduceOp.SUM) for r in (5, 6))
            outs = [torch.zeros(n, dtype=dtype, device=comm.device) for _ in range(2)]
            for sender in range(size):
                if rank == sender:
                    comm.batch_p2p(
                        [(first.to(comm.device), peer), (second.to(comm.device), peer)],
                        [],
                    )
                else:
                    comm.batch_p2p([], [(outs[0], peer), (outs[1], peer)])
            torch.cuda.synchronize()
            for out, expect, name in (
                (outs[0], first, "first"),
                (outs[1], second, "second"),
            ):
                result = _world.compare(out, expect)
                result.update(case=f"one way {name} {dtype} n={n}", guards=True)
                results.append(result)
    comm.close()
    return results


@needs_net
@pytest.mark.parametrize(
    "chunk",
    [64 << 10, DEFAULT_P2P_CHUNK_BYTES, pytest.param(None, id="budget")],
)
def test_net_p2p_delivers_bytes(tmp_path: pathlib.Path, chunk: int | None) -> None:
    ranks = _world.run(_p2p_cases, 2, tmp_path, chunk)
    for case in zip(*ranks):
        assert all(c["equal"] and c["guards"] for c in case), case


def _p2p_stream(rank: int, size: int, store: dist.Store) -> list[bool]:
    comm = _p2p_comm(rank, size, store, 64 << 10)
    peer = 1 - rank
    sizes = [(97 * i) % 70_001 for i in range(40)]
    data = [
        [_input(r + 100 * i, n, torch.uint8, ReduceOp.SUM) for r in range(size)]
        for i, n in enumerate(sizes)
    ]
    outs = [torch.zeros(n, dtype=torch.uint8, device=comm.device) for n in sizes]
    for i in range(len(sizes)):
        comm.batch_p2p([(data[i][rank].to(comm.device), peer)], [(outs[i], peer)])
    last = _input(99, 5000, torch.uint8, ReduceOp.SUM)
    out = torch.zeros_like(last, device=comm.device)
    if rank == 0:
        comm.send(last.to(comm.device), peer)
    else:
        comm.recv(out, peer)
    torch.cuda.synchronize()
    results = [torch.equal(out.cpu(), d[peer]) for out, d in zip(outs, data)]
    if rank == 1:
        results.append(torch.equal(out.cpu(), last))
    comm.close()
    return results


@needs_net
def test_net_p2p_back_to_back(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_p2p_stream, 2, tmp_path)
    assert all(all(r) for r in ranks), ranks


def _p2p_graph(rank: int, size: int, store: dist.Store) -> list[bool]:
    comm = _p2p_comm(rank, size, store, 64 << 10)
    peer = 1 - rank
    results = []
    for n in (1000, 1 << 20):
        src = torch.zeros(n, dtype=torch.bfloat16, device=comm.device)
        out = torch.zeros_like(src)
        whole = torch.zeros(size * n, dtype=torch.bfloat16, device=comm.device)
        spread = torch.zeros_like(whole)
        comm.batch_p2p([(src, peer)], [(out, peer)])
        comm.all_to_all(spread, whole)
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            comm.batch_p2p([(src, peer)], [(out, peer)])
            comm.all_to_all(spread, whole)
            comm.batch_p2p([(src, peer)], [(out, peer)])
        torch.cuda.synchronize()
        for step in range(3):
            data = [
                _input(r + 10 * step, n, torch.bfloat16, ReduceOp.SUM)
                for r in range(size)
            ]
            wholes = [
                _input(r + 10 * step + 5, size * n, torch.bfloat16, ReduceOp.SUM)
                for r in range(size)
            ]
            src.copy_(data[rank])
            whole.copy_(wholes[rank])
            graph.replay()
            torch.cuda.synchronize()
            results.append(torch.equal(out.cpu(), data[peer]))
            expect = torch.cat([x.view(size, n)[rank] for x in wholes])
            results.append(torch.equal(spread.cpu(), expect))
    comm.close()
    return results


@needs_net
def test_net_p2p_in_cuda_graph(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_p2p_graph, 2, tmp_path)
    assert all(all(r) for r in ranks), ranks


def _all_to_all_cases(rank: int, size: int, store: dist.Store) -> list[bool]:
    comm = _p2p_comm(rank, size, store, DEFAULT_P2P_CHUNK_BYTES)
    results = []
    for n in (2, 4098, 1 << 20):
        data = [_input(r, n, torch.float32, ReduceOp.SUM) for r in range(size)]
        out = torch.zeros(n, device=comm.device)
        comm.all_to_all(out, data[rank].to(comm.device))
        torch.cuda.synchronize()
        expect = torch.cat([d.chunk(size)[rank] for d in data])
        results.append(torch.equal(out.cpu(), expect))
    comm.close()
    return results


@needs_net
def test_net_all_to_all(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_all_to_all_cases, 2, tmp_path)
    assert all(all(r) for r in ranks), ranks


SHARED_WORLD: int = 4
LATE_CYCLES: int = 400_000_000


def _shared_comm(
    rank: int, size: int, store: dist.Store, node: str
) -> MultiNodeCommunicator:
    return MultiNodeCommunicator(
        store,
        rank,
        size,
        rank % torch.cuda.device_count(),
        node=node,
        net_chunk_bytes=CHUNK_BYTES,
        p2p_chunk_bytes=64 << 10,
        timeout=timedelta(seconds=60),
    )


def _many_peers(rank: int, size: int, store: dist.Store) -> list[str]:
    comm = _shared_comm(rank, size, store, f"node{rank}")
    n = 1 << 17
    ring = [_input(r, n, torch.int64, ReduceOp.SUM) for r in range(size)]
    outs = [torch.zeros(n, dtype=torch.int64, device=comm.device) for _ in range(2)]
    comm.batch_p2p(
        [(ring[rank].to(comm.device), (rank + d) % size) for d in (1, 2)],
        [(outs[i], (rank - d) % size) for i, d in enumerate((2, 1))],
    )
    torch.cuda.synchronize()
    bad = [
        f"ring from {(rank - d) % size}"
        for out, d in zip(outs, (2, 1))
        if not torch.equal(out.cpu(), ring[(rank - d) % size])
    ]
    for step, n in enumerate((1, 4099, 300_001)):
        gen = random.Random(step)
        pairs = [tuple(gen.sample(range(size), 2)) for _ in range(4 * size)]
        sends, recvs, outs, want = [], [], [], []
        for i, (a, b) in enumerate(pairs):
            data = _input(a + 100 * i, n * (i % 3 + 1), torch.int64, ReduceOp.SUM)
            if rank == a:
                sends.append((data.to(comm.device), b))
            if rank == b:
                outs.append(torch.zeros_like(data, device=comm.device))
                recvs.append((outs[-1], a))
                want.append(data)
        comm.batch_p2p(sends, recvs)
        torch.cuda.synchronize()
        bad += [
            f"batch {n} part {i}"
            for i, (out, data) in enumerate(zip(outs, want))
            if not torch.equal(out.cpu(), data)
        ]
        inputs = [
            _input(r, size * n, torch.bfloat16, ReduceOp.SUM) for r in range(size)
        ]
        out = torch.zeros(size * n, dtype=torch.bfloat16, device=comm.device)
        comm.all_to_all(out, inputs[rank].to(comm.device))
        torch.cuda.synchronize()
        expect = torch.cat([x.view(size, n)[rank] for x in inputs])
        if not torch.equal(out.cpu(), expect):
            bad.append(f"all_to_all {n}")
    _world_close(comm, store, rank, size)
    return bad


def _world_close(
    comm: MultiNodeCommunicator, store: dist.Store, rank: int, size: int
) -> None:
    comm.close()
    store.set(f"exit/{rank}", "1")
    if rank == 0:
        store.wait([f"exit/{r}" for r in range(size)])


@needs_net
def test_net_p2p_with_many_network_peers(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_many_peers, SHARED_WORLD, tmp_path)
    assert ranks == [[]] * SHARED_WORLD, ranks


def _overlap_orders(rank: int, size: int, store: dist.Store) -> list[str]:
    comm = _p2p_comm(rank, size, store, 64 << 10)
    n = 1 << 16
    bad = []
    for step in range(4):
        data = [
            _input(100 * step + r, size * n, torch.float32, ReduceOp.SUM)
            for r in range(size)
        ]
        fresh = data[rank].to(comm.device)
        x = torch.zeros_like(fresh)
        out = torch.zeros_like(fresh)
        torch.cuda.synchronize()
        if step % 2:
            torch.cuda._sleep(LATE_CYCLES)
            x.copy_(fresh)
        else:
            x.copy_(fresh)
            torch.cuda.synchronize()
            if rank == 0:
                torch.cuda._sleep(LATE_CYCLES)
        comm.all_to_all(out, x)
        seen = out.clone()
        torch.cuda.synchronize()
        expect = torch.cat([d.view(size, n)[rank] for d in data])
        if not torch.equal(seen.cpu(), expect):
            bad.append(f"step {step}")
    comm.close()
    return bad


@needs_net
def test_net_p2p_overlap_orders_the_streams(tmp_path: pathlib.Path) -> None:
    ranks = _world.run(_overlap_orders, 2, tmp_path)
    assert ranks == [[], []], ranks


def _simulate_rounds(rounds: dict[int, list[tuple[list[Any], list[Any]]]]) -> bool:
    position = dict.fromkeys(rounds, 0)
    done: set[int] = set()

    def current(rank: int) -> tuple[list[Any], list[Any]] | None:
        steps = rounds[rank]
        return steps[position[rank]] if position[rank] < len(steps) else None

    def meet(rank: int, side: int, transfer: Any) -> bool:
        if id(transfer.tensor) in done:
            return True
        other = current(transfer.peer)
        if other is not None and any(
            t.tensor is transfer.tensor for t in other[1 - side]
        ):
            done.add(id(transfer.tensor))
            return True
        return False

    while any(current(r) is not None for r in rounds):
        moved = []
        for r in rounds:
            step = current(r)
            if step is None:
                continue
            met = [meet(r, side, t) for side in (0, 1) for t in step[side]]
            if all(met):
                moved.append(r)
        if not moved:
            return False
        for r in moved:
            position[r] += 1
    return True


def _random_transfers(
    nodes: int, local: int
) -> tuple[dict[int, list[tuple[Any, int]]], dict[int, list[tuple[Any, int]]]]:
    world = nodes * local
    gen = random.Random(97 * nodes + local)
    sends: dict[int, list[tuple[Any, int]]] = {r: [] for r in range(world)}
    recvs: dict[int, list[tuple[Any, int]]] = {r: [] for r in range(world)}
    for _ in range(6 * world):
        a, b = gen.sample(range(world), 2)
        tag = torch.empty(0)
        sends[a].append((tag, b))
        recvs[b].append((tag, a))
    for a in range(world):
        for b in range(world):
            if a != b and a // local != b // local:
                tag = torch.empty(0)
                sends[a].append((tag, b))
                recvs[b].append((tag, a))
    return sends, recvs


def _distance(nodes: int, local: int) -> Callable[[int, int], int]:
    def distance(src: int, dst: int) -> int:
        (a, i), (b, j) = divmod(src, local), divmod(dst, local)
        return (b - a) % nodes * local + (j - i) % local

    return distance


@pytest.mark.parametrize(("nodes", "local"), [(2, 2), (3, 4), (4, 1), (2, 3)])
def test_p2p_rounds_pair_every_transfer(nodes: int, local: int) -> None:
    world = nodes * local
    sends, recvs = _random_transfers(nodes, local)
    for measure in (_distance(nodes, local), None):
        rounds = {
            r: [
                ([] if s is None else [s], [] if t is None else [t])
                for s, t in p2p_rounds(r, world, sends[r], recvs[r], measure)
            ]
            for r in range(world)
        }
        assert _simulate_rounds(rounds)


@pytest.mark.parametrize(("nodes", "local"), [(2, 2), (3, 4), (4, 1), (2, 3), (5, 2)])
@pytest.mark.parametrize("width", [1, 2, 3, net_p2p.SIDES])
def test_net_rounds_pair_every_transfer(nodes: int, local: int, width: int) -> None:
    world = nodes * local
    sends, recvs = _random_transfers(nodes, local)
    distance = _distance(nodes, local)
    rounds = {
        r: net_rounds(r, world, sends[r], recvs[r], distance, width)
        for r in range(world)
    }
    for steps in rounds.values():
        for step_sends, step_recvs in steps:
            assert len(step_sends) <= width and len(step_recvs) <= width
            assert len({t.peer for t in step_sends}) == len(step_sends)
            assert len({t.peer for t in step_recvs}) == len(step_recvs)
    assert _simulate_rounds(rounds)
