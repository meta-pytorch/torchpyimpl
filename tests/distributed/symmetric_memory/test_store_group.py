# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
import os
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import torchpyimpl.distributed.symmetric_memory as symm


_N = 4096


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gather_on_threads(
    store: dist.Store, world_size: int, name: str, payloads: list[list[object]]
) -> list[list[list[object]]]:
    def run(rank: int) -> list[list[object]]:
        group = symm.StoreGroup(store, rank, world_size, name)
        return [group.all_gather_object(p[rank]) for p in payloads]

    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(run, r) for r in range(world_size)]
        return [f.result() for f in futures]


def test_all_gather_object_orders_by_rank_and_deletes_its_keys() -> None:
    store = dist.HashStore()
    world_size = 4
    payloads = [
        [{"rank": r, "step": step} for r in range(world_size)] for step in range(3)
    ]
    results = _gather_on_threads(store, world_size, "g", payloads)
    for rank_results in results:
        assert rank_results == payloads
    assert store.num_keys() == 0


def test_groups_with_different_names_share_a_store() -> None:
    store = dist.HashStore()
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(_gather_on_threads, store, 2, "a", [["a0", "a1"]])
        b = pool.submit(_gather_on_threads, store, 2, "b", [["b0", "b1"]])
        assert a.result() == [[["a0", "a1"]], [["a0", "a1"]]]
        assert b.result() == [[["b0", "b1"]], [["b0", "b1"]]]
    assert store.num_keys() == 0


@pytest.mark.parametrize(
    ("rank", "world_size", "name", "timeout_ms"),
    [(0, 0, "g", 0), (2, 2, "g", 0), (-1, 2, "g", 0), (0, 2, "", 0), (0, 2, "g", -1)],
)
def test_invalid_arguments_raise(
    rank: int, world_size: int, name: str, timeout_ms: int
) -> None:
    with pytest.raises(ValueError, match="StoreGroup"):
        symm.StoreGroup(dist.HashStore(), rank, world_size, name, timeout_ms)


def _store(rank: int, world_size: int, port: int) -> dist.TCPStore:
    return dist.TCPStore(
        "127.0.0.1",
        port,
        world_size,
        is_master=rank == 0,
        timeout=timedelta(seconds=60),
    )


def _rendezvous_worker(
    rank: int, world_size: int, port: int, transport: str, result_path: str
) -> None:
    os.environ["TORCHPYIMPL_CUDA_IPC_TRANSPORT"] = transport
    torch.cuda.set_device(rank)
    store = _store(rank, world_size, port)
    group = symm.StoreGroup(store, rank, world_size, "symm", timeout_ms=30_000)
    t = symm.empty(_N, dtype=torch.float32, device=f"cuda:{rank}")
    t.fill_(rank + 1)
    torch.cuda.synchronize()

    hdl = symm.rendezvous(t, group)
    hdl.barrier()
    peers = [
        symm.get_buffer(hdl, p, (_N,), torch.float32).sum().item()
        for p in range(world_size)
    ]
    hdl.barrier()
    torch.cuda.synchronize()

    report: dict[str, Any] = {
        "rank": rank,
        "peers": peers,
        "cached": symm.rendezvous(t, group) is hdl,
        "group_name": hdl.group_name,
        "timeout_ms": hdl.group_timeout_ms,
        "process_group": dist.is_initialized(),
    }
    reports = group.all_gather_object(report)
    if rank == 0:
        with open(result_path, "w") as f:
            json.dump(reports, f)


def _run_rendezvous(transport: str, tmp_path: pathlib.Path) -> list[dict[str, Any]]:
    world_size = min(torch.cuda.device_count(), 4)
    result_path = str(tmp_path / "reports.json")
    mp.spawn(
        _rendezvous_worker,
        args=(world_size, _free_port(), transport, result_path),
        nprocs=world_size,
        join=True,
    )
    with open(result_path) as f:
        return json.load(f)


def _check_reports(reports: list[dict[str, Any]]) -> None:
    world_size = len(reports)
    expected = [float((p + 1) * _N) for p in range(world_size)]
    for r in reports:
        assert r["peers"] == expected, r
        assert r["cached"], r
        assert r["group_name"] == "symm", r
        assert r["timeout_ms"] == 30_000, r
        assert not r["process_group"], r


@pytest.mark.multi_gpu
@pytest.mark.peer_access
def test_rendezvous_without_a_process_group_fd(tmp_path: pathlib.Path) -> None:
    _check_reports(_run_rendezvous("fd", tmp_path))


@pytest.mark.multi_gpu
@pytest.mark.fabric
def test_rendezvous_without_a_process_group_fabric(tmp_path: pathlib.Path) -> None:
    _check_reports(_run_rendezvous("fabric", tmp_path))


def _nccl_backend_worker(rank: int, port: int, result_path: str) -> None:
    torch.cuda.set_device(0)
    symm.set_backend("NCCL")
    group = symm.StoreGroup(_store(0, 1, port), 0, 1, "symm")
    t = torch.empty(16, device="cuda")
    error = ""
    try:
        symm.rendezvous(t, group)
    except ValueError as e:
        error = str(e)
    with open(result_path, "w") as f:
        f.write(error)


@pytest.mark.gpu
def test_store_group_with_nccl_backend_raises(tmp_path: pathlib.Path) -> None:
    result_path = str(tmp_path / "error.txt")
    mp.spawn(_nccl_backend_worker, args=(_free_port(), result_path), nprocs=1)
    with open(result_path) as f:
        assert "needs the CUDA backend" in f.read()
