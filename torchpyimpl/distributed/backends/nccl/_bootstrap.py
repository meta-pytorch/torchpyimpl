# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import nccl.core as nccl
import torch
import torch.distributed as dist
from nccl.bindings.nccl import Result


if TYPE_CHECKING:
    from datetime import timedelta

    from torch._C._distributed_c10d import _DistributedBackendOptions


_UNIQUE_ID_KEY = "pynccl/unique_id"


def resolve_device(opts: _DistributedBackendOptions) -> torch.device:
    pg = opts.process_group
    if pg is not None and pg.bound_device_id is not None:
        return pg.bound_device_id
    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("pynccl requires a CUDA device")
    ranks = opts.global_ranks_in_group
    global_rank = ranks[opts.group_rank] if ranks else opts.group_rank
    local_rank = dist.get_node_local_rank(fallback_rank=global_rank)
    device = torch.device("cuda", local_rank % count)
    if pg is not None:
        pg.bound_device_id = device
    return device


def _unique_id(store: dist.Store, rank: int) -> nccl.UniqueId:
    if rank == 0:
        uid = nccl.get_unique_id()
        # pyrefly: ignore [bad-argument-type]  # Store.set takes bytes too
        store.set(_UNIQUE_ID_KEY, bytes(uid))
        return uid
    return nccl.UniqueId.from_bytes(bytes(store.get(_UNIQUE_ID_KEY)))


def wait_ready(comm: nccl.Communicator, timeout: timedelta) -> None:
    deadline = time.monotonic() + timeout.total_seconds()
    while (state := comm.get_async_error()) == Result.InProgress:
        if time.monotonic() > deadline:
            comm.abort()
            raise dist.DistBackendError(
                f"pynccl: communicator not ready within {timeout}"
            )
        time.sleep(0.001)
    if state != Result.Success:
        reason = comm.get_last_error()
        comm.abort()
        raise dist.DistBackendError(f"pynccl: communicator failed ({state}): {reason}")


def create_communicator(
    store: dist.Store,
    rank: int,
    size: int,
    device: torch.device,
    config: nccl.NCCLConfig | None,
    timeout: timedelta,
) -> nccl.Communicator:
    uid = _unique_id(store, rank)
    with torch.cuda.device(device):
        comm = nccl.Communicator.init(
            nranks=size, rank=rank, unique_id=uid, config=config
        )
        wait_ready(comm, timeout)
    return comm


def destroy_communicator(
    comm: nccl.Communicator,
    device: torch.device,
    timeout: timedelta,
    *,
    failed: bool = False,
) -> None:
    if not comm.is_valid:
        return
    with torch.cuda.device(device):
        healthy = (Result.Success, Result.InProgress)
        if failed or comm.get_async_error() not in healthy:
            comm.abort()
            return
        comm.finalize()
        wait_ready(comm, timeout)
        comm.destroy()
