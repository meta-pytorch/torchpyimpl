# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import os
import random
import socket
from contextlib import closing
from typing import Any, overload, TYPE_CHECKING

import torch
import torch.distributed as dist


if TYPE_CHECKING:
    from collections.abc import Callable

    Worker = Callable[..., None]


def free_port() -> int:
    with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
        ephemeral = int(f.read().split()[0])
    for port in random.sample(range(ephemeral // 2, ephemeral), 100):
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("Cannot find a free port below the ephemeral port range")


@overload
def dist_worker(fn: Worker) -> Worker: ...


@overload
def dist_worker(
    *, backend: str, bind_device: bool = True
) -> Callable[[Worker], Worker]: ...


def dist_worker(
    fn: Worker | None = None, *, backend: str = "nccl", bind_device: bool = True
) -> Worker | Callable[[Worker], Worker]:
    def wrap(fn: Worker) -> Worker:
        @functools.wraps(fn)
        def run(rank: int, world_size: int, port: int, *args: Any) -> None:
            os.environ.update(
                MASTER_ADDR="127.0.0.1",
                MASTER_PORT=str(port),
                RANK=str(rank),
                WORLD_SIZE=str(world_size),
                LOCAL_RANK=str(rank),
            )
            torch.set_num_threads(max(1, (os.cpu_count() or 1) // world_size))
            if backend == "gloo":
                dist.init_process_group(backend, rank=rank, world_size=world_size)
            elif bind_device:
                device = torch.device(f"cuda:{rank}")
                torch.cuda.set_device(device)
                dist.init_process_group(
                    backend, rank=rank, world_size=world_size, device_id=device
                )
            else:
                dist.init_process_group(backend, rank=rank, world_size=world_size)
            try:
                fn(rank, world_size, *args)
            finally:
                dist.destroy_process_group()

        return run

    return wrap if fn is None else wrap(fn)
