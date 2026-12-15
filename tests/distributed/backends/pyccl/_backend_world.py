# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import os
import socket
from contextlib import closing
from datetime import timedelta
from typing import Any, TYPE_CHECKING

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.backends.pyccl import PycclOptions, register
from torchpyimpl.distributed.comms.pyccl.net._nic import available


if TYPE_CHECKING:
    from collections.abc import Callable

    Worker = Callable[..., None]


SHORT: timedelta = timedelta(seconds=60)


def world_size() -> int:
    return torch.cuda.device_count()


NODE_COUNTS: tuple[Any, ...] = (
    1,
    pytest.param(
        2,
        marks=pytest.mark.skipif(
            world_size() < 2 or not available(),
            reason="needs 2 GPUs, ibverbs and an active RDMA NIC",
        ),
    ),
)


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn(
    fn: Worker,
    *args: Any,
    nodes: int = 1,
    options: dict[str, Any] | None = None,
    timeout: timedelta | None = None,
) -> None:
    size = world_size()
    mp.spawn(
        fn,
        args=(size, _free_port(), nodes, options, timeout, *args),
        nprocs=size,
        join=True,
    )


def pyccl_worker(fn: Worker) -> Worker:
    @functools.wraps(fn)
    def run(
        rank: int,
        size: int,
        port: int,
        nodes: int,
        options: dict[str, Any] | None,
        timeout: timedelta | None,
        *args: Any,
    ) -> None:
        if nodes > 1:
            os.environ["PYCCL_NODE"] = f"node{rank * nodes // size}"
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK=str(rank),
            WORLD_SIZE=str(size),
            LOCAL_RANK=str(rank),
        )
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
        register()
        dist.init_process_group(
            "pyccl",
            rank=rank,
            world_size=size,
            device_id=device,
            pg_options=None if options is None else PycclOptions(**options),
            **({} if timeout is None else {"timeout": timeout}),
        )
        try:
            fn(rank, size, *args)
        finally:
            dist.destroy_process_group()

    return run
