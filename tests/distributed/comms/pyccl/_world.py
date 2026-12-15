# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import json
import os
import socket
from contextlib import closing
from datetime import timedelta
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from torchpyimpl.distributed.comms.pyccl import testing as T


def world_size(limit: int = 8) -> int:
    return max(1, min(torch.cuda.device_count(), limit))


def _free_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_store(rank: int, size: int, port: int) -> dist.TCPStore:
    return dist.TCPStore(
        "127.0.0.1", port, size, is_master=rank == 0, timeout=timedelta(seconds=120)
    )


def _entry(
    rank: int,
    size: int,
    port: int,
    out_dir: str,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
) -> None:
    torch.cuda.set_device(rank % torch.cuda.device_count())
    result = fn(rank, size, make_store(rank, size, port), *args)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(result, f)


def run(
    fn: Callable[..., Any], size: int, tmp_path: pathlib.Path, *args: Any
) -> list[Any]:
    mp.spawn(
        _entry,
        args=(size, _free_port(), str(tmp_path), fn, args),
        nprocs=size,
        join=True,
    )
    results = []
    for rank in range(size):
        with open(tmp_path / f"rank{rank}.json") as f:
            results.append(json.load(f))
    return results


GUARD = 256
CANARY = 0x5A


def guarded(
    x: torch.Tensor, device: torch.device | str, offset: int = 0
) -> torch.Tensor:
    buf = torch.empty(x.numel() + offset + 2 * GUARD, dtype=x.dtype, device=device)
    buf.view(torch.uint8).fill_(CANARY)
    view = buf[GUARD + offset : GUARD + offset + x.numel()]
    view.copy_(x)
    return view


def guards_intact(view: torch.Tensor) -> bool:
    base = view.untyped_storage()
    whole = torch.empty(0, dtype=torch.uint8, device=view.device).set_(base)
    start = view.storage_offset() * view.element_size()
    end = start + view.numel() * view.element_size()
    outside = torch.cat([whole[:start], whole[end:]])
    return bool((outside == CANARY).all())


def digest(t: torch.Tensor) -> str:
    return hashlib.sha256(T.bits(t.detach().cpu()).numpy().tobytes()).hexdigest()


def compare(out: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    mismatch = T.first_bitwise_mismatch(out, expected)
    nan_out = torch.isnan(out.cpu())
    nan_expected = torch.isnan(expected.cpu())
    if mismatch is not None and bool((nan_out == nan_expected).all()):
        rest = T.first_bitwise_mismatch(
            out.cpu()[~nan_out].contiguous(), expected.cpu()[~nan_expected].contiguous()
        )
        mismatch = rest
    return {
        "equal": mismatch is None,
        "mismatch": mismatch,
        "digest": digest(out),
    }
