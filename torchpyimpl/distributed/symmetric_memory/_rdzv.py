# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import io
import threading
import weakref
from datetime import timedelta
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from torchpyimpl.distributed.symmetric_memory._comm import new_synthetic_id


if TYPE_CHECKING:
    from torch._C._distributed_c10d import Backend


_PREFIX = "torchpyimpl/symm_mem_rdzv"
_DEFAULT_TIMEOUT = timedelta(minutes=10)

_defaults: weakref.WeakKeyDictionary[dist.ProcessGroup, dist.ProcessGroupGloo] = (
    weakref.WeakKeyDictionary()
)
_group_locks: weakref.WeakKeyDictionary[dist.ProcessGroup, threading.Lock] = (
    weakref.WeakKeyDictionary()
)
_keys: weakref.WeakKeyDictionary[Backend, int] = weakref.WeakKeyDictionary()
_lock = threading.Lock()


def _group_timeout(group: dist.ProcessGroup) -> timedelta:
    for device in ("cuda", "cpu"):
        try:
            timeout = group._get_backend(torch.device(device)).options._timeout
        except (AttributeError, RuntimeError):
            continue
        if timeout.total_seconds() > 0:
            return timeout
    return _DEFAULT_TIMEOUT


def default_rdzv_backend(group: dist.ProcessGroup) -> dist.ProcessGroupGloo:
    with _lock:
        backend = _defaults.get(group)
        if backend is not None:
            return backend
        group_lock = _group_locks.setdefault(group, threading.Lock())
    with group_lock:
        with _lock:
            backend = _defaults.get(group)
        if backend is None:
            _, store = dist.distributed_c10d._world.pg_map[group]
            backend = dist.ProcessGroupGloo(
                dist.PrefixStore(_PREFIX, store),
                group.rank(),
                group.size(),
                _group_timeout(group),
            )
            with _lock:
                _defaults[group] = backend
    return backend


def rdzv_backend_key(backend: Backend) -> int:
    with _lock:
        key = _keys.get(backend)
        if key is None:
            key = _keys[backend] = new_synthetic_id()
    return key


def all_gather_object(backend: Backend, obj: object) -> list[object]:
    buf = io.BytesIO()
    torch.save(obj, buf)
    data = torch.frombuffer(bytearray(buf.getvalue()), dtype=torch.uint8)
    size = backend.size()
    sizes = [torch.zeros(1, dtype=torch.int64) for _ in range(size)]
    mine = torch.tensor([data.numel()], dtype=torch.int64)
    try:
        # pyrefly: ignore [missing-attribute]
        work = backend.allgather([sizes], [mine])
    except (RuntimeError, ValueError) as e:
        raise ValueError(
            f"rendezvous: the rendezvous backend {backend.name()} must run "
            "collectives on CPU tensors, for example ProcessGroupGloo"
        ) from e
    work.wait()
    lengths = [int(s.item()) for s in sizes]
    padded = torch.zeros(max(lengths), dtype=torch.uint8)
    padded[: data.numel()] = data
    gathered = [torch.empty_like(padded) for _ in range(size)]
    # pyrefly: ignore [missing-attribute]
    backend.allgather([gathered], [padded]).wait()
    return [
        torch.load(io.BytesIO(t[:n].numpy().tobytes()), weights_only=True)
        for t, n in zip(gathered, lengths, strict=True)
    ]
