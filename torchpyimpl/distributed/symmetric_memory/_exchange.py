# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pickle
import threading

import torch.distributed as dist


class StoreGroup:
    __slots__ = (
        "__weakref__",
        "_lock",
        "_seq",
        "name",
        "rank",
        "store",
        "timeout_ms",
        "world_size",
    )

    def __init__(
        self,
        store: dist.Store,
        rank: int,
        world_size: int,
        name: str,
        timeout_ms: int = 0,
    ) -> None:
        if world_size <= 0:
            raise ValueError(
                f"StoreGroup: world_size must be positive, got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(
                f"StoreGroup: rank {rank} is out of range for world_size {world_size}"
            )
        if not name:
            raise ValueError("StoreGroup: name must not be empty")
        if timeout_ms < 0:
            raise ValueError(f"StoreGroup: timeout_ms must be >= 0, got {timeout_ms}")
        self.store = store
        self.rank = rank
        self.world_size = world_size
        self.name = name
        self.timeout_ms = timeout_ms
        self._seq = 0
        self._lock = threading.Lock()

    def __repr__(self) -> str:
        return (
            f"StoreGroup(name={self.name!r}, rank={self.rank}, "
            f"world_size={self.world_size})"
        )

    def all_gather_object(self, obj: object) -> list[object]:
        with self._lock:
            seq = self._seq
            self._seq += 1
        prefix = f"{self.name}/{seq}"
        # pyrefly: ignore [bad-argument-type]
        self.store.set(f"{prefix}/{self.rank}", pickle.dumps(obj))
        gathered = [
            pickle.loads(self.store.get(f"{prefix}/{r}"))
            for r in range(self.world_size)
        ]
        if self.store.add(f"{prefix}/done", 1) == self.world_size:
            for r in range(self.world_size):
                self.store.delete_key(f"{prefix}/{r}")
            self.store.delete_key(f"{prefix}/done")
        return gathered

    def barrier(self) -> None:
        self.all_gather_object(None)


Group = dist.ProcessGroup | StoreGroup


def group_rank(group: Group) -> int:
    if isinstance(group, StoreGroup):
        return group.rank
    return dist.get_rank(group)


def group_size(group: Group) -> int:
    if isinstance(group, StoreGroup):
        return group.world_size
    return dist.get_world_size(group)


def all_gather_object(group: Group, obj: object) -> list[object]:
    if isinstance(group, StoreGroup):
        return group.all_gather_object(obj)
    gathered: list[object] = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, obj, group=group)
    return gathered
