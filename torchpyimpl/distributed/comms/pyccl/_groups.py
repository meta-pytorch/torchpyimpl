# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch.distributed as dist


def split_members(
    store: dist.Store,
    prefix: str,
    rank: int,
    world_size: int,
    color: int | None,
    key: int,
) -> list[int]:
    if color is not None and color < 0:
        store.set(f"{prefix}/{rank}", "-")
        raise ValueError(f"split: the color must be None or not negative, got {color}")
    store.set(f"{prefix}/{rank}", "-" if color is None else f"{color} {key}")
    values = store.multi_get([f"{prefix}/{r}" for r in range(world_size)])
    entries = []
    for r, value in enumerate(values):
        text = value.decode()
        if text != "-":
            c, k = (int(v) for v in text.split())
            entries.append((c, k, r))
    return [r for c, _, r in sorted(entries) if c == color]


def shrink_tag(ranks: Sequence[int]) -> str:
    return hashlib.sha256(",".join(map(str, ranks)).encode()).hexdigest()[:16]


def survivors(world_size: int, rank: int, exclude: Sequence[int]) -> list[int]:
    excluded = set(exclude)
    if not excluded:
        raise ValueError("shrink: give at least one rank to exclude")
    bad = sorted(r for r in excluded if not 0 <= r < world_size)
    if bad:
        raise ValueError(f"shrink: ranks {bad} are not in a world of {world_size}")
    if rank in excluded:
        raise ValueError(f"shrink: rank {rank} is excluded and cannot call shrink")
    return [r for r in range(world_size) if r not in excluded]
