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


def check_color(color: int | None) -> None:
    if color is not None and color < 0:
        raise ValueError(f"split: the color must be None or not negative, got {color}")


def split_members(
    store: dist.Store,
    prefix: str,
    rank: int,
    world_size: int,
    color: int | None,
    key: int,
    *,
    share: bool = False,
) -> list[int]:
    if color is not None and color < 0:
        store.set(f"{prefix}/{rank}", f"- {int(share)}")
        check_color(color)
    entry = "-" if color is None else f"{color} {key}"
    store.set(f"{prefix}/{rank}", f"{entry} {int(share)}")
    values = store.multi_get([f"{prefix}/{r}" for r in range(world_size)])
    entries = []
    shares = []
    for r, value in enumerate(values):
        *head, flag = value.decode().split()
        shares.append(flag == "1")
        if head != ["-"]:
            c, k = (int(v) for v in head)
            entries.append((c, k, r))
    if any(s != shares[0] for s in shares):
        raise ValueError(
            f"split: all ranks must give the same value of share. share by rank: "
            f"{shares}"
        )
    return [r for c, _, r in sorted(entries) if c == color]


def check_shrink_share(abort: bool, shared: bool) -> None:
    if abort:
        raise ValueError(
            "shrink: do not use share=True with abort=True. The abort stops the "
            "parent, and a shared child uses the status record and the buffers of "
            "the parent"
        )
    if not shared:
        raise ValueError(
            "shrink: share=True needs a communicator that shares its buffers "
            "already: a shared child, or a communicator after a shared split. The "
            "excluded ranks do not call shrink, so they cannot start to share now"
        )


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
