# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import weakref
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

from torchpyimpl.distributed.comms.pyccl._status import Finding, Part, Record


class Family:
    def __init__(self) -> None:
        self._members: list[weakref.ref[Any]] = []

    def add(self, member: Any) -> None:
        self._members.append(weakref.ref(member))

    def members(self) -> list[Any]:
        alive = [m for ref in self._members if (m := ref()) is not None]
        self._members = [weakref.ref(m) for m in alive]
        return alive


class Named:
    def __init__(self, part: Part, name: str) -> None:
        self._part = part
        self._name = name

    def describe(self, record: Record, timeout: str) -> Finding | None:
        found = self._part.describe(record, timeout)
        if found is None:
            return None
        return Finding(f"in {self._name}: {found.text}", found.peer)


def family_parts(owner: Any, own: Sequence[Part], others: Sequence[Any]) -> list[Any]:
    parts: list[Any] = list(own)
    for member in others:
        if member is not owner:
            parts += [Named(p, member.name) for p in member.own_parts()]
    return parts
