# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import NamedTuple, Protocol, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence

import torch

from torchpyimpl.distributed.comms.pyccl.device import status as S


AFTER: str = (
    "The communicator cannot do more work. Close it and make a new communicator."
)


class PycclError(RuntimeError):
    def __init__(self, message: str, *, code: int = 0, peer: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.peer = peer


class Record(NamedTuple):
    code: int
    where: int
    a: int
    b: int


class Finding(NamedTuple):
    text: str
    peer: int | None


class Part(Protocol):
    def describe(self, record: Record, timeout: str) -> Finding | None: ...


class Status:
    def __init__(self, device: torch.device) -> None:
        self.words = torch.zeros(S.WORDS, dtype=torch.int64, pin_memory=True)
        self._view = self.words.numpy()
        control = [0] * S.CONTROL_WORDS
        control[S.RECORD] = int(self.words.data_ptr())
        self.control = torch.tensor(control, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        self.ptr = int(self.control.data_ptr())

    def abort(self) -> None:
        self._view[S.ABORT] = 1

    @property
    def stopped(self) -> bool:
        return bool(self._view[S.ABORT])

    def record(self) -> Record | None:
        code = int(self._view[S.CODE])
        if not code:
            return None
        v = self._view
        return Record(code, int(v[S.WHERE]), int(v[S.A]), int(v[S.B]))

    def error(
        self, name: str, rank: int, timeout_s: float, parts: Sequence[Part]
    ) -> PycclError | None:
        if not self.stopped:
            return None
        head = f"pyccl {name}: rank {rank}"
        record = self.record()
        if record is None:
            return PycclError(f"{head}: the communicator was aborted. {AFTER}")
        timeout = f"{timeout_s:g} s"
        for part in parts:
            found = part.describe(record, timeout)
            if found is not None:
                return PycclError(
                    f"{head}: {found.text}. {AFTER}",
                    code=record.code,
                    peer=found.peer,
                )
        return PycclError(
            f"{head}: a kernel stopped with error code {record.code} "
            f"(0x{record.where:x}, {record.a}, {record.b}). {AFTER}",
            code=record.code,
        )
