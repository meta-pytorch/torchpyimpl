# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from datetime import timedelta

import torch

from torchpyimpl.distributed.comms.pyccl._communicator import (
    Communicator,
    flag_area_bytes,
)


def virtual_world(
    world_size: int,
    *,
    scratch_bytes: int,
    timeout: timedelta,
    device: int = 0,
) -> list[Communicator]:
    row = flag_area_bytes(world_size) + scratch_bytes
    buffers = torch.zeros(world_size, row, dtype=torch.uint8, device=f"cuda:{device}")
    torch.cuda.synchronize(device)
    return [
        Communicator._over_buffers(
            buffers, rank, scratch_bytes=scratch_bytes, timeout=timeout
        )
        for rank in range(world_size)
    ]
