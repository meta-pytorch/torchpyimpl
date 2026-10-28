# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import torch


BACKEND: str = "pynccl"


def world_size() -> int:
    return torch.cuda.device_count()
