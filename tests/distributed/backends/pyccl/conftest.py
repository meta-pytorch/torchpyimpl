# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools

import pytest
import torch

from torchpyimpl.distributed.symmetric_memory.backends._cuda_ipc import (
    cu_device_supports_multicast,
)


@functools.cache
def _multicast() -> bool:
    n = torch.cuda.device_count()
    return n >= 2 and all(cu_device_supports_multicast(d) for d in range(n))


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.get_closest_marker("multicast") is not None and not _multicast():
            item.add_marker(
                pytest.mark.skip(
                    reason="requires GPUs with NVLink SHARP (multicast) between them"
                )
            )
