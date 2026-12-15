# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver
from cutlass import Int64

from torchpyimpl.distributed.comms.pyccl.device.sync import GMEM


THREADS: int = 512
VEC_BYTES: int = 16
NO_DELAY: tuple[int, int] = (-1, 0)
WARMUP: int = -1

CUTE_DTYPES: dict[torch.dtype, type[cutlass.Numeric]] = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
}


@cute.jit
def vec_tensor(
    base: Int64, index: Any, dtype: cutlass.Constexpr, vec: cutlass.Constexpr[int]
) -> cute.Tensor:
    nbytes = vec * dtype.width // 8
    ptr = cute.make_ptr(dtype, base + Int64(index) * nbytes, GMEM, assumed_align=nbytes)
    return cute.make_tensor(ptr, cute.make_layout(vec))


def compile_stream() -> cuda_driver.CUstream:
    return cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)


def raw_stream() -> int:
    return torch.cuda.current_stream().cuda_stream
