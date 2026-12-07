# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import enum

import torch


class ReduceOp(enum.IntEnum):
    SUM = 0
    AVG = 1
    PRODUCT = 2
    MIN = 3
    MAX = 4
    PREMUL_SUM = 5


ACC_DTYPES: dict[torch.dtype, torch.dtype] = {
    torch.bfloat16: torch.float32,
    torch.float16: torch.float32,
    torch.float32: torch.float32,
    torch.float64: torch.float64,
    torch.float8_e4m3fn: torch.float32,
    torch.float8_e5m2: torch.float32,
    torch.int8: torch.int8,
    torch.uint8: torch.uint8,
    torch.int32: torch.int32,
    torch.uint32: torch.uint32,
    torch.int64: torch.int64,
    torch.uint64: torch.uint64,
}

LEVEL_ONE_OPS: dict[ReduceOp, ReduceOp] = {
    ReduceOp.AVG: ReduceOp.SUM,
    ReduceOp.PREMUL_SUM: ReduceOp.SUM,
}


def check(name: str, op: ReduceOp, dtype: torch.dtype, factor: float | None) -> None:
    if dtype not in ACC_DTYPES:
        raise TypeError(
            f"{name}: dtype {dtype} is not supported; use one of "
            f"{sorted(str(d) for d in ACC_DTYPES)}"
        )
    if op is ReduceOp.PREMUL_SUM:
        if not dtype.is_floating_point:
            raise TypeError(f"{name}: PREMUL_SUM needs a floating-point dtype")
        if factor is None:
            raise ValueError(f"{name}: PREMUL_SUM needs a factor")
    elif factor is not None:
        raise ValueError(f"{name}: only PREMUL_SUM uses a factor, the op is {op.name}")


def check_output(name: str, input: torch.dtype, output: torch.dtype) -> None:
    if output not in (input, ACC_DTYPES.get(input)):
        raise TypeError(
            f"{name}: the output dtype must be the input dtype {input} or its "
            f"accumulation dtype {ACC_DTYPES.get(input)}, got {output}"
        )
