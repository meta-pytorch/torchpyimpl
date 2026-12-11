# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import nccl.core as nccl
import torch
import torch.distributed as dist


if TYPE_CHECKING:
    from collections.abc import Sequence

_RedOpType = dist.ReduceOp.RedOpType

_REDUCE_OPS: dict[_RedOpType, nccl.NcclRedOp] = {
    dist.ReduceOp.SUM: nccl.SUM,
    dist.ReduceOp.PRODUCT: nccl.PROD,
    dist.ReduceOp.MIN: nccl.MIN,
    dist.ReduceOp.MAX: nccl.MAX,
    dist.ReduceOp.AVG: nccl.AVG,
}

_COMPLEX_OPS = frozenset(
    {dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.PREMUL_SUM}
)

_PREMUL_DTYPES: dict[torch.dtype, nccl.NcclDataType] = {
    torch.float16: nccl.FLOAT16,
    torch.bfloat16: nccl.BFLOAT16,
    torch.float32: nccl.FLOAT32,
    torch.float64: nccl.FLOAT64,
}
_SAME_WIDTH_INT = {2: torch.int16, 4: torch.int32, 8: torch.int64}

_SUPPORTED_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int32,
        torch.uint32,
        torch.int64,
        torch.uint64,
        torch.bool,
        torch.complex32,
        torch.complex64,
        torch.complex128,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2fnuz,
        torch.float8_e8m0fnu,
        torch.float4_e2m1fn_x2,
    }
)

_DENSE_FORMATS = (
    torch.contiguous_format,
    torch.channels_last,
    torch.channels_last_3d,
)


def single_tensor(tensors: Sequence[torch.Tensor], op: str) -> torch.Tensor:
    if len(tensors) != 1:
        raise ValueError(
            f"pynccl {op} expects exactly one tensor per process, got "
            f"{len(tensors)}; multi-device tensor lists are not supported"
        )
    return tensors[0]


def check_tensor(tensor: torch.Tensor, device: torch.device) -> None:
    if tensor.device != device:
        raise ValueError(f"pynccl: Expected tensor on {device}, got {tensor.device}")
    if tensor.layout != torch.strided:
        raise ValueError(f"pynccl expects dense tensors, got {tensor.layout}")
    if not any(tensor.is_contiguous(memory_format=f) for f in _DENSE_FORMATS):
        raise ValueError("pynccl: Tensors must be contiguous")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(f"Unsupported tensor data type for NCCL: {tensor.dtype}")


def _is_byte_float8(dtype: torch.dtype) -> bool:
    return (
        dtype.is_floating_point
        and dtype.itemsize == 1
        and dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
    )


def nccl_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        return torch.view_as_real(tensor)
    return tensor.view(torch.uint8) if _is_byte_float8(tensor.dtype) else tensor


@dataclass
class NcclReduceOp:
    op: nccl.NcclRedOp | nccl.CustomRedOp
    custom: nccl.CustomRedOp | None = None
    scalar: torch.Tensor | None = None

    def close(self) -> None:
        if self.custom is not None:
            self.custom.close()
            self.custom = None


def to_nccl_reduce_op(
    comm: nccl.Communicator,
    reduce_op: dist.ReduceOp | _RedOpType,
    tensor: torch.Tensor,
) -> NcclReduceOp:
    op = reduce_op if isinstance(reduce_op, _RedOpType) else reduce_op.op
    if _is_byte_float8(tensor.dtype):
        kind = "Float4" if tensor.dtype == torch.float4_e2m1fn_x2 else "Float8"
        raise RuntimeError(
            f"Unsupported {kind} type for NCCL reduction: {tensor.dtype}"
        )
    if tensor.is_complex() and op not in _COMPLEX_OPS:
        raise RuntimeError(f"pynccl does not support {op} on complex tensors")
    if tensor.dtype == torch.bool:
        if op == dist.ReduceOp.SUM:
            return NcclReduceOp(nccl.MAX)
        if op == dist.ReduceOp.AVG:
            raise TypeError("Cannot use ReduceOp.AVG with boolean inputs")
    if op == dist.ReduceOp.PREMUL_SUM:
        # pyrefly: ignore [missing-attribute]
        return _pre_mul_sum(comm, reduce_op.factor, nccl_view(tensor))
    try:
        return NcclReduceOp(_REDUCE_OPS[op])
    except KeyError:
        raise ValueError(f"Cannot use {op} with pynccl") from None


def _pre_mul_sum(
    comm: nccl.Communicator, factor: float | torch.Tensor, tensor: torch.Tensor
) -> NcclReduceOp:
    datatype = _PREMUL_DTYPES.get(tensor.dtype)
    if datatype is None:
        raise RuntimeError(
            "PreMulSum data type must be half, float, bfloat16 or double, got "
            f"{tensor.dtype}"
        )
    if isinstance(factor, torch.Tensor):
        scalar = factor.to(device=tensor.device, dtype=tensor.dtype).reshape(1)
        custom = comm.create_pre_mul_sum(scalar, datatype)
        return NcclReduceOp(custom, custom=custom, scalar=scalar)
    bits = _SAME_WIDTH_INT[tensor.element_size()]
    raw = torch.tensor([factor], dtype=tensor.dtype).view(bits).numpy()
    custom = comm.create_pre_mul_sum(raw, datatype)
    return NcclReduceOp(custom, custom=custom)
