# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import torch
import torch.distributed as dist

from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp


_RedOpType = dist.ReduceOp.RedOpType

_OPS: dict[_RedOpType, ReduceOp] = {
    dist.ReduceOp.SUM: ReduceOp.SUM,
    dist.ReduceOp.AVG: ReduceOp.AVG,
    dist.ReduceOp.PRODUCT: ReduceOp.PRODUCT,
    dist.ReduceOp.MIN: ReduceOp.MIN,
    dist.ReduceOp.MAX: ReduceOp.MAX,
    dist.ReduceOp.PREMUL_SUM: ReduceOp.PREMUL_SUM,
}
_BOOL_OPS: dict[_RedOpType, ReduceOp] = {
    dist.ReduceOp.SUM: ReduceOp.MAX,
    dist.ReduceOp.MAX: ReduceOp.MAX,
    dist.ReduceOp.PRODUCT: ReduceOp.MIN,
    dist.ReduceOp.MIN: ReduceOp.MIN,
}
_COMPLEX_OPS = frozenset(
    {dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.PREMUL_SUM}
)


def check_tensor(tensor: torch.Tensor, device: torch.device, op: str) -> None:
    if tensor.device != device:
        raise ValueError(f"pyccl {op}: the tensor is on {tensor.device}, not {device}")
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f"pyccl {op}: the tensor must be dense and contiguous")


def flat(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_complex():
        tensor = torch.view_as_real(tensor)
    return tensor.reshape(-1)


def reduction(
    reduce_op: dist.ReduceOp | _RedOpType, tensor: torch.Tensor
) -> tuple[torch.Tensor, ReduceOp, float | None]:
    kind = reduce_op if isinstance(reduce_op, _RedOpType) else reduce_op.op
    if tensor.dtype == torch.bool:
        if kind not in _BOOL_OPS:
            raise TypeError(f"pyccl cannot use {kind} with bool tensors")
        return tensor.view(torch.uint8).reshape(-1), _BOOL_OPS[kind], None
    if tensor.is_complex() and kind not in _COMPLEX_OPS:
        raise ValueError(f"pyccl cannot use {kind} with complex tensors")
    if kind not in _OPS:
        raise ValueError(f"pyccl cannot use {kind}")
    op = _OPS[kind]
    factor = None
    if op is ReduceOp.PREMUL_SUM:
        # pyrefly: ignore [missing-attribute]
        factor = _factor(reduce_op.factor)
    return flat(tensor), op, factor


def _factor(factor: float | torch.Tensor) -> float:
    if not isinstance(factor, torch.Tensor):
        return float(factor)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "pyccl: a PREMUL_SUM factor in a tensor needs a device read. Use a "
            "Python float in a CUDA graph capture"
        )
    return float(factor.item())
