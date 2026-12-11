# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import nccl.core as nccl
import pytest
import torch
import torch.distributed as dist

from torchpyimpl.distributed.backends.nccl._types import (
    check_tensor,
    nccl_view,
    single_tensor,
    to_nccl_reduce_op,
)


class _FakeRedOp:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


class _FakeComm:
    def __init__(self) -> None:
        self.created: list[tuple[Any, Any]] = []

    def create_pre_mul_sum(self, scalar: Any, datatype: Any) -> _FakeRedOp:
        self.created.append((scalar, datatype))
        return _FakeRedOp()


def _translate(op: dist.ReduceOp, tensor: torch.Tensor, comm: Any = None) -> Any:
    return to_nccl_reduce_op(comm, op, tensor)


def test_single_tensor() -> None:
    t = torch.zeros(1)
    assert single_tensor([t], "allreduce") is t
    for tensors in ([], [t, t]):
        with pytest.raises(ValueError, match="exactly one tensor"):
            single_tensor(tensors, "allreduce")


def test_nccl_view() -> None:
    real = torch.zeros(3)
    assert nccl_view(real) is real
    view = nccl_view(torch.zeros(3, dtype=torch.complex64))
    assert view.dtype == torch.float32 and view.shape == (3, 2)
    fp8 = torch.zeros(3, dtype=torch.float8_e4m3fn)
    assert nccl_view(fp8) is fp8
    view = nccl_view(torch.zeros(3, dtype=torch.float8_e4m3fnuz))
    assert view.dtype == torch.uint8 and view.shape == (3,)


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (dist.ReduceOp.SUM, nccl.SUM),
        (dist.ReduceOp.PRODUCT, nccl.PROD),
        (dist.ReduceOp.MIN, nccl.MIN),
        (dist.ReduceOp.MAX, nccl.MAX),
        (dist.ReduceOp.AVG, nccl.AVG),
    ],
)
def test_builtin_ops(op: dist.ReduceOp, expected: nccl.NcclRedOp) -> None:
    translated = _translate(dist.ReduceOp(op), torch.zeros(1))
    assert translated.op == expected and translated.custom is None


def test_accepts_bare_op_type() -> None:
    assert _translate(dist.ReduceOp.MAX, torch.zeros(1)).op == nccl.MAX


@pytest.mark.parametrize("op", ["BAND", "BOR", "BXOR"])
def test_bitwise_ops_rejected(op: str) -> None:
    with pytest.raises(ValueError, match=f"Cannot use .*{op}"):
        _translate(dist.ReduceOp(getattr(dist.ReduceOp, op)), torch.zeros(1))


def test_bool_sum_is_max_and_avg_rejected() -> None:
    t = torch.zeros(1, dtype=torch.bool)
    assert _translate(dist.ReduceOp(dist.ReduceOp.SUM), t).op == nccl.MAX
    assert _translate(dist.ReduceOp(dist.ReduceOp.MIN), t).op == nccl.MIN
    with pytest.raises(TypeError, match="AVG with boolean"):
        _translate(dist.ReduceOp(dist.ReduceOp.AVG), t)


def test_float8_reductions() -> None:
    sum_op = dist.ReduceOp(dist.ReduceOp.SUM)
    assert _translate(sum_op, torch.zeros(1, dtype=torch.float8_e5m2)).op == nccl.SUM
    with pytest.raises(
        RuntimeError, match="Unsupported Float8 type for NCCL reduction"
    ):
        _translate(sum_op, torch.zeros(1, dtype=torch.float8_e5m2fnuz))
    with pytest.raises(
        RuntimeError, match="Unsupported Float4 type for NCCL reduction"
    ):
        _translate(sum_op, torch.zeros(1, dtype=torch.float4_e2m1fn_x2))


@pytest.mark.parametrize("op", ["MIN", "MAX", "PRODUCT"])
def test_complex_rejects_non_linear_ops(op: str) -> None:
    t = torch.zeros(1, dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="complex"):
        _translate(dist.ReduceOp(getattr(dist.ReduceOp, op)), t)
    assert _translate(dist.ReduceOp(dist.ReduceOp.SUM), t).op == nccl.SUM


@pytest.mark.parametrize(
    ("dtype", "datatype"),
    [
        (torch.float16, nccl.FLOAT16),
        (torch.bfloat16, nccl.BFLOAT16),
        (torch.float32, nccl.FLOAT32),
        (torch.float64, nccl.FLOAT64),
        (torch.complex64, nccl.FLOAT32),
    ],
)
def test_pre_mul_sum_host_factor(dtype: torch.dtype, datatype: Any) -> None:
    comm = _FakeComm()
    translated = _translate(
        dist._make_nccl_premul_sum(0.375), torch.zeros(1, dtype=dtype), comm
    )
    ((raw, got_datatype),) = comm.created
    assert got_datatype == datatype
    real_dtype = nccl_view(torch.zeros(1, dtype=dtype)).dtype
    assert raw.size == 1
    assert torch.from_numpy(raw).view(real_dtype).item() == 0.375
    assert translated.op is translated.custom and translated.scalar is None
    translated.close()
    translated.close()
    assert translated.op.closed == 1


def test_pre_mul_sum_tensor_factor() -> None:
    comm = _FakeComm()
    factor = torch.tensor([0.5], dtype=torch.float64)
    translated = _translate(
        dist._make_nccl_premul_sum(factor), torch.zeros(4, dtype=torch.bfloat16), comm
    )
    ((scalar, datatype),) = comm.created
    assert datatype == nccl.BFLOAT16
    assert scalar is translated.scalar
    assert (
        scalar.dtype == torch.bfloat16 and scalar.shape == (1,) and scalar.item() == 0.5
    )
    assert translated.custom is translated.op


def test_pre_mul_sum_rejects_integer() -> None:
    with pytest.raises(RuntimeError, match="PreMulSum data type"):
        _translate(
            dist._make_nccl_premul_sum(2.0),
            torch.zeros(1, dtype=torch.int32),
            _FakeComm(),
        )


@pytest.mark.gpu
def test_check_tensor() -> None:
    device = torch.device("cuda", 0)
    check_tensor(torch.zeros(4, 4, device=device), device)
    check_tensor(
        torch.zeros(2, 3, 4, 5, device=device).to(memory_format=torch.channels_last),
        device,
    )
    with pytest.raises(ValueError, match="contiguous"):
        check_tensor(torch.zeros(4, 4, device=device).t(), device)
    with pytest.raises(ValueError, match="Expected tensor on cuda:0, got cpu"):
        check_tensor(torch.zeros(4), device)
    with pytest.raises(ValueError, match="dense tensors"):
        check_tensor(torch.zeros(4, 4, device=device).to_sparse(), device)
    for dtype in (torch.uint32, torch.uint64, torch.float8_e8m0fnu):
        check_tensor(torch.zeros(4, device=device).to(dtype), device)
    for dtype in (torch.int16, torch.uint16):
        with pytest.raises(RuntimeError, match="Unsupported tensor data type for NCCL"):
            check_tensor(torch.zeros(4, dtype=dtype, device=device), device)
    if torch.cuda.device_count() > 1:
        with pytest.raises(ValueError, match="Expected tensor on cuda:0"):
            check_tensor(torch.zeros(4, device="cuda:1"), device)
