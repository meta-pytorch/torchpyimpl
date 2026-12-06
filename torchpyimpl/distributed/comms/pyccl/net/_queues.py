# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

from cuda.bindings import driver

from torchpyimpl.distributed.comms.pyccl.net import _fields as F
from torchpyimpl.distributed.comms.pyccl.net._memory import check, Doorbells, HostMaps


CQE_BYTES: int = 64
WQE_BYTES: int = 64
CQE_INVALID: int = 0xF
INVALID_LKEY: int = 0x100


def _power_of_two(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _validate(info: dict[str, Any]) -> None:
    problems = []
    if info["sq_wqe_stride"] != WQE_BYTES:
        problems.append(f"send WQE stride {info['sq_wqe_stride']}")
    for prefix in ("sq", "rq"):
        if info[f"{prefix}_cqe_size"] != CQE_BYTES:
            problems.append(f"{prefix} CQE size {info[f'{prefix}_cqe_size']}")
        if not _power_of_two(info[f"{prefix}_cqe_num"]):
            problems.append(f"{prefix} CQE count {info[f'{prefix}_cqe_num']}")
    if not _power_of_two(info["sq_wqe_num"]):
        problems.append(f"send WQE count {info['sq_wqe_num']}")
    if info["sq_cqe_addr"] == info["rq_cqe_addr"]:
        problems.append("the send and receive CQs are the same")
    if problems:
        raise RuntimeError(
            f"pyccl net: the mlx5 queue layout is not supported: {', '.join(problems)}"
        )


def _init_cq(base: int, count: int, dbrec: int) -> None:
    snapshot = bytearray(count * CQE_BYTES)
    check(driver.cuMemcpyDtoH(snapshot, base, len(snapshot)), "cuMemcpyDtoH")
    if any(snapshot[i * CQE_BYTES + 63] >> 4 != CQE_INVALID for i in range(count)):
        raise RuntimeError("pyccl net: a new CQ has a CQE that is not empty")
    check(
        driver.cuMemsetD2D8(
            base + CQE_BYTES - 1, CQE_BYTES, (CQE_INVALID << 4) | 1, 1, count
        ),
        "cuMemsetD2D8",
    )
    check(driver.cuMemsetD32(dbrec, 0, 1), "cuMemsetD32")


def _fill_rq(base: int, count: int, stride: int, dbrec: int) -> None:
    wqe = (bytes(4) + INVALID_LKEY.to_bytes(4, "big") + bytes(8)).ljust(stride, b"\0")
    check(driver.cuMemcpyHtoD(base, wqe * count, stride * count), "cuMemcpyHtoD")
    check(
        driver.cuMemcpyHtoD(dbrec, (count & 0xFFFF).to_bytes(4, "big"), 4),
        "cuMemcpyHtoD",
    )


def map_queues(
    qps: list[Any],
) -> tuple[list[dict[int, int]], list[int], HostMaps, Doorbells]:
    infos = [qp._mlx5dv_bridge_info() for qp in qps]
    maps = HostMaps()
    for info in infos:
        _validate(info)
        maps.add(info["sq_wqe_addr"], info["sq_wqe_num"] * WQE_BYTES)
        maps.add(info["sq_dbrec"], 4)
        maps.add(info["rq_wqe_addr"], info["rq_wqe_num"] * info["rcv_wqe_size"])
        maps.add(info["rq_dbrec"], 4)
        for prefix in ("sq", "rq"):
            maps.add(info[f"{prefix}_cqe_addr"], info[f"{prefix}_cqe_num"] * CQE_BYTES)
            maps.add(info[f"{prefix}_cq_dbrec"], 4)
    maps.register()
    bells = Doorbells()
    rows = []
    receives = []
    for info in infos:
        for prefix in ("sq", "rq"):
            _init_cq(
                maps.device(info[f"{prefix}_cqe_addr"]),
                info[f"{prefix}_cqe_num"],
                maps.device(info[f"{prefix}_cq_dbrec"]),
            )
        _fill_rq(
            maps.device(info["rq_wqe_addr"]),
            info["rq_wqe_num"],
            info["rcv_wqe_size"],
            maps.device(info["rq_dbrec"]),
        )
        sq_num, cq_num, rcq_num = (
            info["sq_wqe_num"],
            info["sq_cqe_num"],
            info["rq_cqe_num"],
        )
        rows.append(
            {
                F.SQ: maps.device(info["sq_wqe_addr"]),
                F.SQ_MASK: sq_num - 1,
                F.SQ_NUM: sq_num,
                F.QPN: info["sq_qpn"],
                F.SQ_DBREC: maps.device(info["sq_dbrec"]),
                F.DB: bells.device(info["sq_db"]),
                F.CQ: maps.device(info["sq_cqe_addr"]),
                F.CQ_MASK: cq_num - 1,
                F.CQ_LOG: cq_num.bit_length() - 1,
                F.CQ_NUM: cq_num,
                F.CQ_DBREC: maps.device(info["sq_cq_dbrec"]),
                F.RQ_DBREC: maps.device(info["rq_dbrec"]),
                F.RCQ: maps.device(info["rq_cqe_addr"]),
                F.RCQ_MASK: rcq_num - 1,
                F.RCQ_LOG: rcq_num.bit_length() - 1,
                F.RCQ_DBREC: maps.device(info["rq_cq_dbrec"]),
            }
        )
        receives.append(info["rq_wqe_num"])
    return rows, receives, maps, bells
