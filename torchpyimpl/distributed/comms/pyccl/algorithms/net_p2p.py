# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.comms.pyccl._jit import compile_and_load
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    compile_stream,
    COPY_UNITS,
    raw_stream,
    THREADS,
    VEC_BYTES,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.net import (
    _clamp,
    _copy_units,
    _post,
    _receive,
    BLOCKS_PER_SM,
    SKIP,
)
from torchpyimpl.distributed.comms.pyccl.device import mlx5 as M
from torchpyimpl.distributed.comms.pyccl.net import _fields as F


SLOTS: int = 4
SIDES: int = 4
TABLE, STATE, REGION, ROW = range(4)
LINK_WORDS: int = 4
NO_SIDE: tuple[int, int, int, int, int] = (0, 0, 0, 1, VEC_BYTES)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


@dataclass(frozen=True)
class LinkLayout:
    lanes: int
    slots: int
    lane_bytes: int

    @property
    def slot_bytes(self) -> int:
        return self.lanes * self.lane_bytes

    @property
    def recv(self) -> int:
        return self.slots * self.slot_bytes

    def windows(self, nbytes: int) -> tuple[int, int]:
        if nbytes == 0:
            return 1, 0
        grain = self.lanes * VEC_BYTES
        count = _ceil_div(nbytes, self.slot_bytes)
        wlen = _ceil_div(_ceil_div(nbytes, count), grain) * grain
        return wlen, wlen // self.lanes


def region_bytes(chunk_bytes: int, slots: int = SLOTS) -> int:
    return 2 * slots * max(chunk_bytes, VEC_BYTES)


def link_layout(chunk_bytes: int, lanes: int, slots: int = SLOTS) -> LinkLayout:
    lane = max(VEC_BYTES, chunk_bytes // lanes // VEC_BYTES * VEC_BYTES)
    return LinkLayout(lanes, slots, lane)


@cute.jit
def _pick(t: Int32, values: Any) -> Any:
    v = values[0]
    for i in cutlass.range_constexpr(1, len(values)):
        if t == Int32(i):
            v = values[i]
    return v


@cute.jit
def _copy(dst: Int64, src: Int64, nbytes: Int64, unit: Int32) -> None:
    if unit == Int32(16):
        _copy_units(dst, src, nbytes, *COPY_UNITS[16])
    elif unit == Int32(8):
        _copy_units(dst, src, nbytes, *COPY_UNITS[8])
    elif unit == Int32(4):
        _copy_units(dst, src, nbytes, *COPY_UNITS[4])
    elif unit == Int32(2):
        _copy_units(dst, src, nbytes, *COPY_UNITS[2])
    else:
        _copy_units(dst, src, nbytes, *COPY_UNITS[1])


@cute.jit
def _windows(sides: Any, sides_n: cutlass.Constexpr[int]) -> Int64:
    total = Int64(0)
    for t in cutlass.range_constexpr(sides_n):
        _, _, n, wlen, _ = sides[t]
        total = cutlass.max(total, (n + wlen - Int64(1)) // wlen)
    return total


@cute.jit
def _counts(
    sides: Any,
    k: Int64,
    field: cutlass.Constexpr[int],
    sides_n: cutlass.Constexpr[int],
) -> list[Int64]:
    counts = []
    for t in cutlass.range_constexpr(sides_n):
        link, _, n, _, _ = sides[t]
        count = Int64(0)
        if n > Int64(0):
            state = M.load_i64(link, STATE)
            row = M.load_i64(link, ROW) + k
            count = M.load_i64(state, row * Int64(F.STATE) + Int64(field))
        counts.append(count)
    return counts


@cute.jit
def _send_lanes(
    status: Int64,
    sides: Any,
    used: Int32,
    k: Int64,
    lanes: Int64,
    lane_bytes: Int64,
    deadline: Int64,
    slots: cutlass.Constexpr[int],
    sides_n: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    starts = _counts(sides, k, F.SENT, sides_n)
    cute.arch.sync_threads()
    slot_bytes = lane_bytes * lanes
    lane = k * lane_bytes
    recv = Int64(slots) * slot_bytes
    for it in cutlass.range(Int32(_windows(sides, sides_n))):
        w = Int64(it)
        for t in cutlass.range(used):
            link = _pick(t, [s[0] for s in sides])
            src = _pick(t, [s[1] for s in sides])
            nbytes = _pick(t, [s[2] for s in sides])
            wlen = _pick(t, [s[3] for s in sides])
            unit = _pick(t, [s[4] for s in sides])
            sent = _pick(t, starts)
            sub = wlen // lanes
            length = _clamp(_clamp(nbytes - w * wlen, wlen) - k * sub, sub)
            if length > Int64(0):
                table = M.load_i64(link, TABLE)
                state = M.load_i64(link, STATE)
                region = M.load_i64(link, REGION)
                row = M.load_i64(link, ROW) + k
                p = (sent + w) % Int64(slots)
                if tidx == 0:
                    credited = M.load_i64(state, row * Int64(F.STATE) + F.RCQ_CI)
                    while sent + w - credited >= Int64(slots):
                        _receive(table, state, row, deadline, status, bounded)
                        credited = credited + Int64(1)
                cute.arch.sync_threads()
                _copy(
                    region + p * slot_bytes + lane,
                    src + w * wlen + k * sub,
                    length,
                    unit,
                )
                cute.arch.sync_threads()
                if tidx == 0:
                    _post(
                        table,
                        state,
                        row,
                        recv + p * slot_bytes + lane,
                        p * slot_bytes + lane,
                        length,
                        True,
                        2 * slots,
                        deadline,
                        status,
                        bounded,
                    )
    if tidx == 0:
        for t in cutlass.range_constexpr(sides_n):
            link, _, nbytes, wlen, _ = sides[t]
            if nbytes > Int64(0):
                windows = (nbytes + wlen - Int64(1)) // wlen
                sub = wlen // lanes
                last = _clamp(
                    _clamp(nbytes - (windows - Int64(1)) * wlen, wlen) - k * sub, sub
                )
                filled = windows - Int64(1) + cutlass.min(last, Int64(1))
                state = M.load_i64(link, STATE)
                row = M.load_i64(link, ROW) + k
                M.store_i64(state, row * Int64(F.STATE) + F.SENT, starts[t] + filled)


@cute.jit
def _recv_lanes(
    status: Int64,
    sides: Any,
    used: Int32,
    k: Int64,
    lanes: Int64,
    lane_bytes: Int64,
    deadline: Int64,
    slots: cutlass.Constexpr[int],
    sides_n: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    starts = _counts(sides, k, F.RCQ_CI, sides_n)
    cute.arch.sync_threads()
    slot_bytes = lane_bytes * lanes
    lane = k * lane_bytes
    recv = Int64(slots) * slot_bytes
    for it in cutlass.range(Int32(_windows(sides, sides_n))):
        w = Int64(it)
        for t in cutlass.range(used):
            link = _pick(t, [s[0] for s in sides])
            dst = _pick(t, [s[1] for s in sides])
            nbytes = _pick(t, [s[2] for s in sides])
            wlen = _pick(t, [s[3] for s in sides])
            unit = _pick(t, [s[4] for s in sides])
            received = _pick(t, starts)
            sub = wlen // lanes
            length = _clamp(_clamp(nbytes - w * wlen, wlen) - k * sub, sub)
            if length > Int64(0):
                table = M.load_i64(link, TABLE)
                state = M.load_i64(link, STATE)
                region = M.load_i64(link, REGION)
                row = M.load_i64(link, ROW) + k
                p = (received + w) % Int64(slots)
                if tidx == 0:
                    _receive(table, state, row, deadline, status, bounded)
                cute.arch.sync_threads()
                _copy(
                    dst + w * wlen + k * sub,
                    region + recv + p * slot_bytes + lane,
                    length,
                    unit,
                )
                cute.arch.sync_threads()
                if tidx == 0:
                    _post(
                        table,
                        state,
                        row,
                        Int64(0),
                        Int64(0),
                        Int64(0),
                        True,
                        2 * slots,
                        deadline,
                        status,
                        bounded,
                    )


@cute.kernel
def _pyccl_net_p2p_kernel(
    status: Int64,
    sends: tuple,
    recvs: tuple,
    send_used: Int32,
    recv_used: Int32,
    lanes: Int32,
    lane_bytes: Int64,
    timeout_ns: Int64,
    slots: cutlass.Constexpr[int],
    sides_n: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if lanes >= 0:
        send_ctas = lanes * cutlass.min(send_used, Int32(1))
        bidx, _, _ = cute.arch.block_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        if bidx < send_ctas:
            _send_lanes(
                status,
                sends,
                send_used,
                Int64(bidx),
                Int64(lanes),
                lane_bytes,
                deadline,
                slots,
                sides_n,
                bounded,
            )
        else:
            _recv_lanes(
                status,
                recvs,
                recv_used,
                Int64(bidx - send_ctas),
                Int64(lanes),
                lane_bytes,
                deadline,
                slots,
                sides_n,
                bounded,
            )


@cute.jit
def _launch(
    status: Int64,
    sends: tuple,
    recvs: tuple,
    send_used: Int32,
    recv_used: Int32,
    ctas: Int32,
    lanes: Int32,
    lane_bytes: Int64,
    timeout_ns: Int64,
    slots: cutlass.Constexpr[int],
    sides_n: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_p2p_kernel(
        status,
        sends,
        recvs,
        send_used,
        recv_used,
        lanes,
        lane_bytes,
        timeout_ns,
        slots,
        sides_n,
        bounded,
    ).launch(
        grid=[ctas, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cache
def kernel(slots: int, sides: int, bounded: bool, device: int) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    side = (i64, i64, i64, i64, i32)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                i64,
                (side,) * sides,
                (side,) * sides,
                i32,
                i32,
                i32,
                i32,
                i64,
                i64,
                slots,
                sides,
                bounded,
                compile_stream(),
            ),
            (
                0,
                (NO_SIDE,) * sides,
                (NO_SIDE,) * sides,
                0,
                0,
                1,
                SKIP,
                0,
                0,
                raw_stream(),
            ),
        )
