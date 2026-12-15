# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING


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
def _send_lane(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    src: Int64,
    nbytes: Int64,
    wlen: Int64,
    sub: Int64,
    row: Int64,
    k: Int64,
    lane_bytes: Int64,
    slot_bytes: Int64,
    deadline: Int64,
    slots: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    s = row * Int64(F.STATE)
    sent = M.load_i64(state, s + F.SENT)
    cute.arch.sync_threads()
    windows = (nbytes + wlen - Int64(1)) // wlen
    off = k * sub
    lane = k * lane_bytes
    recv = Int64(slots) * slot_bytes
    for it in cutlass.range(Int32(windows)):
        w = Int64(it)
        base = w * wlen
        length = _clamp(_clamp(nbytes - base, wlen) - off, sub)
        if length > Int64(0):
            p = (sent + w) % Int64(slots)
            if tidx == 0:
                credited = M.load_i64(state, s + F.RCQ_CI)
                while sent + w - credited >= Int64(slots):
                    _receive(table, state, row, deadline, status, bounded)
                    credited = credited + Int64(1)
            cute.arch.sync_threads()
            _copy_units(
                region + p * slot_bytes + lane, src + base + off, length, dtype, vec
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
        last = _clamp(_clamp(nbytes - (windows - Int64(1)) * wlen, wlen) - off, sub)
        used = cutlass.max(windows - Int64(1) + cutlass.min(last, Int64(1)), Int64(0))
        M.store_i64(state, s + F.SENT, sent + used)


@cute.jit
def _recv_lane(
    table: Int64,
    state: Int64,
    status: Int64,
    region: Int64,
    dst: Int64,
    nbytes: Int64,
    wlen: Int64,
    sub: Int64,
    row: Int64,
    k: Int64,
    lane_bytes: Int64,
    slot_bytes: Int64,
    deadline: Int64,
    slots: cutlass.Constexpr[int],
    dtype: cutlass.Constexpr,
    vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    s = row * Int64(F.STATE)
    received = M.load_i64(state, s + F.RCQ_CI)
    cute.arch.sync_threads()
    windows = (nbytes + wlen - Int64(1)) // wlen
    off = k * sub
    lane = k * lane_bytes
    recv = Int64(slots) * slot_bytes
    for it in cutlass.range(Int32(windows)):
        w = Int64(it)
        base = w * wlen
        length = _clamp(_clamp(nbytes - base, wlen) - off, sub)
        if length > Int64(0):
            p = (received + w) % Int64(slots)
            if tidx == 0:
                _receive(table, state, row, deadline, status, bounded)
            cute.arch.sync_threads()
            _copy_units(
                dst + base + off,
                region + recv + p * slot_bytes + lane,
                length,
                dtype,
                vec,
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
    send_table: Int64,
    send_state: Int64,
    send_err: Int64,
    send_region: Int64,
    send_src: Int64,
    send_n: Int64,
    send_wlen: Int64,
    send_sub: Int64,
    send_row: Int64,
    send_lane_bytes: Int64,
    send_lanes: Int32,
    recv_table: Int64,
    recv_state: Int64,
    recv_err: Int64,
    recv_region: Int64,
    recv_dst: Int64,
    recv_n: Int64,
    recv_wlen: Int64,
    recv_sub: Int64,
    recv_row: Int64,
    recv_lane_bytes: Int64,
    recv_lanes: Int32,
    timeout_ns: Int64,
    slots: cutlass.Constexpr[int],
    send_dtype: cutlass.Constexpr,
    send_vec: cutlass.Constexpr[int],
    recv_dtype: cutlass.Constexpr,
    recv_vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    if send_n >= 0:
        bidx, _, _ = cute.arch.block_idx()
        deadline = cute.arch.globaltimer() + timeout_ns
        if bidx < send_lanes:
            k = Int64(bidx)
            _send_lane(
                send_table,
                send_state,
                send_err,
                send_region,
                send_src,
                send_n,
                send_wlen,
                send_sub,
                send_row + k,
                k,
                send_lane_bytes,
                send_lane_bytes * Int64(send_lanes),
                deadline,
                slots,
                send_dtype,
                send_vec,
                bounded,
            )
        else:
            k = Int64(bidx - send_lanes)
            _recv_lane(
                recv_table,
                recv_state,
                recv_err,
                recv_region,
                recv_dst,
                recv_n,
                recv_wlen,
                recv_sub,
                recv_row + k,
                k,
                recv_lane_bytes,
                recv_lane_bytes * Int64(recv_lanes),
                deadline,
                slots,
                recv_dtype,
                recv_vec,
                bounded,
            )


@cute.jit
def _launch(
    send_table: Int64,
    send_state: Int64,
    send_err: Int64,
    send_region: Int64,
    send_src: Int64,
    send_n: Int64,
    send_wlen: Int64,
    send_sub: Int64,
    send_row: Int64,
    send_lane_bytes: Int64,
    send_lanes: Int32,
    recv_table: Int64,
    recv_state: Int64,
    recv_err: Int64,
    recv_region: Int64,
    recv_dst: Int64,
    recv_n: Int64,
    recv_wlen: Int64,
    recv_sub: Int64,
    recv_row: Int64,
    recv_lane_bytes: Int64,
    recv_lanes: Int32,
    timeout_ns: Int64,
    slots: cutlass.Constexpr[int],
    send_dtype: cutlass.Constexpr,
    send_vec: cutlass.Constexpr[int],
    recv_dtype: cutlass.Constexpr,
    recv_vec: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _pyccl_net_p2p_kernel(
        send_table,
        send_state,
        send_err,
        send_region,
        send_src,
        send_n,
        send_wlen,
        send_sub,
        send_row,
        send_lane_bytes,
        send_lanes,
        recv_table,
        recv_state,
        recv_err,
        recv_region,
        recv_dst,
        recv_n,
        recv_wlen,
        recv_sub,
        recv_row,
        recv_lane_bytes,
        recv_lanes,
        timeout_ns,
        slots,
        send_dtype,
        send_vec,
        recv_dtype,
        recv_vec,
        bounded,
    ).launch(
        grid=[send_lanes + recv_lanes, 1, 1],
        block=[THREADS, 1, 1],
        smem=0,
        stream=stream,
        min_blocks_per_mp=BLOCKS_PER_SM,
    )


@cache
def kernel(
    slots: int, send_unit: int, recv_unit: int, bounded: bool, device: int
) -> Callable[..., None]:
    i64, i32 = Int64(0), Int32(0)
    side = (i64,) * 10 + (i32,)
    with torch.cuda.device(device):
        return compile_and_load(
            _launch,
            (
                *side,
                *side,
                i64,
                slots,
                *COPY_UNITS[send_unit],
                *COPY_UNITS[recv_unit],
                bounded,
                compile_stream(),
            ),
            (0, 0, 0, 0, 0, SKIP, 1, 0, 0, 0, 1, *[0] * 10, 0, 0, raw_stream()),
        )
