# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from torchpyimpl.distributed.comms.pyccl.device import status as S


GMEM = cute.AddressSpace.gmem
FLAG_BLOCKS: int = 512
PHASES: int = 9
P2P_READY: int = 2
P2P_DONE: int = 3
WINDOW_READY: int = 4
WINDOW_DONE: int = 5
ENTRY: int = 6
WS_PUSHED: int = 7
WS_REDUCED: int = 8


@cute.jit
def peer_base(table_addr: Int64, rank: Any) -> Int64:
    table = cute.make_ptr(Int64, table_addr, GMEM)
    return cute.arch.load((table + rank).llvm_ptr, Int64)


@cute.jit
def _spin_cas(
    addr: Int64,
    expect: cutlass.Constexpr[int],
    swap: cutlass.Constexpr[int],
    sem: cutlass.Constexpr[str],
    deadline: Int64,
    flag_table: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    flag = cute.make_ptr(Int32, addr, GMEM)
    seen = Int32(swap)
    spins = Int32(0)
    stop = Int32(0)
    while seen != Int32(expect):
        seen = cute.arch.atomic_cas(
            ptr=flag.llvm_ptr, cmp=Int32(expect), val=Int32(swap), sem=sem, scope="sys"
        )
        if seen != Int32(expect):
            spins = spins + Int32(1)
            if spins % Int32(S.CHECK_EVERY) == Int32(0):
                control = peer_base(flag_table, world_size)
                if S.check_flag(control, deadline, addr, bounded):
                    seen = Int32(expect)
                    stop = Int32(1)
    return stop


@cute.jit
def signal(
    addr: Int64,
    deadline: Int64,
    flag_table: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    return _spin_cas(addr, 0, 1, "release", deadline, flag_table, world_size, bounded)


@cute.jit
def wait(
    addr: Int64,
    deadline: Int64,
    flag_table: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    return _spin_cas(addr, 1, 0, "acquire", deadline, flag_table, world_size, bounded)


@cute.jit
def flag_addr(
    base: Int64,
    phase: cutlass.Constexpr[int],
    block: Any,
    src: Any,
    world_size: cutlass.Constexpr[int],
) -> Int64:
    return base + Int64(4) * Int64((phase * FLAG_BLOCKS + block) * world_size + src)


@cute.jit
def leave_if(stop: Int32) -> None:
    if S.block_any(stop) != Int32(0):
        S.exit_block()


@cute.jit
def enter(flag_table: Int64, world_size: cutlass.Constexpr[int]) -> None:
    control = peer_base(flag_table, world_size)
    leave_if(Int32(S.dead(control) != Int64(0)))


@cute.jit
def notify_peer(
    flag_table: Int64,
    peer: Any,
    phase: cutlass.Constexpr[int],
    src: Int32,
    world_size: cutlass.Constexpr[int],
) -> None:
    bidx, _, _ = cute.arch.block_idx()
    addr = flag_addr(peer_base(flag_table, peer), phase, bidx, src, world_size)
    cute.arch.fence_acq_rel_sys()
    cute.arch.red(
        cute.make_ptr(Int32, addr, GMEM).llvm_ptr,
        Int32(1),
        op="add",
        dtype="s32",
        sem="relaxed",
        scope="sys",
    )


@cute.jit
def wait_peer(
    flag_table: Int64,
    rank: Int32,
    phase: cutlass.Constexpr[int],
    src: Any,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> Int32:
    bidx, _, _ = cute.arch.block_idx()
    addr = flag_addr(peer_base(flag_table, rank), phase, bidx, src, world_size)
    flag = cute.make_ptr(Int32, addr, GMEM)
    seen = Int32(0)
    spins = Int32(0)
    while seen == Int32(0):
        seen = cute.arch.load(flag.llvm_ptr, Int32, sem="acquire", scope="sys")
        if seen == Int32(0):
            spins = spins + Int32(1)
            if spins % Int32(S.CHECK_EVERY) == Int32(0):
                control = peer_base(flag_table, world_size)
                if S.check_flag(control, deadline, addr, bounded):
                    seen = Int32(-1)
    stop = Int32(1)
    if seen > Int32(0):
        stop = Int32(0)
        cute.arch.red(
            flag.llvm_ptr, Int32(-1), op="add", dtype="s32", sem="relaxed", scope="sys"
        )
    return stop


@cute.jit
def block_barrier(
    flag_table: Int64,
    rank: Int32,
    phase: cutlass.Constexpr[int],
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    cute.arch.sync_threads()
    stop = Int32(0)
    if tidx < world_size and tidx != rank:
        notify_peer(flag_table, tidx, phase, rank, world_size)
        stop = wait_peer(flag_table, rank, phase, tidx, deadline, world_size, bounded)
    leave_if(stop)


@cute.jit
def block_notify(
    flag_table: Int64,
    peer: Int32,
    phase: cutlass.Constexpr[int],
    src: Int32,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.sync_threads()
    stop = Int32(0)
    if tidx == 0:
        cute.arch.fence_acq_rel_sys()
        flags = peer_base(flag_table, peer)
        stop = signal(
            flag_addr(flags, phase, bidx, src, world_size),
            deadline,
            flag_table,
            world_size,
            bounded,
        )
    leave_if(stop)


@cute.jit
def block_wait(
    flag_table: Int64,
    rank: Int32,
    phase: cutlass.Constexpr[int],
    src: Int32,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
    bounded: cutlass.Constexpr[bool],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    stop = Int32(0)
    if tidx == 0:
        flags = peer_base(flag_table, rank)
        stop = wait(
            flag_addr(flags, phase, bidx, src, world_size),
            deadline,
            flag_table,
            world_size,
            bounded,
        )
    leave_if(stop)


@cute.jit
def spin_ns(ns: Int64) -> None:
    start = cute.arch.globaltimer()
    while cute.arch.globaltimer() - start < ns:
        pass


def flag_slots(world_size: int) -> int:
    return PHASES * FLAG_BLOCKS * world_size


@cute.jit
def args_addr(base: Int64, src: Any, world_size: cutlass.Constexpr[int]) -> Int64:
    return base + Int64(4 * PHASES * FLAG_BLOCKS * world_size) + Int64(8) * Int64(src)
