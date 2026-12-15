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
from cutlass._mlir.dialects import llvm


GMEM = cute.AddressSpace.gmem
FLAG_BLOCKS: int = 512
PHASES: int = 4
P2P_READY: int = 2
P2P_DONE: int = 3


@cute.jit
def peer_base(table_addr: Int64, rank: Any) -> Int64:
    table = cute.make_ptr(Int64, table_addr, GMEM)
    return cute.arch.load((table + rank).llvm_ptr, Int64)


@cute.jit
def _spin_cas(
    flag: cute.Pointer,
    expect: cutlass.Constexpr[int],
    swap: cutlass.Constexpr[int],
    sem: cutlass.Constexpr[str],
    deadline: Int64,
    bounded: cutlass.Constexpr[bool],
) -> None:
    seen = Int32(swap)
    while seen != Int32(expect):
        seen = cute.arch.atomic_cas(
            ptr=flag.llvm_ptr, cmp=Int32(expect), val=Int32(swap), sem=sem, scope="sys"
        )
        if cutlass.const_expr(bounded):
            if seen != Int32(expect) and cute.arch.globaltimer() > deadline:
                llvm.intr_trap()


@cute.jit
def signal(
    flag: cute.Pointer, deadline: Int64, bounded: cutlass.Constexpr[bool]
) -> None:
    _spin_cas(flag, 0, 1, "release", deadline, bounded)


@cute.jit
def wait(flag: cute.Pointer, deadline: Int64, bounded: cutlass.Constexpr[bool]) -> None:
    _spin_cas(flag, 1, 0, "acquire", deadline, bounded)


@cute.jit
def flag_ptr(
    base: Int64,
    phase: cutlass.Constexpr[int],
    block: Any,
    src: Any,
    world_size: cutlass.Constexpr[int],
) -> cute.Pointer:
    flags = cute.make_ptr(Int32, base, GMEM)
    return flags + ((phase * FLAG_BLOCKS + block) * world_size + src)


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
    bidx, _, _ = cute.arch.block_idx()
    cute.arch.sync_threads()
    if tidx < world_size and tidx != rank:
        cute.arch.fence_acq_rel_sys()
        peer = peer_base(flag_table, tidx)
        signal(flag_ptr(peer, phase, bidx, rank, world_size), deadline, bounded)
        mine = peer_base(flag_table, rank)
        wait(flag_ptr(mine, phase, bidx, tidx, world_size), deadline, bounded)
    cute.arch.sync_threads()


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
    if tidx == 0:
        cute.arch.fence_acq_rel_sys()
        flags = peer_base(flag_table, peer)
        signal(flag_ptr(flags, phase, bidx, src, world_size), deadline, bounded)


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
    if tidx == 0:
        flags = peer_base(flag_table, rank)
        wait(flag_ptr(flags, phase, bidx, src, world_size), deadline, bounded)
    cute.arch.sync_threads()


@cute.jit
def spin_ns(ns: Int64) -> None:
    start = cute.arch.globaltimer()
    while cute.arch.globaltimer() - start < ns:
        pass


def flag_slots(world_size: int) -> int:
    return PHASES * FLAG_BLOCKS * world_size
