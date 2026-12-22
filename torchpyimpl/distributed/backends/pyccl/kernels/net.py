# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools
from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import ld_v4, st_v4, VEC_BYTES
from torchpyimpl.distributed.backends.pyccl.kernels._reduce import (
    combine_v4,
    Kind,
    pack_v4,
    unpack_v4,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import deadline_after
from torchpyimpl.distributed.symmetric_memory import _net_device as nd


GMEM = cutlass.AddressSpace.gmem
MIN_PART = 64 << 10
THREADS = 512
MAX_BLOCKS = 64
LOOKAHEAD = 3
SEND_SLOTS = LOOKAHEAD + 1
SETS = 2 * (LOOKAHEAD + 1)
STAGE, POST, REDUCE, ARRIVE = range(4)
COUNTERS = 4


@dataclass(frozen=True)
class Layout:
    slot_bytes: int
    num_domains: int

    @property
    def staging(self) -> int:
        return 0

    @property
    def result(self) -> int:
        return self.slot_bytes

    @property
    def send(self) -> int:
        return 2 * self.slot_bytes

    @property
    def recv(self) -> int:
        return (2 + SEND_SLOTS) * self.slot_bytes

    @property
    def nbytes(self) -> int:
        return self.recv + SETS * self.num_domains * self.slot_bytes


def queue_count(nbytes: int, queues: int) -> int:
    return max(1, min(queues, -(-nbytes // MIN_PART)))


def part_bytes(nbytes: int, count: int) -> int:
    per_queue = -(-nbytes // count)
    return -(-per_queue // VEC_BYTES) * VEC_BYTES


def _counter(counters: Int64, name: int) -> cute.Pointer:
    return cute.make_ptr(Int64, counters, GMEM) + name


@cute.jit
def _advance(
    seq: cute.Pointer, s: Int64, counters: Int64, tidx: Int32, blocks: Int32
) -> None:
    cute.arch.sync_threads()
    if tidx == 0:
        arrive = _counter(counters, ARRIVE)
        old = cute.arch.atomic_add(arrive, Int64(1), sem="acq_rel", scope="gpu")
        if old == Int64(blocks) - Int64(1):
            cute.arch.store(arrive.llvm_ptr, Int64(0))
            cute.arch.store(seq.llvm_ptr, s + Int64(1))


@cute.kernel
def _stage_kernel(
    base: Int64, counters: Int64, send_off: Int64, slot_bytes: Int64, n_vec: Int64
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    blocks, _, _ = cute.arch.grid_dim()
    seq = _counter(counters, STAGE)
    s = cute.arch.load(seq.llvm_ptr, Int64)
    dst = base + send_off + (s & Int64(SEND_SLOTS - 1)) * slot_bytes
    i = Int64(bidx) * Int64(THREADS) + Int64(tidx)
    stride = Int64(blocks) * Int64(THREADS)
    while i < n_vec:
        off = i * Int64(VEC_BYTES)
        st_v4(dst + off, ld_v4(base + off))
        i = i + stride
    _advance(seq, s, counters, tidx, blocks)


@cute.jit
def _launch_stage(
    base: Int64,
    counters: Int64,
    send_off: Int64,
    slot_bytes: Int64,
    n_vec: Int64,
    blocks: Int32,
    stream: cuda_driver.CUstream,
) -> None:
    _stage_kernel(base, counters, send_off, slot_bytes, n_vec).launch(
        grid=[blocks, 1, 1], block=[THREADS, 1, 1], stream=stream
    )


@functools.cache
def _stage(device: int) -> Launcher:
    return Launcher(_launch_stage, (Int64, Int64, Int64, Int64, Int64, Int32))


@cute.kernel
def _post_kernel(
    table: Int64,
    state: Int64,
    counters: Int64,
    send_off: Int64,
    recv_off: Int64,
    slot_bytes: Int64,
    nbytes: Int64,
    part: Int64,
    count: Int64,
    domain: Int64,
    abort_flag: Int64,
    error: Int64,
    timeout_ns: Int64,
    num_domains: cutlass.Constexpr[int],
    queues: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        deadline = deadline_after(timeout_ns)
        seq = _counter(counters, POST)
        s = cute.arch.load(seq.llvm_ptr, Int64)
        local = send_off + (s & Int64(SEND_SLOTS - 1)) * slot_bytes
        remote = (
            recv_off
            + ((s & Int64(SETS - 1)) * Int64(num_domains) + domain) * slot_bytes
        )
        live = Int32(1)
        for p in cutlass.range_constexpr(num_domains - 1):
            for q in cutlass.range(count):
                off = Int64(q) * part
                row = Int64(p * queues) + Int64(q)
                live = live & nd.put(
                    table,
                    state,
                    row,
                    remote + off,
                    local + off,
                    cutlass.max(cutlass.min(part, nbytes - off), Int64(0)),
                    abort_flag,
                    deadline,
                    error,
                    True,
                    LOOKAHEAD,
                )
        if live != Int32(0):
            cute.arch.store(seq.llvm_ptr, s + Int64(1))


@cute.jit
def _launch_post(
    table: Int64,
    state: Int64,
    counters: Int64,
    send_off: Int64,
    recv_off: Int64,
    slot_bytes: Int64,
    nbytes: Int64,
    part: Int64,
    count: Int64,
    domain: Int64,
    abort_flag: Int64,
    error: Int64,
    timeout_ns: Int64,
    num_domains: cutlass.Constexpr[int],
    queues: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _post_kernel(
        table, state, counters, send_off, recv_off, slot_bytes, nbytes, part,
        count, domain, abort_flag, error, timeout_ns, num_domains, queues,
    ).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _post(num_domains: int, queues: int, device: int) -> Launcher:
    return Launcher(_launch_post, (Int64,) * 13, num_domains, queues)


@cute.kernel
def _wait_kernel(
    table: Int64,
    state: Int64,
    counters: Int64,
    count: Int64,
    keep: Int64,
    abort_flag: Int64,
    error: Int64,
    timeout_ns: Int64,
    num_domains: cutlass.Constexpr[int],
    queues: cutlass.Constexpr[int],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        deadline = deadline_after(timeout_ns)
        live = Int32(1)
        for p in cutlass.range_constexpr(num_domains - 1):
            for q in cutlass.range(count):
                row = Int64(p * queues) + Int64(q)
                live = live & nd.wait_signal(
                    table, state, row, abort_flag, deadline, error
                )
        for p in cutlass.range_constexpr(num_domains - 1):
            for q in cutlass.range(count):
                row = Int64(p * queues) + Int64(q)
                live = live & nd.drain(
                    table, state, row, Int64(0), keep, abort_flag, deadline, error
                )


@cute.jit
def _launch_wait(
    table: Int64,
    state: Int64,
    counters: Int64,
    count: Int64,
    keep: Int64,
    abort_flag: Int64,
    error: Int64,
    timeout_ns: Int64,
    num_domains: cutlass.Constexpr[int],
    queues: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _wait_kernel(
        table, state, counters, count, keep, abort_flag, error, timeout_ns,
        num_domains, queues,
    ).launch(grid=[1, 1, 1], block=[32, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _wait(num_domains: int, queues: int, device: int) -> Launcher:
    return Launcher(_launch_wait, (Int64,) * 8, num_domains, queues)


@cute.kernel
def _reduce_kernel(
    base: Int64,
    counters: Int64,
    result_off: Int64,
    send_off: Int64,
    recv_off: Int64,
    slot_bytes: Int64,
    n_vec: Int64,
    domain: Int64,
    num_domains: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
) -> None:
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    blocks, _, _ = cute.arch.grid_dim()
    seq = _counter(counters, REDUCE)
    s = cute.arch.load(seq.llvm_ptr, Int64)
    own = base + send_off + (s & Int64(SEND_SLOTS - 1)) * slot_bytes
    slots = base + recv_off + (s & Int64(SETS - 1)) * Int64(num_domains) * slot_bytes
    out = base + result_off
    i = Int64(bidx) * Int64(THREADS) + Int64(tidx)
    stride = Int64(blocks) * Int64(THREADS)
    while i < n_vec:
        off = i * Int64(VEC_BYTES)
        addr = slots + off
        if domain == Int64(0):
            addr = own + off
        acc = unpack_v4(ld_v4(addr), kind)
        for d in cutlass.range_constexpr(1, num_domains):
            addr = slots + Int64(d) * slot_bytes + off
            if domain == Int64(d):
                addr = own + off
            acc = combine_v4(acc, ld_v4(addr), kind)
        st_v4(out + off, pack_v4(acc, kind))
        i = i + stride
    _advance(seq, s, counters, tidx, blocks)


@cute.jit
def _launch_reduce(
    base: Int64,
    counters: Int64,
    result_off: Int64,
    send_off: Int64,
    recv_off: Int64,
    slot_bytes: Int64,
    n_vec: Int64,
    domain: Int64,
    blocks: Int32,
    num_domains: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
    stream: cuda_driver.CUstream,
) -> None:
    _reduce_kernel(
        base, counters, result_off, send_off, recv_off, slot_bytes, n_vec, domain,
        num_domains, kind,
    ).launch(grid=[blocks, 1, 1], block=[THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _reduce(num_domains: int, kind: Kind, device: int) -> Launcher:
    types = (Int64,) * 8 + (Int32,)
    return Launcher(_launch_reduce, types, num_domains, kind)


def _blocks(n_vec: int) -> int:
    return max(1, min(MAX_BLOCKS, -(-n_vec // THREADS)))


@dataclass(frozen=True)
class NetStep:
    table: int
    state: int
    counters: int
    base: int
    layout: Layout
    domain: int
    queues: int
    abort_flag: int
    error: int
    device: int

    def stage(self, nbytes: int, stream: int) -> None:
        n_vec = nbytes // VEC_BYTES
        _stage(self.device)(
            stream,
            self.base,
            self.counters,
            self.layout.send,
            self.layout.slot_bytes,
            n_vec,
            _blocks(n_vec),
        )

    def post(self, nbytes: int, count: int, stream: int, timeout_ns: int) -> None:
        part = part_bytes(nbytes, count)
        lay = self.layout
        _post(lay.num_domains, self.queues, self.device)(
            stream, self.table, self.state, self.counters, lay.send, lay.recv,
            lay.slot_bytes, nbytes, part, count, self.domain, self.abort_flag,
            self.error, timeout_ns,
        )  # fmt: skip

    def wait(self, count: int, keep: int, stream: int, timeout_ns: int) -> None:
        _wait(self.layout.num_domains, self.queues, self.device)(
            stream, self.table, self.state, self.counters, count, keep,
            self.abort_flag, self.error, timeout_ns,
        )  # fmt: skip

    def reduce(self, nbytes: int, kind: Kind, stream: int) -> None:
        n_vec = nbytes // VEC_BYTES
        lay = self.layout
        _reduce(lay.num_domains, kind, self.device)(
            stream, self.base, self.counters, lay.result, lay.send, lay.recv,
            lay.slot_bytes, n_vec, self.domain, _blocks(n_vec),
        )  # fmt: skip
