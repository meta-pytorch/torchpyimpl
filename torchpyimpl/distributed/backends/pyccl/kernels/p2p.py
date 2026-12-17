# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Point-to-point kernels for send, recv and all-to-all in pyccl.

The kernels move data with normal stores over NVLink, through receive slots in
the workspace of each rank. A message moves in pieces of SLOT_BYTES. Piece
``i`` uses channel ``i % CHANNELS``. For each pair of ranks, each channel has
SLOTS slots on the receiver, a ready counter on the receiver and an ack counter
on the sender. A sender writes a piece only after the receiver has copied the
earlier piece in the same slot. All-to-all uses the same kernel. Each rank
sends to and receives from all peers at the same time, and copies its own part
locally.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm

from torchpyimpl.distributed.backends.pyccl._buffers import (
    CHANNELS,
    PAD_ROWS,
    SLOT_BYTES,
    SLOTS,
    Workspace,
)
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    block_any,
    GMEM,
    ld_u8,
    ld_v4,
    st_u8,
    st_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import deadline_after


if TYPE_CHECKING:
    from collections.abc import Sequence


_THREADS = 512
_UNROLL = 4
_WORDS = 128

SEND, RECV, COPY, IDLE = range(4)
_SINGLE, _EVEN, _TABLE = range(3)


@cute.jit
def _copy(dst: Int64, src: Int64, nbytes: Int64, vec: Int32) -> None:
    """Copy ``nbytes`` from ``src`` to ``dst``, with all threads.

    If ``vec`` is not 0, the copy moves whole 16-byte vectors first, four at a
    time for each thread. The caller sets ``vec`` only if both addresses are
    16-byte aligned. The copy moves the remainder one byte at a time.
    """
    tidx, _, _ = cute.arch.thread_idx()
    n_vec = Int64(0)
    if vec != Int32(0):
        n_vec = nbytes // Int64(VEC_BYTES)
    i = Int64(tidx)
    while i + Int64((_UNROLL - 1) * _THREADS) < n_vec:
        offsets = [(i + Int64(u * _THREADS)) * Int64(VEC_BYTES) for u in range(_UNROLL)]
        vals = [ld_v4(src + offset) for offset in offsets]
        for offset, v in zip(offsets, vals, strict=True):
            st_v4(dst + offset, v)
        i = i + Int64(_UNROLL * _THREADS)
    while i < n_vec:
        offset = i * Int64(VEC_BYTES)
        st_v4(dst + offset, ld_v4(src + offset))
        i = i + Int64(_THREADS)
    k = n_vec * Int64(VEC_BYTES) + Int64(tidx)
    while k < nbytes:
        st_u8(dst + k, ld_u8(src + k))
        k = k + Int64(_THREADS)


@cute.jit
def _wait(flag: Int64, target: Int32, abort_flag: Int64, deadline: Int64) -> Int32:
    """Wait until the counter at ``flag`` reaches ``target``.

    Thread 0 polls the counter with acquire loads at system scope. The
    comparison is correct when the counter wraps. Every 256 polls, thread 0
    reads the abort flag, and it traps after the deadline. Return 0, or a value
    that is not 0 on all threads of the block after an abort.
    """
    tidx, _, _ = cute.arch.thread_idx()
    aborted = Int32(0)
    if tidx == Int32(0):
        slot = cute.make_ptr(Int32, flag, GMEM)
        stop = cute.make_ptr(Int32, abort_flag, GMEM)
        seen = cute.arch.load(slot.llvm_ptr, Int32, sem="acquire", scope="sys")
        spins = Int32(0)
        while (seen - target < Int32(0)) & (aborted == Int32(0)):
            spins = spins + Int32(1)
            if spins & Int32(255) == Int32(0):
                aborted = cute.arch.load(
                    stop.llvm_ptr, Int32, sem="relaxed", scope="sys"
                )
                if deadline > Int64(0) and cute.arch.globaltimer() > deadline:
                    llvm.intr_trap()
            seen = cute.arch.load(slot.llvm_ptr, Int32, sem="acquire", scope="sys")
    return block_any(aborted)


@cute.jit
def _signal(flag: Int64, value: Int32) -> None:
    """Set the counter at ``flag`` to ``value``, after all threads of the block.

    The block synchronizes first, so all stores of the piece come before the
    signal. Then thread 0 does a fence and a release store at system scope.
    """
    cute.arch.sync_threads()
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == Int32(0):
        cute.arch.fence_acq_rel_sys()
        ptr = cute.make_ptr(Int32, flag, GMEM)
        cute.arch.store(ptr.llvm_ptr, value, sem="release", scope="sys")


@cute.jit
def _entry(
    kind: Int32,
    peer: Int32,
    a: Int64,
    b: Int64,
    nbytes: Int64,
    seq: Int32,
    channel: Int32,
    rank: Int32,
    local: Int64,
    remote: Int64,
    p2p: Int64,
    abort_flag: Int64,
    deadline: Int64,
    world_size: cutlass.Constexpr[int],
) -> tuple[Int32, Int32]:
    """Move the pieces of one message that use ``channel``.

    The pieces of the channel are ``channel``, ``channel + CHANNELS`` and so
    on. Each piece of SEND or RECV increases ``seq`` by one.

    - SEND: wait until the ack counter of the peer on this rank reaches
      ``seq - SLOTS + 1``. Then write the piece into slot ``seq % SLOTS`` on
      the peer, and set the ready counter of this rank on the peer to
      ``seq + 1``.
    - RECV: wait until the ready counter of the peer on this rank reaches
      ``seq + 1``. Then copy the piece out of slot ``seq % SLOTS``, and set the
      ack counter of this rank on the peer to ``seq + 1``.
    - COPY: copy the piece from ``a`` to ``b`` on this rank. COPY does not use
      a slot and does not change ``seq``.

    Args:
        kind: SEND, RECV or COPY.
        a: address of the message on this rank: the source for SEND and COPY,
            the destination for RECV.
        b: the destination for COPY. Not used for SEND and RECV.
        nbytes: bytes of the message.
        seq: number of pieces that this channel moved before, for this peer and
            direction.
        local: address of the workspace of this rank. The signal pad is at its
            start.
        remote: address of the workspace of the peer.
        p2p: offset of the receive slots in the workspace.

    Return the next ``seq`` and the status: 0, or not 0 after an abort.
    """
    flags = Int64(PAD_ROWS * world_size * 4)
    acks = flags + Int64(CHANNELS * world_size * 4)
    status = Int32(0)
    vec = Int32(((a | b) & Int64(VEC_BYTES - 1)) == Int64(0))
    j = Int64(channel)
    while (j * Int64(SLOT_BYTES) < nbytes) & (status == Int32(0)):
        offset = j * Int64(SLOT_BYTES)
        length = nbytes - offset
        if length > Int64(SLOT_BYTES):
            length = Int64(SLOT_BYTES)
        slot = Int64(seq & Int32(SLOTS - 1))
        if kind == Int32(COPY):
            _copy(b + offset, a + offset, length, vec)
        if kind == Int32(SEND):
            ack = local + acks + Int64((channel * world_size + peer) * 4)
            status = _wait(ack, seq - Int32(SLOTS - 1), abort_flag, deadline)
            if status == Int32(0):
                area = Int64(rank * CHANNELS + channel) * Int64(SLOTS) + slot
                dst = remote + p2p + area * Int64(SLOT_BYTES)
                _copy(dst, a + offset, length, vec)
                ready = remote + flags + Int64((channel * world_size + rank) * 4)
                _signal(ready, seq + Int32(1))
        if kind == Int32(RECV):
            ready = local + flags + Int64((channel * world_size + peer) * 4)
            status = _wait(ready, seq + Int32(1), abort_flag, deadline)
            if status == Int32(0):
                area = Int64(peer * CHANNELS + channel) * Int64(SLOTS) + slot
                src = local + p2p + area * Int64(SLOT_BYTES)
                _copy(a + offset, src, length, vec)
                ack = remote + acks + Int64((channel * world_size + rank) * 4)
                _signal(ack, seq + Int32(1))
        if kind != Int32(COPY):
            seq = seq + Int32(1)
        j = j + Int64(CHANNELS)
    return seq, status


@cute.jit
def _word(desc: Int64, index: Int32) -> Int64:
    """Load the 64-bit word ``index`` of the table at ``desc``."""
    ptr = cute.make_ptr(Int64, desc, GMEM) + index
    return cute.arch.load(ptr.llvm_ptr, Int64)


@cute.kernel
def _p2p_kernel(
    desc: Int64,
    key: Int64,
    a: Int64,
    b: Int64,
    nbytes: Int64,
    peers: Int64,
    local: Int64,
    p2p: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    per_group: Int32,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
) -> None:
    """Send and receive messages between pairs of ranks, through receive slots.

    Algorithm:
        1. Each group of ``per_group`` blocks serves one peer and one
           direction. The group finds its peer and its kind: for _SINGLE from
           ``key``, for _TABLE from the table at ``desc``. For _EVEN, groups 0
           to ``world_size - 1`` send to rank ``group``, and the other groups
           receive from rank ``group - world_size``. The group of this rank
           copies its own part (COPY) in the first half and does nothing (IDLE)
           in the second half.
        2. Each block of the group serves the channels ``c``, ``c + per_group``
           and so on, in ascending order. For each channel, it loads the
           sequence number of the channel from ``counters``.
        3. For each message of the group, the block moves the pieces of its
           channel (_entry). For _EVEN, the message is part ``peer`` of ``a``
           or ``b``.
        4. Thread 0 stores the new sequence number. After an abort, the block
           stops and does not store it.

    Tiling:
        The grid has ``groups * per_group`` blocks of 512 threads. The host
        makes ``per_group`` at most CHANNELS and at most the number of SMs
        divided by the number of groups, so that all blocks can run at the same
        time. A sender that waits for a receiver that can not start would stop
        both GPUs.

    Args:
        desc: device address of the table, for _TABLE. Word 0 is the number of
            groups G. Then G records of three words: the key, the first message
            and the number of messages. Then three words for each message:
            ``a``, ``b`` and the bytes.
        key: ``kind << 32 | peer`` of the message, for _SINGLE.
        a, b: for _SINGLE, ``a`` is the address of the message. For _EVEN,
            ``a`` is the input and ``b`` is the output, with part ``p`` at
            ``p * nbytes``.
        nbytes: for _SINGLE, the bytes of the message. For _EVEN, the bytes of
            each part.
        peers: device address of the workspace addresses of all ranks.
        local: address of the workspace of this rank.
        p2p: offset of the receive slots in the workspace.
        counters: device address of the sequence numbers: one for each
            direction, channel and peer.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        per_group: number of blocks for each peer and direction.
        timeout_ns: time in ns after which the kernel traps, or 0.
        world_size: number of ranks in the group.
        mode: _SINGLE, _EVEN or _TABLE.

    Topology:
        All GPUs of the group can access the memory of each other over NVLink.
        The kernel uses normal stores, not multicast.

    Sizes:
        Any size, dtype and alignment. A message moves in pieces of SLOT_BYTES.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    group = bidx // per_group
    channel = bidx - group * per_group
    first = Int32(0)
    count = Int32(0)
    base = Int32(0)
    mine = key
    if cutlass.const_expr(mode == _EVEN):
        mine = Int64(IDLE) << Int64(32)
        if group < Int32(world_size):
            role = Int64(SEND)
            if group == rank:
                role = Int64(COPY)
            mine = (role << Int64(32)) | Int64(group)
        else:
            if group - Int32(world_size) != rank:
                mine = (Int64(RECV) << Int64(32)) | Int64(group - Int32(world_size))
    if cutlass.const_expr(mode == _TABLE):
        at = Int32(1) + Int32(3) * group
        mine = _word(desc, at)
        first = Int32(_word(desc, at + Int32(1)))
        count = Int32(_word(desc, at + Int32(2)))
        base = Int32(1) + Int32(3) * Int32(_word(desc, Int32(0)))
    kind = Int32(mine >> Int64(32))
    peer = Int32(mine & Int64(0xFFFFFFFF))
    pair = (kind == Int32(SEND)) | (kind == Int32(RECV))
    remote = Int64(0)
    if pair:
        remote = _word(peers, peer)
    status = Int32(0)
    while (channel < Int32(CHANNELS)) & (status == Int32(0)) & (kind != Int32(IDLE)):
        index = (kind * Int32(CHANNELS) + channel) * Int32(world_size) + peer
        seq = Int32(0)
        if pair:
            counter = cute.make_ptr(Int32, counters, GMEM) + index
            seq = cute.arch.load(counter.llvm_ptr, Int32)
        if cutlass.const_expr(mode == _SINGLE):
            seq, status = _entry(
                kind, peer, a, b, nbytes, seq, channel, rank, local, remote, p2p,
                abort_flag, deadline, world_size,
            )  # fmt: skip
        if cutlass.const_expr(mode == _EVEN):
            src = a + Int64(peer) * nbytes
            dst = Int64(0)
            if kind == Int32(RECV):
                src = b + Int64(peer) * nbytes
            if kind == Int32(COPY):
                dst = b + Int64(peer) * nbytes
            seq, status = _entry(
                kind, peer, src, dst, nbytes, seq, channel, rank, local, remote, p2p,
                abort_flag, deadline, world_size,
            )  # fmt: skip
        if cutlass.const_expr(mode == _TABLE):
            e = first
            while (e < first + count) & (status == Int32(0)):
                at = base + Int32(3) * e
                seq, status = _entry(
                    kind, peer, _word(desc, at), _word(desc, at + Int32(1)),
                    _word(desc, at + Int32(2)), seq, channel, rank, local, remote, p2p,
                    abort_flag, deadline, world_size,
                )  # fmt: skip
                e = e + Int32(1)
        if pair & (tidx == Int32(0)) & (status == Int32(0)):
            counter = cute.make_ptr(Int32, counters, GMEM) + index
            cute.arch.store(counter.llvm_ptr, seq)
        channel = channel + per_group


@cute.jit
def _launch_p2p(
    desc: Int64,
    key: Int64,
    a: Int64,
    b: Int64,
    nbytes: Int64,
    peers: Int64,
    local: Int64,
    p2p: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    per_group: Int32,
    timeout_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _p2p_kernel(
        desc, key, a, b, nbytes, peers, local, p2p, counters, abort_flag, rank,
        per_group, timeout_ns, world_size, mode,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _p2p(world_size: int, mode: int, device: int) -> Launcher:
    types = (Int64,) * 10 + (Int32, Int32, Int64, Int32)
    return Launcher(_launch_p2p, types, world_size, mode)


def _words(value: int | Sequence[int]) -> tuple[Int64, ...]:
    """Make the ``words`` argument of _write_kernel: _WORDS Int64 values.

    An int gives _WORDS copies of the int. Launcher uses this for its example
    arguments.
    """
    values = [value] * _WORDS if isinstance(value, int) else value
    return tuple(Int64(v) for v in values)


@cute.kernel
def _write_kernel(dst: Int64, count: Int32, words: tuple) -> None:
    """Write the first ``count`` values of ``words`` to ``dst``, with one thread.

    A CUDA graph keeps only the kernel arguments. Thus p2p_table writes its
    table with this kernel, not with a copy from the host.
    """
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == Int32(0):
        for i in cutlass.range_constexpr(_WORDS):
            if Int32(i) < count:
                ptr = cute.make_ptr(Int64, dst, GMEM) + Int32(i)
                cute.arch.store(ptr.llvm_ptr, words[i])


@cute.jit
def _launch_write(
    dst: Int64, count: Int32, words: tuple, stream: cuda_driver.CUstream
) -> None:
    _write_kernel(dst, count, words).launch(
        grid=[1, 1, 1], block=[32, 1, 1], stream=stream
    )


@functools.cache
def _writer(device: int) -> Launcher:
    return Launcher(_launch_write, (Int64, Int32, _words))


def _run(
    mode: int,
    groups: int,
    desc: int,
    key: int,
    a: int,
    b: int,
    nbytes: int,
    ws: Workspace,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the P2P kernel in ``mode`` with ``groups`` groups of blocks.

    ``per_group`` is at most CHANNELS and at most the number of SMs divided by
    ``groups``, and at least 1.
    """
    per_group = max(1, min(CHANNELS, _sm_count(device) // groups))
    _p2p(world_size, mode, device)(
        stream, desc, key, a, b, nbytes, ws.peers.data_ptr(), ws.pad, ws.p2p_offset,
        ws.p2p_counters.data_ptr(), ws.abort_flag.data_ptr(), rank, per_group,
        timeout_ns, groups * per_group,
    )  # fmt: skip


@functools.cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _key(kind: int, peer: int) -> int:
    """Put the kind and the peer of a message into one word."""
    return kind << 32 | peer


def p2p_single(
    kind: int,
    peer: int,
    ptr: int,
    nbytes: int,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Send (SEND) or receive (RECV) one message with ``peer``, in one launch.

    The message is ``nbytes`` at ``ptr``.
    """
    _run(
        _SINGLE, 1, 0, _key(kind, peer), ptr, 0, nbytes, ws, rank, world_size,
        device, stream, timeout_ns,
    )  # fmt: skip


def p2p_all_to_all(
    inp: int,
    out: int,
    nbytes: int,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """All-to-all with equal parts of ``nbytes``, in one launch.

    This rank sends part ``p`` of ``inp`` to rank ``p``, and gets part ``p`` of
    ``out`` from rank ``p``. Its own part moves with a local copy. All
    addresses are kernel arguments, so a CUDA graph can capture the launch.
    """
    _run(
        _EVEN, 2 * world_size, 0, 0, inp, out, nbytes, ws, rank, world_size, device,
        stream, timeout_ns,
    )  # fmt: skip


def p2p_table(
    entries: Sequence[tuple[int, int, int, int, int]],
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Move a list of messages in one launch.

    Each entry is ``(kind, peer, a, b, nbytes)``, as in _entry. The messages
    for one peer and direction form one group. Each channel moves the messages
    of a group in the order of the list. Thus the sends to a peer must be in
    the same order as the recvs on that peer. A small kernel first writes the
    table to device memory, because a CUDA graph keeps only the kernel
    arguments.
    """
    groups: dict[int, list[int]] = {}
    for kind, peer, a, b, nbytes in entries:
        groups.setdefault(_key(kind, peer), []).extend((a, b, nbytes))
    words = [len(groups)]
    start = 0
    for key, items in groups.items():
        words += [key, start, len(items) // 3]
        start += len(items) // 3
    for items in groups.values():
        words += items
    desc = torch.empty(len(words), dtype=torch.int64, device=f"cuda:{device}")
    write = _writer(device)
    for start in range(0, len(words), _WORDS):
        part = words[start : start + _WORDS]
        padded = part + [0] * (_WORDS - len(part))
        write(stream, desc.data_ptr() + 8 * start, len(part), tuple(padded))
    _run(
        _TABLE, len(groups), desc.data_ptr(), 0, 0, 0, 0, ws, rank, world_size, device,
        stream, timeout_ns,
    )  # fmt: skip
