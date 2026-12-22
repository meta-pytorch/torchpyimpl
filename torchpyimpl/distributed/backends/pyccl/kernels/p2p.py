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
from enum import IntEnum
from typing import NamedTuple, TYPE_CHECKING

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
_GROUP_WORDS = 4
_MESSAGE_WORDS = 3


class Role(IntEnum):
    """What a group of blocks does with its messages.

    SEND and RECV are also the first index of the sequence numbers in
    ``Workspace.p2p_counters``.
    """

    SEND = 0
    RECV = 1
    COPY = 2
    IDLE = 3


class _Mode(IntEnum):
    """Where the kernel finds its messages.

    SINGLE: one message, in the kernel arguments.
    TABLE: a table in device memory.
    EVEN: an all-to-all with equal parts. Each group finds its role and peer
        from its index.
    """

    SINGLE = 0
    TABLE = 1
    EVEN = 2


class Message(NamedTuple):
    """One message of the P2P kernel.

    SEND reads ``nbytes`` at ``src`` and sends them to ``peer``. RECV receives
    ``nbytes`` from ``peer`` and writes them at ``dst``. COPY copies ``nbytes``
    from ``src`` to ``dst`` on this rank. The addresses are device addresses.
    """

    role: Role
    peer: int
    src: int
    dst: int
    nbytes: int

    @classmethod
    def send(cls, peer: int, src: int, nbytes: int) -> Message:
        return cls(Role.SEND, peer, src, 0, nbytes)

    @classmethod
    def recv(cls, peer: int, dst: int, nbytes: int) -> Message:
        return cls(Role.RECV, peer, 0, dst, nbytes)

    @classmethod
    def copy(cls, rank: int, src: int, dst: int, nbytes: int) -> Message:
        return cls(Role.COPY, rank, src, dst, nbytes)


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
def _move(
    role: Int32,
    peer: Int32,
    src: Int64,
    dst: Int64,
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
    on. ``seq`` is the number of pieces that this channel moved before, for
    this peer and role. Each piece of SEND or RECV increases it by one.

    - SEND: wait until the ack counter of the peer on this rank reaches
      ``seq - SLOTS + 1``. Then write the piece into slot ``seq % SLOTS`` on
      the peer, and set the ready counter of this rank on the peer to
      ``seq + 1``.
    - RECV: wait until the ready counter of the peer on this rank reaches
      ``seq + 1``. Then copy the piece out of slot ``seq % SLOTS``, and set the
      ack counter of this rank on the peer to ``seq + 1``.
    - COPY: copy the piece from ``src`` to ``dst``. COPY does not use a slot
      and does not change ``seq``.

    ``local`` and ``remote`` are the workspaces of this rank and of the peer.
    The signal pad is at their start, and the receive slots are at offset
    ``p2p``. Return the next ``seq`` and the status: 0, or not 0 after an
    abort.
    """
    ready_flags = Int64(PAD_ROWS * world_size * 4)
    ack_flags = ready_flags + Int64(CHANNELS * world_size * 4)
    used = src | dst
    if role == Int32(Role.SEND):
        used = src
    if role == Int32(Role.RECV):
        used = dst
    vec = Int32((used & Int64(VEC_BYTES - 1)) == Int64(0))
    status = Int32(0)
    j = Int64(channel)
    while (j * Int64(SLOT_BYTES) < nbytes) & (status == Int32(0)):
        offset = j * Int64(SLOT_BYTES)
        length = nbytes - offset
        if length > Int64(SLOT_BYTES):
            length = Int64(SLOT_BYTES)
        slot = Int64(seq & Int32(SLOTS - 1))
        if role == Int32(Role.COPY):
            _copy(dst + offset, src + offset, length, vec)
        if role == Int32(Role.SEND):
            ack = local + ack_flags + Int64((channel * world_size + peer) * 4)
            status = _wait(ack, seq - Int32(SLOTS - 1), abort_flag, deadline)
            if status == Int32(0):
                index = Int64(rank * CHANNELS + channel) * Int64(SLOTS) + slot
                into = remote + p2p + index * Int64(SLOT_BYTES)
                _copy(into, src + offset, length, vec)
                ready = remote + ready_flags + Int64((channel * world_size + rank) * 4)
                _signal(ready, seq + Int32(1))
        if role == Int32(Role.RECV):
            ready = local + ready_flags + Int64((channel * world_size + peer) * 4)
            status = _wait(ready, seq + Int32(1), abort_flag, deadline)
            if status == Int32(0):
                index = Int64(peer * CHANNELS + channel) * Int64(SLOTS) + slot
                out_of = local + p2p + index * Int64(SLOT_BYTES)
                _copy(dst + offset, out_of, length, vec)
                ack = remote + ack_flags + Int64((channel * world_size + rank) * 4)
                _signal(ack, seq + Int32(1))
        if role != Int32(Role.COPY):
            seq = seq + Int32(1)
        j = j + Int64(CHANNELS)
    return seq, status


@cute.jit
def _word(table: Int64, index: Int32) -> Int64:
    """Load the 64-bit word ``index`` of the table at ``table``."""
    ptr = cute.make_ptr(Int64, table, GMEM) + index
    return cute.arch.load(ptr.llvm_ptr, Int64)


@cute.jit
def _even_role(
    group: Int32, rank: Int32, world_size: cutlass.Constexpr[int]
) -> tuple[Int32, Int32]:
    """Return the role and the peer of ``group`` in an all-to-all.

    Groups 0 to ``world_size - 1`` send to rank ``group``, and the other
    groups receive from rank ``group - world_size``. The send group of this
    rank copies its own part, and the recv group of this rank is idle.
    """
    role = Int32(Role.IDLE)
    peer = group - Int32(world_size)
    if group < Int32(world_size):
        peer = group
        role = Int32(Role.SEND)
        if peer == rank:
            role = Int32(Role.COPY)
    else:
        if peer != rank:
            role = Int32(Role.RECV)
    return role, peer


@cute.kernel
def _p2p_kernel(
    role: Int32,
    peer: Int32,
    src: Int64,
    dst: Int64,
    nbytes: Int64,
    table: Int64,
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
        1. Each group of ``per_group`` blocks serves one peer and one role. The
           group finds its role, its peer and its messages from ``mode``:

           - SINGLE: one message: ``role``, ``peer``, ``src``, ``dst`` and
             ``nbytes``.
           - TABLE: the record of the group in ``table``.
           - EVEN: part ``peer`` of an all-to-all (_even_role). The part is at
             ``src + peer * nbytes`` in the input and at
             ``dst + peer * nbytes`` in the output.

        2. The block moves the messages of the group one after the other. For
           each message, it moves the pieces of the channels ``c``,
           ``c + per_group`` and so on (_move). Thus the block and the peer
           use the same order, also if the peer moves the messages in
           different launches.
        3. Before each channel, the block loads the sequence number of the
           channel from ``counters``. After it, thread 0 stores the new number.
           After an abort, the block stops and does not store it.

    Tiling:
        The grid has ``groups * per_group`` blocks of 512 threads. The host
        makes ``per_group`` at most CHANNELS and at most the number of SMs
        divided by the number of groups, so that all blocks can run at the same
        time. A sender that waits for a receiver that can not start would stop
        both GPUs.

    Args:
        role, peer, src, dst, nbytes: the message, for SINGLE. For EVEN,
            ``src`` is the input, ``dst`` is the output and ``nbytes`` is the
            size of each part.
        table: device address of the table, for TABLE. Word 0 is the number of
            groups G. Then G records of four words: the role, the peer, the
            index of the first message of the group and the number of messages.
            Then three words for each message: ``src``, ``dst`` and ``nbytes``.
        peers: device address of the workspace addresses of all ranks.
        local: address of the workspace of this rank.
        p2p: offset of the receive slots in the workspace.
        counters: device address of the sequence numbers: one for each role
            (SEND or RECV), channel and peer.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        per_group: number of blocks for each group.
        timeout_ns: time in ns after which the kernel traps, or 0.
        world_size: number of ranks in the group.
        mode: a _Mode.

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
    first_channel = bidx - group * per_group
    first = Int32(0)
    count = Int32(1)
    messages = Int32(0)
    if cutlass.const_expr(mode == _Mode.EVEN):
        role, peer = _even_role(group, rank, world_size)
        src = src + Int64(peer) * nbytes
        dst = dst + Int64(peer) * nbytes
    if cutlass.const_expr(mode == _Mode.TABLE):
        record = Int32(1) + Int32(_GROUP_WORDS) * group
        role = Int32(_word(table, record))
        peer = Int32(_word(table, record + Int32(1)))
        first = Int32(_word(table, record + Int32(2)))
        count = Int32(_word(table, record + Int32(3)))
        messages = Int32(1) + Int32(_GROUP_WORDS) * Int32(_word(table, Int32(0)))
    if role == Int32(Role.IDLE):
        count = Int32(0)
    pair = (role == Int32(Role.SEND)) | (role == Int32(Role.RECV))
    remote = Int64(0)
    if pair:
        remote = _word(peers, peer)
    status = Int32(0)
    e = first
    while (e < first + count) & (status == Int32(0)):
        if cutlass.const_expr(mode == _Mode.TABLE):
            at = messages + Int32(_MESSAGE_WORDS) * e
            src = _word(table, at)
            dst = _word(table, at + Int32(1))
            nbytes = _word(table, at + Int32(2))
        channel = first_channel
        while (channel < Int32(CHANNELS)) & (status == Int32(0)):
            index = (role * Int32(CHANNELS) + channel) * Int32(world_size) + peer
            seq = Int32(0)
            if pair:
                counter = cute.make_ptr(Int32, counters, GMEM) + index
                seq = cute.arch.load(counter.llvm_ptr, Int32)
            seq, status = _move(
                role, peer, src, dst, nbytes, seq, channel, rank, local, remote, p2p,
                abort_flag, deadline, world_size,
            )  # fmt: skip
            if pair & (tidx == Int32(0)) & (status == Int32(0)):
                counter = cute.make_ptr(Int32, counters, GMEM) + index
                cute.arch.store(counter.llvm_ptr, seq)
            channel = channel + per_group
        if cutlass.const_expr(mode == _Mode.TABLE):
            # The next message loads the counters that thread 0 stored.
            cute.arch.sync_threads()
        e = e + Int32(1)


@cute.jit
def _launch_p2p(
    role: Int32,
    peer: Int32,
    src: Int64,
    dst: Int64,
    nbytes: Int64,
    table: Int64,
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
        role, peer, src, dst, nbytes, table, peers, local, p2p, counters, abort_flag,
        rank, per_group, timeout_ns, world_size, mode,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _p2p(world_size: int, mode: _Mode, device: int) -> Launcher:
    types = (Int32, Int32) + (Int64,) * 9 + (Int32, Int32, Int64, Int32)
    return Launcher(_launch_p2p, types, world_size, int(mode))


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

    A CUDA graph keeps only the kernel arguments. Thus _write_table writes the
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


@functools.cache
def _sm_count(device: int) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _launch(
    mode: _Mode,
    groups: int,
    ws: Workspace,
    *,
    role: Role = Role.SEND,
    peer: int = 0,
    src: int = 0,
    dst: int = 0,
    nbytes: int = 0,
    table: int = 0,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    per_group = max(1, min(CHANNELS, _sm_count(device) // groups))
    _p2p(world_size, mode, device)(
        stream, int(role), peer, src, dst, nbytes, table, ws.peers.data_ptr(), ws.pad,
        ws.p2p_offset, ws.p2p_counters.data_ptr(), ws.abort_flag.data_ptr(), rank,
        per_group, timeout_ns, groups * per_group,
    )  # fmt: skip


def _table_words(messages: Sequence[Message]) -> tuple[int, list[int]]:
    """Return the number of groups and the words of the table of ``messages``."""
    groups: dict[tuple[Role, int], list[Message]] = {}
    for message in messages:
        groups.setdefault((message.role, message.peer), []).append(message)
    words = [len(groups)]
    first = 0
    for (role, peer), group in groups.items():
        words += [int(role), peer, first, len(group)]
        first += len(group)
    for group in groups.values():
        for message in group:
            words += [message.src, message.dst, message.nbytes]
    return len(groups), words


def _write_table(words: list[int], device: int, stream: int) -> torch.Tensor:
    table = torch.empty(len(words), dtype=torch.int64, device=f"cuda:{device}")
    write = _writer(device)
    for start in range(0, len(words), _WORDS):
        part = words[start : start + _WORDS]
        padded = part + [0] * (_WORDS - len(part))
        write(stream, table.data_ptr() + 8 * start, len(part), tuple(padded))
    return table


def p2p_messages(
    messages: Sequence[Message],
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Move ``messages`` in one launch.

    The messages with one role and one peer form one group of blocks. Each
    group moves its messages in the order of the list. Thus the sends to a
    peer must be in the same order as the recvs on that peer. For more than
    one message, a small kernel first writes the table to device memory. A
    CUDA graph keeps only the kernel arguments.
    """
    if len(messages) == 1:
        role, peer, src, dst, nbytes = messages[0]
        _launch(
            _Mode.SINGLE, 1, ws, role=role, peer=peer, src=src, dst=dst,
            nbytes=nbytes, rank=rank, world_size=world_size, device=device,
            stream=stream, timeout_ns=timeout_ns,
        )  # fmt: skip
        return
    groups, words = _table_words(messages)
    table = _write_table(words, device, stream)
    _launch(
        _Mode.TABLE, groups, ws, table=table.data_ptr(), rank=rank,
        world_size=world_size, device=device, stream=stream, timeout_ns=timeout_ns,
    )  # fmt: skip


def p2p_all_to_all(
    src: int,
    dst: int,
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

    This rank sends part ``p`` of ``src`` to rank ``p``, and receives part
    ``p`` of ``dst`` from rank ``p``. Its own part moves with a local copy.
    All addresses are kernel arguments, so a CUDA graph can capture the launch.
    """
    _launch(
        _Mode.EVEN, 2 * world_size, ws, src=src, dst=dst, nbytes=nbytes, rank=rank,
        world_size=world_size, device=device, stream=stream, timeout_ns=timeout_ns,
    )  # fmt: skip
